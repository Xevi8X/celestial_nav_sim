"""Serial per-mode execution-time benchmark (Section VIII-F, R2.05).

Run the same way on the PC and on the companion computer (Raspberry Pi 5):

    PYTHONPATH=. python bin/benchmark.py [--frames N]

1. Renders N frames of each mode (accelerometer calibration, magnetometer calibration,
   static position) at the first scenario location, timing every render, and keeps them in
   results/benchmark/frames.npz. A present file is reused, so the PC frames can be copied to
   the Pi and only the solving is timed there (the render time is then also measured, on 5
   frames).
2. Processes each mode in a fresh process: per frame the plate solve plus that mode's update,
   one frame after another on one core, as the method runs online. Reports the mean and p95
   time per frame, the average CPU load (process CPU time / wall time / logical CPUs) and the
   peak resident memory of the process.

Writes results/benchmark/execution_time.json and execution_time.csv.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(_ROOT)  # bin/experiments.py would shadow the experiments package
_OUT = Path(os.environ.get("BENCHMARK_DIR", _ROOT / "results" / "benchmark"))
_FRAMES = _OUT / "frames.npz"
_MODES = ("accelerometer", "magnetometer", "position")


def _pipeline():
    spec = importlib.util.spec_from_file_location("experiments_pipeline", _ROOT / "bin" / "experiments.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _setup():
    from common import Sky
    from experiments.serialization import load_experiment_outputs

    pipeline = _pipeline()
    camera = load_experiment_outputs(pipeline._OUTPUT_CACHE)["renderer"].camera
    sky = Sky(magnitude_limit=7)
    acc, mag, pos = pipeline._experiment_inputs(camera, sky, pipeline._scenario())
    return camera, sky, {"accelerometer": acc, "magnetometer": mag, "position": pos}


def _planned(inputs, count):
    from experiments import accelerometer_calibration, magnetometer_calibration, static_position

    modules = {"accelerometer": accelerometer_calibration, "magnetometer": magnetometer_calibration,
               "position": static_position}
    frames = {}
    for mode, module in modules.items():
        runs = module.plan(inputs[mode])
        first = next(iter(runs.values()))
        frames[mode] = first[:count] if mode != "position" else tuple(
            frame for run in runs.values() for frame in run)[:count]
    return frames


def _render(count: int) -> None:
    from common import Config
    from experiments.common import camera_observer_from_body
    from sky_render import Renderer

    camera, sky, inputs = _setup()
    renderer = Renderer(sky, camera)
    arrays, seconds = {}, []
    for mode, frames in _planned(inputs, count).items():
        images = []
        for frame in frames:
            observer = camera_observer_from_body(frame.attitude, Config.FRD_CAMERA_TO_BODY, frame.location,
                                                 frame.timestamp)
            tic = time.perf_counter()
            image = renderer.render(observer, noise_seed=frame.noise_seed)
            seconds.append(time.perf_counter() - tic)
            images.append(np.asarray(image, dtype=np.uint16))
        arrays[mode] = np.stack(images)
    if not _FRAMES.exists():
        _OUT.mkdir(parents=True, exist_ok=True)
        np.savez(_FRAMES, **arrays)
    (_OUT / "render_seconds.json").write_text(json.dumps(seconds))


def _rss_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return float("nan")


def _process(mode: str) -> dict:
    """Plate solve + the mode's update per frame, serially; run in a fresh process."""
    from common import Config, ECEF, gravity_ned
    from experiments import accelerometer_calibration as acc_module
    from experiments import magnetometer_calibration as mag_module
    from experiments.common import solve_body_attitude
    from experiments.static_position import _zenith_location
    from celestial_nav import Navigator
    from imu import (Accelerometer, AccelerometerCalibration, AccelerometerParameters, Magnetometer,
                     MagnetometerCalibration, WMM2025Provider)

    camera, sky, inputs = _setup()
    planned = _planned(inputs, 10 ** 9)[mode]
    images = np.load(_FRAMES)[mode]
    planned = planned[:len(images)]
    location = planned[0].location
    navigator = Navigator(sky, **acc_module.navigator_options(inputs["accelerometer"]))
    gravity = gravity_ned(location.latitude_deg, location.longitude_deg)
    accelerometer = Accelerometer(AccelerometerParameters(), seed=1)
    acc_calibration = AccelerometerCalibration(
        matrix_standard_error_limit=acc_module._MATRIX_STANDARD_ERROR_LIMIT,
        bias_standard_error_limit=acc_module._BIAS_STANDARD_ERROR_LIMIT_MPS2,
        max_condition_number=acc_module._MAXIMUM_CONDITION_NUMBER,
        consecutive_updates=acc_module._CONSECUTIVE_UPDATES,
        max_direction_error_deg=acc_module._MAXIMUM_DIRECTION_ERROR_DEG)
    field_ned = WMM2025Provider().field(location.latitude_deg, location.longitude_deg, location.elevation_m,
                                        location.observation_time).ned_uT
    magnetometer = Magnetometer(seed=1)
    mag_calibration = MagnetometerCalibration(
        constrained=False, indicator_limit=mag_module._INDICATOR_LIMIT,
        offset_indicator_limit=mag_module._OFFSET_INDICATOR_LIMIT,
        max_condition_number=mag_module._MAXIMUM_CONDITION_NUMBER,
        consecutive_updates=mag_module._CONSECUTIVE_UPDATES, reference_scale_ut=mag_module._REFERENCE_SCALE_UT)
    ecef_to_ned = ECEF.ecef_to_ned(location.latitude_deg, location.longitude_deg)

    # warm-up: the first solve loads the tetra3 database; not part of the per-frame cost
    solve_body_attitude(navigator, Config.FRD_CAMERA_TO_BODY, location, planned[0].timestamp,
                        Image.fromarray(images[0]))
    milliseconds, solved, per_frame = [], 0, []
    wall0, cpu0 = time.perf_counter(), time.process_time()
    for index, (frame, pixels) in enumerate(zip(planned, images)):
        tic = time.perf_counter()
        image = Image.fromarray(pixels)
        attitude = solve_body_attitude(navigator, Config.FRD_CAMERA_TO_BODY, location, frame.timestamp, image)
        solved_at = time.perf_counter()
        if attitude is not None:
            solved += 1
            if mode == "accelerometer":
                reading = accelerometer.measure(frame.attitude, gravity_ned=gravity)
                if acc_calibration.consistent(attitude, reading, gravity_ned=gravity):
                    acc_calibration.update(attitude, reading, gravity_ned=gravity)
            elif mode == "magnetometer":
                mag_calibration.update(attitude @ field_ned, magnetometer.measure(frame.attitude @ field_ned))
            else:
                zenith = accelerometer.measure(frame.attitude, gravity_ned=gravity)  # specific force points up
                zenith_ecef = ecef_to_ned.T @ attitude.T @ (zenith / np.linalg.norm(zenith))
                _zenith_location(zenith_ecef / np.linalg.norm(zenith_ecef))
        done = time.perf_counter()
        milliseconds.append((done - tic) * 1e3)
        steps = navigator.last_timings
        per_frame.append({"frame": index, "solved": attitude is not None, "stars": steps["stars"],
                          "roll_deg": frame.roll_deg, "pitch_deg": frame.pitch_deg, "yaw_deg": frame.yaw_deg,
                          "total_ms": (done - tic) * 1e3, "plate_solve_ms": (solved_at - tic) * 1e3,
                          "detect_ms": steps["pixels_ms"] + steps["detect_ms"], "match_ms": steps["match_ms"],
                          "update_ms": (done - solved_at) * 1e3})
    wall, cpu = time.perf_counter() - wall0, time.process_time() - cpu0
    with (_OUT / f"frames_{mode}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, per_frame[0].keys())
        writer.writeheader()
        writer.writerows(per_frame)
    column = lambda key, rows=per_frame: np.array([row[key] for row in rows])
    unsolved = [row for row in per_frame if not row["solved"]]
    return {
        "mode": mode, "frames": len(milliseconds), "solved": solved,
        "mean_ms": float(np.mean(milliseconds)), "p95_ms": float(np.percentile(milliseconds, 95)),
        "plate_solve_mean_ms": float(column("plate_solve_ms").mean()),
        "plate_solve_p95_ms": float(np.percentile(column("plate_solve_ms"), 95)),
        "detect_mean_ms": float(column("detect_ms").mean()), "match_mean_ms": float(column("match_ms").mean()),
        "update_mean_ms": float(column("update_ms").mean()),
        "unsolved_mean_ms": float(column("total_ms", unsolved).mean()) if unsolved else None,
        "stars_mean": float(column("stars").mean()),
        "cpu_load_percent": 100.0 * cpu / wall / os.cpu_count(),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,  # includes catalogue loading
        "rss_mb": _rss_mb(),  # resident memory while processing (after the last frame)
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=50, help="frames per mode (default 50)")
    parser.add_argument("--mode", choices=_MODES, help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.mode:
        print(json.dumps(_process(arguments.mode)))
        return

    from experiments.benchmark import machine_info

    if not (_FRAMES.exists() and (_OUT / "render_seconds.json").exists()):
        _render(arguments.frames if not _FRAMES.exists() else 5)
    rows = []
    for mode in _MODES:
        output = subprocess.run([sys.executable, __file__, "--mode", mode], check=True, capture_output=True,
                                text=True, env={**os.environ, "PYTHONPATH": str(_ROOT)}).stdout
        rows.append(json.loads(output.strip().splitlines()[-1]))
    render = json.loads((_OUT / "render_seconds.json").read_text())
    result = {"machine": machine_info(), "render_mean_s": float(np.mean(render)), "render_frames": len(render),
              "modes": rows}
    (_OUT / "execution_time.json").write_text(json.dumps(result, indent=2))
    with (_OUT / "execution_time.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
