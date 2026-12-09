"""Onboard efficiency benchmark (Section VIII-F, R2.05), from the plate solutions recorded on this computer.

    PYTHONPATH=. python bin/pi_efficiency.py --solutions solutions400 --limit 400

No plate solving is repeated. Every sample of every night, location and direction (the first
--accelerometer-frames of each accelerometer run, all magnetometer and static-position frames) is
consumed once, in plan order, by its procedure, in one process on one core with one thread and one
sensor with the expected parameters. The complete processing time of a sample is its recorded
plate-solve time on this computer (capped at --limit: an unsolved frame costs the whole limit) plus
the update time measured here (gate, eqs. 17-20 and parameter extraction for the accelerometer,
the magnetometer update, the position fix). Convergence is ignored. The simulated sensor reading
is generated outside the timed part.

Writes results/benchmark/efficiency.json and efficiency_frames.csv (one row per sample).
"""

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"  # before numpy is imported

import argparse
import csv
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(_ROOT)
_OUT = _ROOT / "results" / "benchmark"
_CORE = 3
_SOLVE_STEPS = ("pixels_ms", "detect_ms", "match_ms")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recorded_solve_ms(timing: dict, solved: bool, limit_ms: float) -> float:
    """Plate-solve time of one frame under ``limit_ms``: the search stops at the limit when unsolved."""
    search = sum(timing.get(key, 0.0) for key in _SOLVE_STEPS)
    if not solved:
        return min(search, limit_ms)
    return search + timing.get("attitude_ms", 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solutions", type=Path, required=True, help="folder with the <run>.solved.npz files")
    parser.add_argument("--limit", type=float, required=True, help="plate-solve limit (ms) of those solutions")
    parser.add_argument("--position-limit", type=float, help="plate-solve limit of static position (default: --limit)")
    parser.add_argument("--accelerometer-frames", type=int, default=300)
    parser.add_argument("--mode", help="only this procedure (accelerometer, magnetometer, position)")
    arguments = parser.parse_args()
    os.sched_setaffinity(0, {_CORE})

    pipeline = _load("pipeline", _ROOT / "bin" / "experiments.py")
    pi_frames = _load("pi_frames", _ROOT / "bin" / "pi_frames.py")
    from common import ECEF, Sky, gravity_ned
    from experiments import accelerometer_calibration as acc_module
    from experiments import magnetometer_calibration as mag_module
    from experiments import monte_carlo
    from experiments.serialization import load_experiment_outputs
    from experiments.static_position import _ACCELEROMETER_READINGS_PER_IMAGE, _zenith_location
    from imu import (Accelerometer, AccelerometerCalibration, AccelerometerParameters, Magnetometer,
                     MagnetometerCalibration, MagnetometerParameters, WMM2025Provider)

    rng = np.random.default_rng(0)
    expected_noise = float(np.mean(np.abs(np.clip(  # E|clipped N(0, sigma)| of the Monte Carlo draws
        rng.normal(0.0, monte_carlo._ACC_NOISE_SIGMA, 200_000), -monte_carlo._ACC_NOISE_LIMIT,
        monte_carlo._ACC_NOISE_LIMIT))))
    accelerometer_parameters = AccelerometerParameters(noise_stddev=np.full(3, expected_noise))
    magnetometer_parameters = MagnetometerParameters(
        noise_stddev=pipeline._scenario()["magnetometer_parameters"].noise_stddev)

    camera = load_experiment_outputs(pipeline._OUTPUT_CACHE)["renderer"].camera
    jobs = pi_frames._jobs(pipeline, camera, Sky(magnitude_limit=7))
    rows, update_s = [], 0.0
    cpu0 = time.process_time()
    for number, (name, (planned, _options)) in enumerate(jobs.items(), start=1):
        mode = name.split("_")[0]
        if arguments.mode and mode != arguments.mode:
            continue
        if mode == "accelerometer":
            planned = planned[:arguments.accelerometer_frames]
        data = np.load(arguments.solutions / f"{name}.solved.npz")
        attitudes, timings = data["attitudes"], json.loads(str(data["timings"]))
        location = planned[0].location
        gravity = gravity_ned(location.latitude_deg, location.longitude_deg)
        ecef_to_ned = ECEF.ecef_to_ned(location.latitude_deg, location.longitude_deg)
        accelerometer = Accelerometer(accelerometer_parameters, seed=number)
        magnetometer = Magnetometer(magnetometer_parameters, seed=number)
        field_ned = WMM2025Provider().field(location.latitude_deg, location.longitude_deg, location.elevation_m,
                                            location.observation_time).ned_uT
        acc_calibration = AccelerometerCalibration(
            matrix_standard_error_limit=acc_module._MATRIX_STANDARD_ERROR_LIMIT,
            bias_standard_error_limit=acc_module._BIAS_STANDARD_ERROR_LIMIT_MPS2,
            max_condition_number=acc_module._MAXIMUM_CONDITION_NUMBER,
            consecutive_updates=acc_module._CONSECUTIVE_UPDATES,
            max_direction_error_deg=acc_module._MAXIMUM_DIRECTION_ERROR_DEG,
            min_samples=acc_module._MINIMUM_SAMPLES)
        mag_calibration = MagnetometerCalibration(
            constrained="One-constrained-turn" in name, indicator_limit=mag_module._INDICATOR_LIMIT,
            offset_indicator_limit=mag_module._OFFSET_INDICATOR_LIMIT,
            max_condition_number=mag_module._MAXIMUM_CONDITION_NUMBER,
            consecutive_updates=mag_module._CONSECUTIVE_UPDATES, reference_scale_ut=mag_module._REFERENCE_SCALE_UT)
        for index, frame in enumerate(planned):
            solved = bool(np.isfinite(attitudes[index]).all())
            attitude = attitudes[index] if solved else None
            if mode == "magnetometer":
                reading = magnetometer.measure(frame.attitude @ field_ned)
            else:
                count = 1 if mode == "accelerometer" else _ACCELEROMETER_READINGS_PER_IMAGE
                readings = [accelerometer.measure(frame.attitude, gravity_ned=gravity) for _ in range(count)]
            tic = time.perf_counter()
            if attitude is not None:
                if mode == "accelerometer":
                    if acc_calibration.consistent(attitude, readings[0], gravity_ned=gravity):
                        acc_calibration.update(attitude, readings[0], gravity_ned=gravity)
                elif mode == "magnetometer":
                    mag_calibration.update(attitude @ field_ned, reading)
                else:
                    zenith = np.mean(readings, axis=0)
                    zenith_ecef = ecef_to_ned.T @ attitude.T @ (zenith / np.linalg.norm(zenith))
                    try:
                        _zenith_location(zenith_ecef / np.linalg.norm(zenith_ecef))
                    except (ValueError, np.linalg.LinAlgError):
                        pass
            update_ms = (time.perf_counter() - tic) * 1e3
            update_s += update_ms / 1e3
            limit = arguments.position_limit if mode == "position" and arguments.position_limit else arguments.limit
            solve_ms = recorded_solve_ms(timings[index], solved, limit)
            rows.append({"mode": mode, "run": name, "frame": index, "solved": solved,
                         "solve_ms": solve_ms, "update_ms": update_ms, "total_ms": solve_ms + update_ms})
    cpu = time.process_time() - cpu0
    _OUT.mkdir(parents=True, exist_ok=True)
    with (_OUT / "efficiency_frames.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {"core": _CORE, "limit_ms": arguments.limit, "position_limit_ms": arguments.position_limit, "samples": len(rows),
               "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
               "process_cpu_s": cpu, "update_s": update_s}
    for mode in ("accelerometer", "magnetometer", "position", "all"):
        selected = [row for row in rows if mode in ("all", row["mode"])]
        if not selected:
            continue
        total = np.array([row["total_ms"] for row in selected])
        summary[mode] = {
            "samples": len(selected), "solved": int(sum(row["solved"] for row in selected)),
            "mean_ms": float(total.mean()), "median_ms": float(np.median(total)),
            "p95_ms": float(np.percentile(total, 95)), "max_ms": float(total.max()),
            "over_200ms_percent": float(100 * (total > 200).mean()),
            "solve_mean_ms": float(np.mean([row["solve_ms"] for row in selected])),
            "update_mean_ms": float(np.mean([row["update_ms"] for row in selected])),
            "update_max_ms": float(np.max([row["update_ms"] for row in selected])),
            "core_load_at_0.2s_percent": float(total.mean() / 2.0),
        }
    (_OUT / "efficiency.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
