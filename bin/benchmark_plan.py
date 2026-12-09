"""Plate-solve timing over the whole plan: every location and direction, every frame once.

    PYTHONPATH=. python bin/benchmark_plan.py render      # PC: frames into .frames_bench/
    PYTHONPATH=. python bin/benchmark_plan.py solve [--timeouts none 150]

Frames per mode (one season, the pipeline's): accelerometer 4 locations x 4 initial
directions x one maneuver period (50 frames); magnetometer 4 locations x both patterns
(96 + 24); static position 4 locations x 4 directions x 25 frames. `solve` plate-solves each
frame once per timeout, serially, and writes results/benchmark/plan_frames.csv (per frame)
and plan_summary.csv (per mode and timeout).
"""

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(_ROOT)
spec = importlib.util.spec_from_file_location("benchmark", _ROOT / "bin" / "benchmark.py")
bm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm)

from celestial_nav import Navigator  # noqa: E402
from common import Config  # noqa: E402
from experiments import accelerometer_calibration, magnetometer_calibration, static_position  # noqa: E402
from experiments.common import solve_body_attitude  # noqa: E402
from experiments.frames import FrameStore  # noqa: E402

_STORE = _ROOT / ".frames_bench"
_COUNTS = {"accelerometer": 50, "magnetometer": None, "position": 25}  # None: the whole pattern


def _runs(inputs):
    modules = {"accelerometer": accelerometer_calibration, "magnetometer": magnetometer_calibration,
               "position": static_position}
    runs = {}
    for mode, module in modules.items():
        for name, frames in module.plan(inputs[mode]).items():
            runs[name] = (mode, frames[:_COUNTS[mode]] if _COUNTS[mode] else frames)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("render", "solve"))
    parser.add_argument("--timeouts", nargs="+", default=["none", "150"])
    arguments = parser.parse_args()

    camera, sky, inputs = bm._setup()
    store = FrameStore(_STORE, camera, Config.FRD_CAMERA_TO_BODY, sky.magnitude_limit)
    runs = _runs(inputs)
    if arguments.action == "render":
        store.render({name: frames for name, (_, frames) in runs.items()})
        return

    options = accelerometer_calibration.navigator_options(inputs["accelerometer"])
    options.pop("solve_timeout_ms", None)
    rows = []
    for timeout in arguments.timeouts:
        limit = None if timeout == "none" else float(timeout)
        navigator = Navigator(sky, solve_timeout_ms=limit, **options)
        warm = next(iter(runs.values()))[1][0]
        solve_body_attitude(navigator, Config.FRD_CAMERA_TO_BODY, warm.location, warm.timestamp,
                            next(store.read(next(iter(runs)), next(iter(runs.values()))[1])))  # database load
        for name, (mode, frames) in runs.items():
            images = list(store.read(name, frames))  # decode first: ffmpeg must not compete with the timed solve
            for index, (frame, image) in enumerate(zip(frames, images)):
                tic = time.perf_counter()
                attitude = solve_body_attitude(navigator, Config.FRD_CAMERA_TO_BODY, frame.location,
                                               frame.timestamp, image)
                elapsed = (time.perf_counter() - tic) * 1e3
                error = (np.degrees(Rotation.from_matrix(attitude @ frame.attitude.T).magnitude())
                         if attitude is not None else None)
                rows.append({"timeout_ms": timeout, "mode": mode, "run": name, "frame": index,
                             "location": frame.location.name, "solved": attitude is not None,
                             "wrong": error is not None and error > 1.0,
                             "stars": navigator.last_timings["stars"], "solve_ms": elapsed})
        print(f"timeout {timeout}: done", flush=True)
    bm._OUT.mkdir(parents=True, exist_ok=True)
    with (bm._OUT / "plan_frames.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for timeout in arguments.timeouts:
        for mode in ("accelerometer", "magnetometer", "position", "all"):
            group = [r for r in rows if r["timeout_ms"] == timeout and mode in (r["mode"], "all")]
            ms = np.array([r["solve_ms"] for r in group])
            summary.append({"timeout_ms": timeout, "mode": mode, "frames": len(group),
                            "solved": sum(r["solved"] for r in group), "wrong": sum(r["wrong"] for r in group),
                            "mean_ms": ms.mean(), "median_ms": np.median(ms),
                            "p95_ms": np.percentile(ms, 95), "max_ms": ms.max()})
            print({k: round(v, 1) if isinstance(v, float) else v for k, v in summary[-1].items()}, flush=True)
    with (bm._OUT / "plan_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
