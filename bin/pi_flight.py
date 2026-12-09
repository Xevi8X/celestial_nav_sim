"""Onboard benchmark (Section VIII-F, R2.05): each procedure once, as in flight, on one CPU core.

    CELESTIAL_NAV_SOLVE_TIMEOUT_MS=180 PYTHONPATH=. python bin/pi_flight.py

Runs the real experiment code (accelerometer calibration, magnetometer calibration, static
position) for one repetition at the first scenario location, with every frame plate-solved
live (cached solutions are ignored) in one process pinned to one core with one thread per
library. Frame decoding stands in for the camera: it runs on another core and its time is
excluded. Cool-down waits (CELESTIAL_NAV_COOL_C, passively cooled test unit) are excluded too.

Writes results/benchmark/flight.json and flight_<mode>.csv (per-frame timings).
With a mode argument (accelerometer, magnetometer, position) only that procedure runs, in a fresh
process, so its peak RSS is its own (ru_maxrss never decreases within a process); it writes
flight_<mode>.json. Position then reads the accelerometer models saved by the accelerometer run.
"""

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"  # before numpy is imported

import csv
import dataclasses
import importlib.util
import json
import pickle
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(_ROOT)
_OUT = _ROOT / "results" / "benchmark"
_CORE, _CAMERA_CORE = 3, 0

_popen = subprocess.Popen


class _CameraPopen(_popen):
    """ffmpeg (the 'camera') runs on its own core."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("preexec_fn", lambda: os.sched_setaffinity(0, {_CAMERA_CORE}))
        super().__init__(*args, **kwargs)


def main():
    os.sched_setaffinity(0, {_CORE})
    subprocess.Popen = _CameraPopen
    import cv2
    cv2.setNumThreads(1)
    from experiments import frames as frames_module
    from experiments import accelerometer_calibration, magnetometer_calibration, static_position
    from experiments.frames import FrameStore

    spec = importlib.util.spec_from_file_location("pipeline", _ROOT / "bin" / "experiments.py")
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)
    from common import Sky
    from experiments.serialization import load_experiment_outputs

    class LiveStore(FrameStore):
        def solutions(self, name, frames, options):
            return None  # solve every frame now, as on board

    camera = load_experiment_outputs(pipeline._OUTPUT_CACHE)["renderer"].camera
    sky = Sky(magnitude_limit=7)
    base = pipeline._frame_store(camera, sky)
    store = LiveStore(base.directory, camera, base.camera_to_body, base.magnitude_limit)
    inputs = pipeline._experiment_inputs(camera, sky, pipeline._scenario())
    first = inputs[0].locations[:1]
    _OUT.mkdir(parents=True, exist_ok=True)
    summary = {"core": _CORE, "solve_timeout_ms": os.environ.get("CELESTIAL_NAV_SOLVE_TIMEOUT_MS"),
               "location": first[0].name}
    only = sys.argv[1] if len(sys.argv) > 1 else None
    models_path = _OUT / "accelerometer_models.pkl"
    summary["rss_before_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    previous_accelerometer = None
    for mode, module, experiment_input in (("accelerometer", accelerometer_calibration, inputs[0]),
                                           ("magnetometer", magnetometer_calibration, inputs[1]),
                                           ("position", static_position, inputs[2])):
        if only and mode != only:
            continue
        changes = {"locations": first, "repetitions": 1, "keep_traces": True}
        if mode == "position":
            changes["accelerometer_models"] = (previous_accelerometer.models if previous_accelerometer
                                               else pickle.loads(models_path.read_bytes()))
        experiment_input = dataclasses.replace(experiment_input, **changes)
        cooled0, cpu0, wall0 = frames_module.cooled_s, time.process_time(), time.perf_counter()
        output = module.run(experiment_input, store)
        wall = time.perf_counter() - wall0
        cpu, cooled = time.process_time() - cpu0, frames_module.cooled_s - cooled0
        if mode == "accelerometer":
            previous_accelerometer = output
            models_path.write_bytes(pickle.dumps(output.models))
        rows = [dict(row) for row in output.timings]
        read_s = sum(row.get("read_ms") or 0.0 for row in rows) / 1e3
        compute = wall - cooled - read_s
        solve_ms = np.array([sum(row.get(key) or 0.0 for key in ("pixels_ms", "detect_ms", "match_ms"))
                             for row in rows])
        with (_OUT / f"flight_{mode}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, sorted({key for row in rows for key in row}))
            writer.writeheader()
            writer.writerows(rows)
        summary[mode] = {
            "frames": len(rows),
            "solved": int(sum(1 for row in rows if row.get("solved", row.get("match_ms") is not None))),
            "compute_s": compute, "wall_s": wall, "cooled_s": cooled, "camera_read_s": read_s,
            "per_frame_mean_ms": 1e3 * compute / len(rows),
            "solve_mean_ms": float(solve_ms.mean()), "solve_p95_ms": float(np.percentile(solve_ms, 95)),
            "solve_max_ms": float(solve_ms.max()),
            "update_mean_ms": 1e3 * compute / len(rows) - float(solve_ms.mean()),
            "cpu_load_percent_of_core": 100.0 * cpu / compute,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            "results": [{key: value for key, value in dict(row).items() if np.isscalar(value) or value is None}
                        for row in output.results],
        }
        print(json.dumps({mode: {k: v for k, v in summary[mode].items() if k != "results"}}, default=str),
              flush=True)
    (_OUT / (f"flight_{only}.json" if only else "flight.json")).write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
