"""Plate-solve time vs. success for solver time limits and pattern-star limits (benchmark frames).

    PYTHONPATH=. python bin/solve_sweep.py     -> results/benchmark/solve_sweep.csv
"""
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

_ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(_ROOT)
spec = importlib.util.spec_from_file_location("benchmark", _ROOT / "bin" / "benchmark.py")
bm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm)

from celestial_nav import Navigator  # noqa: E402
from common import Config  # noqa: E402
from experiments import accelerometer_calibration  # noqa: E402
from experiments.common import solve_body_attitude  # noqa: E402

CONFIGS = [(30, None), (30, 1000), (30, 500), (30, 300), (30, 200), (30, 100), (20, None), (16, None), (12, None)]


def main():
    camera, sky, inputs = bm._setup()
    images = np.load(bm._FRAMES)
    planned = bm._planned(inputs, 10 ** 9)
    options = accelerometer_calibration.navigator_options(inputs["accelerometer"])
    rows = []
    for stars, timeout in CONFIGS:
        navigator = Navigator(sky, pattern_checking_stars=stars, solve_timeout_ms=timeout, **options)
        first = planned["accelerometer"][0]
        solve_body_attitude(navigator, Config.FRD_CAMERA_TO_BODY, first.location, first.timestamp,
                            Image.fromarray(images["accelerometer"][0]))  # warm-up (database load)
        for mode in bm._MODES:
            times, solved, wrong = [], 0, 0
            for frame, pixels in zip(planned[mode], images[mode]):
                tic = time.perf_counter()
                attitude = solve_body_attitude(navigator, Config.FRD_CAMERA_TO_BODY, frame.location,
                                               frame.timestamp, Image.fromarray(pixels))
                times.append((time.perf_counter() - tic) * 1e3)
                if attitude is not None:
                    solved += 1
                    error = Rotation.from_matrix(attitude @ frame.attitude.T).magnitude()
                    wrong += np.degrees(error) > 1.0
            times = np.array(times)
            rows.append({"pattern_checking_stars": stars, "timeout_ms": timeout or "", "mode": mode,
                         "frames": len(times), "solved": solved, "wrong": int(wrong),
                         "mean_ms": times.mean(), "median_ms": np.median(times),
                         "p95_ms": np.percentile(times, 95), "max_ms": times.max()})
            print({k: round(v, 1) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    with (bm._OUT / "solve_sweep.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
