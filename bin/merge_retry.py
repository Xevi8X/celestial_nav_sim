"""Merge the companion computer's plate solutions into the solutions for the final limits.

    CELESTIAL_NAV_SOLVE_TIMEOUT_MS=180 PYTHONPATH=. python bin/merge_retry.py --limit 400 \\
        --position-limit 2000 --retry results/pi5/retry600:retry600 \\
        --retry results/pi5/retry3000:retry3000 --refine results/pi5/refine3000:refine3000

Inputs: the first pass with CELESTIAL_NAV_SOLVE_TIMEOUT_MS (in --first), retries of its unsolved
frames (--retry DIR:TAG, later ones win, a missing file is skipped) and of its frames that hit
the first limit before the refinement (--refine DIR:TAG; their first attitude is unrefined).
A frame counts as solved when its full solution, refinement included, took at most the limit
(--position-limit for static position): tetra3's search is deterministic, so this equals
solving with that limit from the start. Writes <run>.solved.npz into the frame store.
"""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(_ROOT)
_SOLVE_STEPS = ("pixels_ms", "detect_ms", "match_ms")


def solve_ms(timing: dict) -> float:
    return sum(timing.get(key) or 0.0 for key in _SOLVE_STEPS)


def merge_run(first_attitudes, first_timings, first_limit, retries, limit):
    """Attitudes and timings of one run under `limit`; `retries` = [(indices, attitudes, timings)]."""
    attitudes = np.full_like(first_attitudes, np.nan)
    timings = list(first_timings)
    for index, (attitude, timing) in enumerate(zip(first_attitudes, first_timings)):
        # A first-pass solution ending at the first limit skipped its refinement: not usable.
        if np.isfinite(attitude).all() and solve_ms(timing) < first_limit - 1.0:
            attitudes[index] = attitude
    for indices, retry_attitudes, retry_timings in retries:
        for index, attitude, timing in zip(indices, retry_attitudes, retry_timings):
            timings[index] = {**timing, "retry": True}
            attitudes[index] = attitude if np.isfinite(attitude).all() and solve_ms(timing) <= limit else np.nan
    return attitudes, timings


def _self_check():
    eye, nan = np.eye(3), np.full((3, 3), np.nan)
    first = np.stack([eye, eye, nan, nan])
    timings = [{"match_ms": 50}, {"match_ms": 180}, {"match_ms": 180}, {"match_ms": 180}]
    refine = ([1], np.stack([2 * eye]), [{"match_ms": 300}])
    retry = ([2, 3], np.stack([3 * eye, 4 * eye]), [{"match_ms": 350}, {"match_ms": 500}])
    attitudes, _ = merge_run(first, timings, 180.0, [retry, refine], 400.0)
    assert attitudes[0][0, 0] == 1 and attitudes[1][0, 0] == 2 and attitudes[2][0, 0] == 3
    assert np.isnan(attitudes[3]).all()
    attitudes, _ = merge_run(first, timings, 180.0, [retry], 200.0)
    assert np.isnan(attitudes[1]).all() and np.isnan(attitudes[2]).all()


def main():
    _self_check()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=float, required=True)
    parser.add_argument("--position-limit", type=float)
    parser.add_argument("--retry", action="append", default=[], help="DIR:TAG of a retry of unsolved frames")
    parser.add_argument("--refine", action="append", default=[], help="DIR:TAG of a retry of unrefined frames")
    parser.add_argument("--first", type=Path, default=_ROOT / ".frames_solved_first")
    arguments = parser.parse_args()
    first_limit = float(os.environ["CELESTIAL_NAV_SOLVE_TIMEOUT_MS"])

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    pipeline = load("pipeline", _ROOT / "bin" / "experiments.py")
    pi_frames = load("pi_frames", _ROOT / "bin" / "pi_frames.py")
    from common import Sky
    from experiments.frames import _solution_key
    from experiments.serialization import load_experiment_outputs

    camera = load_experiment_outputs(pipeline._OUTPUT_CACHE)["renderer"].camera
    sky = Sky(magnitude_limit=7)
    store = pipeline._frame_store(camera, sky)
    counts = {"frames": 0, "solved": 0}
    for name, (frames, options) in pi_frames._jobs(pipeline, camera, sky).items():
        path = store._solutions_path(name)
        first = np.load(arguments.first / path.name)
        expected = json.loads(json.dumps({**options, "solve_timeout_ms": first_limit}))
        if json.loads(str(first["key"]))["navigator"] != expected:
            raise RuntimeError(f"{name}: first-pass solutions in {arguments.first} are for other options")
        retries = []
        for source in arguments.retry + arguments.refine:
            directory, tag = source.split(":")
            retry_path = Path(directory) / f"{name}.{tag}.npz"
            if source in arguments.retry and not retry_path.exists():
                continue  # e.g. the position-only retry for a calibration run
            retry = np.load(retry_path)
            retries.append((retry["indices"], retry["attitudes"], json.loads(str(retry["timings"]))))
        position = name.startswith("position_") and arguments.position_limit
        limit = arguments.position_limit if position else arguments.limit
        attitudes, timings = merge_run(first["attitudes"], json.loads(str(first["timings"])), first_limit,
                                       retries, limit)
        counts["frames"] += len(frames)
        counts["solved"] += int(np.isfinite(attitudes).all(axis=(1, 2)).sum())
        key = _solution_key({**options, "solve_timeout_ms": limit})
        with open(path.with_suffix(".tmp"), "wb") as file:
            np.savez(file, attitudes=attitudes, timings=json.dumps(timings), key=key)
        path.with_suffix(".tmp").replace(path)
    print(json.dumps({**counts, "solved_percent": 100 * counts["solved"] / counts["frames"]}))


if __name__ == "__main__":
    main()
