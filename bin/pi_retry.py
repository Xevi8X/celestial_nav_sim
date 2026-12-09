"""Retry, with a longer limit, every frame the companion computer did not solve within the first limit.

    CELESTIAL_NAV_SOLVE_TIMEOUT_MS=180 CELESTIAL_NAV_COOL_C=77 PYTHONPATH=. python bin/pi_retry.py --limit 1000

Reads each run's <run>.solved.npz (solved with the first limit, from the environment) and
solves its unsolved frames again with --limit ms (whole frame, detection included), writing
<run>.retry<limit>.npz: frame indices, attitudes and per-frame timings. tetra3's search order
is deterministic, so a frame solved after t ms here is solved by any limit above t: one run
with a long limit gives the result for every shorter one. Resumable: finished runs are skipped.
"""

import argparse
import importlib.util
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(_ROOT)
LOGGER = logging.getLogger("pi_retry")


def _prefetched(iterator, depth=2):
    """Decode the next frames (ffmpeg, other cores) while the current one is solved."""
    import queue
    import threading

    items, done = queue.Queue(depth), object()

    def fill():
        try:
            for item in iterator:
                items.put(item)
            items.put(done)
        except Exception as error:  # re-raised in the solving loop, never silently short
            items.put(error)

    threading.Thread(target=fill, daemon=True).start()
    while (item := items.get()) is not done:
        if isinstance(item, Exception):
            raise item
        yield item


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=float, required=True, help="retry limit per frame (ms)")
    parser.add_argument("--match", default="", help="only runs whose name contains this text")
    parser.add_argument("--unrefined", action="store_true",
                        help="retry the frames solved only at the first limit (refinement skipped) instead of the unsolved")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    pipeline = load("pipeline", _ROOT / "bin" / "experiments.py")
    pi_frames = load("pi_frames", _ROOT / "bin" / "pi_frames.py")
    from celestial_nav import Navigator
    from common import Sky
    from experiments.common import solve_body_attitude
    from experiments.frames import _cool_down
    from experiments.serialization import load_experiment_outputs

    camera = load_experiment_outputs(pipeline._OUTPUT_CACHE)["renderer"].camera
    sky = Sky(magnitude_limit=7)
    store = pipeline._frame_store(camera, sky)
    jobs = pi_frames._jobs(pipeline, camera, sky)
    tag = f"{'refine' if arguments.unrefined else 'retry'}{arguments.limit:g}"
    first_limit = float(os.environ["CELESTIAL_NAV_SOLVE_TIMEOUT_MS"])
    for number, (name, (frames, options)) in enumerate(jobs.items(), start=1):
        target = store.directory / f"{name}.{tag}.npz"
        if target.exists() or arguments.match not in name:
            continue
        if not store._solutions_match(name, frames, options):
            raise RuntimeError(f"{name}: no solutions for the first limit; run pi_frames.py solve first")
        first_file = np.load(store._solutions_path(name))
        first, first_timings = first_file["attitudes"], json.loads(str(first_file["timings"]))
        solved = [np.isfinite(first[index]).all() for index in range(len(frames))]
        # The refinement is skipped once the limit has passed: such a frame ends at the limit.
        at_limit = [sum(first_timings[index].get(key) or 0.0 for key in ("pixels_ms", "detect_ms", "match_ms"))
                    >= first_limit - 1.0 for index in range(len(frames))]
        failed = [index for index in range(len(frames))
                  if (solved[index] and at_limit[index] if arguments.unrefined else not solved[index])]
        if not failed:
            np.savez(target, indices=np.zeros(0, dtype=int), attitudes=np.zeros((0, 3, 3)), timings="[]")
            continue
        navigator = Navigator(sky, **{**options, "solve_timeout_ms": arguments.limit})
        attitudes, timings = np.full((len(failed), 3, 3), np.nan), []
        position = 0
        images = _prefetched(store.read_selected(name, frames, failed))
        try:
            for index, image in images:
                frame = frames[index]
                _cool_down()
                attitude = solve_body_attitude(navigator, store.camera_to_body, frame.location, frame.timestamp,
                                               image)
                if attitude is not None:
                    attitudes[position] = attitude
                timings.append(dict(navigator.last_timings))
                position += 1
        finally:
            images.close()
        if position != len(failed):
            raise RuntimeError(f"{name}: {position} of {len(failed)} frames read")
        with open(target.with_suffix(".tmp"), "wb") as file:
            np.savez(file, indices=np.array(failed, dtype=int), attitudes=attitudes, timings=json.dumps(timings))
        target.with_suffix(".tmp").replace(target)
        LOGGER.info("Retried %s (%d/%d): %d of %d solved", name, number, len(jobs),
                    int(np.isfinite(attitudes).all(axis=(1, 2)).sum()), len(failed))


if __name__ == "__main__":
    main()
