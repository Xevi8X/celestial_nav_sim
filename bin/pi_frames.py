"""Render, then plate-solve, every Monte Carlo frame on this machine (the companion computer).

    PYTHONPATH=. python bin/pi_frames.py render            # all seasons, videos kept in .frames/
    CELESTIAL_NAV_SOLVE_TIMEOUT_MS=180 PYTHONPATH=. python bin/pi_frames.py solve

The two phases are separate so that rendering never competes with the timed plate solve;
`solve` uses one worker, as on board. Copy the resulting .frames/*.solved.npz (and the run
CSVs) to the PC and run `bin/experiments.py --monte-carlo N` there with the same
CELESTIAL_NAV_SOLVE_TIMEOUT_MS: the cached solutions, with their per-frame timings, are used.
"""

import argparse
import dataclasses
import importlib.util
import logging
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(_ROOT)


def _jobs(pipeline, camera, sky):
    from experiments import accelerometer_calibration, magnetometer_calibration, static_position

    inputs = pipeline._experiment_inputs(camera, sky, pipeline._scenario())
    seasonal = pipeline._seasonal_locations(inputs[0].locations)
    jobs = {}
    for module, experiment_input in zip((accelerometer_calibration, magnetometer_calibration, static_position),
                                        inputs):
        options = module.navigator_options(experiment_input)
        for name, planned in module.plan(dataclasses.replace(experiment_input, locations=seasonal)).items():
            jobs[name] = (planned, options)
    return jobs


COOL_C = 65.0
_THERMAL = Path("/sys/class/thermal/thermal_zone0/temp")


def _cool_down():
    while _THERMAL.exists() and int(_THERMAL.read_text()) / 1000 > COOL_C:
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("render", "solve"))
    parser.add_argument("--workers", type=int, help="render workers (default: the frame store's)")
    parser.add_argument("--skip", type=Path, help="file with run names not to render (rendered elsewhere)")
    parser.add_argument("--only", type=Path, help="file with the only run names to render, one by one")
    parser.add_argument("--store", type=Path, help="frame-store directory (default: .frames)")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    spec = importlib.util.spec_from_file_location("pipeline", _ROOT / "bin" / "experiments.py")
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)
    from common import Sky
    from experiments.serialization import load_experiment_outputs

    camera = load_experiment_outputs(pipeline._OUTPUT_CACHE)["renderer"].camera
    sky = Sky(magnitude_limit=7)
    store = pipeline._frame_store(camera, sky)
    if arguments.store:
        from experiments.frames import FrameStore
        store = FrameStore(arguments.store, camera, store.camera_to_body, store.magnitude_limit)
    jobs = _jobs(pipeline, camera, sky)
    if arguments.action == "render" and arguments.only:
        # helper machine: one run at a time, waiting while the outgoing queue is full
        for name in arguments.only.read_text().split():
            while sum(f.stat().st_size for f in store.directory.glob("*.mkv")) > 30e9:
                time.sleep(20)
            store.render({name: jobs[name][0]}, workers=1)
    elif arguments.action == "render":
        skip = set(arguments.skip.read_text().split()) if arguments.skip else set()
        store.render({name: planned for name, (planned, _) in jobs.items() if name not in skip},
                     workers=arguments.workers)
    else:
        # One run at a time; before each, cool below COOL_C so that no timed solve runs hot
        # (the test unit has no active cooling; the final installation will).
        for name, job in jobs.items():
            _cool_down()
            store.solve({name: job}, workers=1)


if __name__ == "__main__":
    main()
