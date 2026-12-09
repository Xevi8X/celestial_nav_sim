"""Re-run only the static-position part of the Monte Carlo study (results/monte_carlo/outputs.pkl).

    CELESTIAL_NAV_SOLVE_TIMEOUT_MS=400 CELESTIAL_NAV_POSITION_SOLVE_TIMEOUT_MS=<T> PYTHONPATH=. python bin/mc_position.py

The accelerometer and magnetometer results, and the accelerometer models the position step
corrects with, are taken from the saved outputs; the draws are the same seeded ones. Rewrites
outputs.pkl (the previous one is kept as outputs_before_position.pkl) and all the reports.
"""

import dataclasses
import importlib.util
import logging
import pickle
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(_ROOT)


def _pipeline():
    spec = importlib.util.spec_from_file_location("pipeline", _ROOT / "bin" / "experiments.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _season(args):
    month, repetitions, camera, accelerometer_models = args
    from common import Sky
    from experiments import static_position
    from experiments.common import seed
    from experiments.monte_carlo import draw_sensor_parameters

    pipeline = _pipeline()
    scenario = pipeline._scenario()
    sky = Sky(magnitude_limit=7)
    _, _, position_input = pipeline._experiment_inputs(camera, sky, scenario)
    logging.getLogger(static_position.__name__).setLevel(logging.WARNING)
    locations = tuple(dataclasses.replace(location, observation_time=location.observation_time.replace(month=month))
                      for location in scenario["locations"])
    draws = [draw_sensor_parameters(np.random.default_rng(seed(pipeline._RANDOM_SEED, "monte-carlo", month, repetition)),
                                    scenario["magnetometer_parameters"].noise_stddev)
             for repetition in range(repetitions)]
    output = static_position.run(dataclasses.replace(
        position_input, locations=locations, repetitions=repetitions, keep_traces=False,
        true_accelerometer_parameters=tuple(accelerometer for accelerometer, _ in draws),
        accelerometer_models=accelerometer_models), pipeline._frame_store(camera, sky))
    return month, output


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from experiments.monte_carlo import report_monte_carlo
    from experiments.serialization import load_experiment_outputs

    pipeline = _pipeline()
    directory = pipeline._MONTE_CARLO_DIRECTORY
    seasons = pickle.load((directory / "outputs.pkl").open("rb"))
    repetitions = max(row["repetition"] for row in seasons[min(seasons)]["position"].results) + 1
    camera = load_experiment_outputs(pipeline._OUTPUT_CACHE)["renderer"].camera
    with ProcessPoolExecutor(max_workers=len(seasons)) as pool:
        for month, output in pool.map(_season, [(month, repetitions, camera, outputs["accelerometer"].models)
                                                for month, outputs in seasons.items()]):
            seasons[month] = {**seasons[month], "position": output}
            logging.info("Static position, month %d: done", month)
    shutil.copy2(directory / "outputs.pkl", directory / "outputs_before_position.pkl")
    with (directory / "outputs.pkl").open("wb") as file:
        pickle.dump(seasons, file)
    for path in report_monte_carlo(seasons, directory):
        logging.info("Wrote %s", path)


if __name__ == "__main__":
    main()
