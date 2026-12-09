"""Run and report the complete experiment pipeline."""

from __future__ import annotations

import argparse
import dataclasses
import time
import datetime as dt
import logging
import numpy as np
import os
from pathlib import Path
import sys

from common import ImageData
from PIL import Image


LOGGER = logging.getLogger(__name__)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_RESULTS_DIRECTORY = _REPOSITORY_ROOT / "results"
_MONTE_CARLO_DIRECTORY = _RESULTS_DIRECTORY / "monte_carlo"
_OUTPUT_CACHE = _RESULTS_DIRECTORY / "experiment_outputs.pkl"
_FRAMES_DIRECTORY = _REPOSITORY_ROOT / ".frames"
_RANDOM_SEED = 20260805
_REPETITIONS = 1
# Frames are pre-rendered for four nights spread over the year (same UTC hour, local
# midnight); the article pipeline runs on the first, Monte Carlo runs use all four.
_SEASON_MONTHS = (1, 4, 7, 10)

_SECRET_LOCATION = (0.0, 0.0, 0.0)

_RAW_DIRECTORY = _REPOSITORY_ROOT.parent / "article" / ".data" / "20260830_TARGOWO"
# Sessions shown in the real-versus-rendered figure, in the order of _MARKED_IMAGES.
# (session, frame) of the figure images: 200 ms frames whose FOV and k are close to the average model
_FIGURE_FRAMES = (("20260829_221922", 1), ("20260829_222103", 2), ("20260829_222338", 3))
_FIGURE_EXPOSURE = "200ms"
_MIN_EXPOSURE_MS = 0  # every frame; one without a plate solution is skipped by the tuning


def _images():
    """Every real RAW frame of the capture (empty files skipped), figure frames first."""
    from common import Io

    frames = sorted(path for path in _RAW_DIRECTORY.glob("*/*ms/frame_*.raw")
                    if path.stat().st_size and int(path.parent.name[:-2]) >= _MIN_EXPOSURE_MS)
    figure = [_RAW_DIRECTORY / session / _FIGURE_EXPOSURE / f"frame_{frame:09d}.raw" for session, frame in _FIGURE_FRAMES]
    ordered = figure + [path for path in frames if path not in figure]
    images = []
    for path in ordered:
        try:
            images.append(Io.load_raw(path, *_SECRET_LOCATION))
        except ValueError as error:  # truncated frame (interrupted capture)
            LOGGER.warning("Skipping RAW frame: %s", error)
    return images


_MARKED_IMAGES = [
    Image.open(_REPOSITORY_ROOT / ".data" / "big_dipper_mark.jpg"),
    Image.open(_REPOSITORY_ROOT / ".data" / "cassiopeia_mark.jpg"),
    Image.open(_REPOSITORY_ROOT / ".data" / "lyra_mark.jpg"),
]

# The root must precede bin/, or this script shadows the experiments package.
sys.path.insert(0, str(_REPOSITORY_ROOT))


def _scenario() -> dict[str, object]:
    from experiments.common import Location, assembly_rotation
    from imu import AccelerometerParameters, MagnetometerParameters

    locations = (
        Location(
            "Warsaw",
            52.2297,
            21.0122,
            100.0,
            dt.datetime(2026, 1, 15, 23, tzinfo=dt.timezone.utc),
        ),
        Location(
            "New York",
            40.7128,
            -74.0060,
            10.0,
            dt.datetime(2026, 1, 16, 5, tzinfo=dt.timezone.utc),
        ),
        Location(
            "Sao Paulo",
            -23.5505,
            -46.6333,
            760.0,
            dt.datetime(2026, 1, 16, 3, tzinfo=dt.timezone.utc),
        ),
        Location(
            "Sydney",
            -33.8688,
            151.2093,
            58.0,
            dt.datetime(2026, 1, 15, 13, tzinfo=dt.timezone.utc),
        ),
    )
    accelerometer_parameters = AccelerometerParameters(
        assembly_matrix=assembly_rotation((0.8, -0.6, 1.0)),
        axis_scale=(1.025, 0.980, 1.012),
        bias=(0.08, -0.05, 0.12),
        noise_stddev=(0.02, 0.02, 0.02),
    )
    magnetometer_parameters = MagnetometerParameters(
        transformation_matrix=np.asarray((
            (1.04, 0.03, -0.02),
            (-0.01, 0.96, 0.025),
            (0.015, -0.02, 1.02),
        )),
        offset=np.asarray((6.0, -4.0, 3.0)),
        noise_stddev=np.asarray((0.03, 0.03, 0.03)),
    )
    return {
        "locations": locations,
        "accelerometer_parameters": accelerometer_parameters,
        "magnetometer_parameters": magnetometer_parameters,
    }


def _accelerometer_input(camera, sky, scenario):
    from common import Config
    from experiments import accelerometer_calibration

    return accelerometer_calibration.Input(
        camera=camera,
        sky=sky,
        camera_to_body=Config.FRD_CAMERA_TO_BODY,
        true_parameters=scenario["accelerometer_parameters"],
        locations=scenario["locations"],
        repetitions=_REPETITIONS,
        random_seed=_RANDOM_SEED,
    )


def _frame_store(camera, sky):
    from common import Config
    from experiments.frames import FrameStore

    return FrameStore(_FRAMES_DIRECTORY, camera, Config.FRD_CAMERA_TO_BODY, sky.magnitude_limit)


def _run_experiments(reused_renderer=None) -> dict[str, object]:
    from common import Config, Sky
    from experiments import (
        accelerometer_calibration,
        magnetometer_calibration,
        renderer_tuning,
        static_position,
    )

    scenario = _scenario()
    locations = scenario["locations"]
    sky = Sky(magnitude_limit=7)
    stage_seconds = {}
    clock = time.perf_counter()

    def stage_done(name):
        nonlocal clock
        now = time.perf_counter()
        stage_seconds[name] = now - clock
        clock = now

    if reused_renderer is not None:
        LOGGER.info("Reusing renderer tuning from %s", _OUTPUT_CACHE)
        renderer = reused_renderer
    else:
        LOGGER.info("Starting renderer tuning")
        renderer = renderer_tuning.run(renderer_tuning.Input(
            images=_images(),
            sky=sky,
        ))
    stage_done("renderer_tuning")

    accelerometer_input, magnetometer_input, position_input = _experiment_inputs(renderer.camera, sky, scenario)

    frames = _prepared_frames(renderer.camera, sky, accelerometer_input, magnetometer_input, position_input,
                              stage_done)

    LOGGER.info("Starting accelerometer calibration")
    accelerometer = accelerometer_calibration.run(accelerometer_input, frames)
    stage_done("accelerometer")

    LOGGER.info("Starting magnetometer calibration")
    magnetometer = magnetometer_calibration.run(magnetometer_input, frames)
    stage_done("magnetometer")

    LOGGER.info("Starting static-position estimation")
    position = static_position.run(
        dataclasses.replace(position_input, accelerometer_models=accelerometer.models),
        frames,
    )
    stage_done("static_position")

    return {
        "locations": locations,
        "renderer": renderer,
        "accelerometer": accelerometer,
        "magnetometer": magnetometer,
        "position": position,
        "stage_seconds": stage_seconds,
    }


def _experiment_inputs(camera, sky, scenario):
    from common import Config
    from experiments import magnetometer_calibration, static_position

    magnetometer_input = magnetometer_calibration.Input(
        camera=camera,
        sky=sky,
        camera_to_body=Config.FRD_CAMERA_TO_BODY,
        true_parameters=scenario["magnetometer_parameters"],
        locations=scenario["locations"],
        repetitions=_REPETITIONS,
        random_seed=_RANDOM_SEED,
    )
    position_input = static_position.Input(
        camera=camera,
        sky=sky,
        camera_to_body=Config.FRD_CAMERA_TO_BODY,
        true_accelerometer_parameters=scenario["accelerometer_parameters"],
        accelerometer_models={},  # filled in after the accelerometer runs; plan() does not use it
        locations=scenario["locations"],
        repetitions=_REPETITIONS,
        random_seed=_RANDOM_SEED,
    )
    return _accelerometer_input(camera, sky, scenario), magnetometer_input, position_input


def _prepared_frames(camera, sky, accelerometer_input, magnetometer_input, position_input, stage_done=None):
    """Render and plate-solve (once, cached) every planned frame of all seasons."""
    from experiments import accelerometer_calibration, magnetometer_calibration, static_position

    frames = _frame_store(camera, sky)
    seasonal = _seasonal_locations(accelerometer_input.locations)
    jobs = {}
    for module, experiment_input in ((accelerometer_calibration, accelerometer_input),
                                     (magnetometer_calibration, magnetometer_input),
                                     (static_position, position_input)):
        options = module.navigator_options(experiment_input)
        for name, planned in module.plan(dataclasses.replace(experiment_input, locations=seasonal)).items():
            jobs[name] = (planned, options)
    # Accelerometer runs (1000 frames each, ~165 GB as video) keep only their solutions.
    discard = frozenset(accelerometer_calibration.plan(dataclasses.replace(accelerometer_input, locations=seasonal)))
    LOGGER.info("Rendering and plate-solving planned frames for %d seasons", len(_SEASON_MONTHS))
    frames.prepare(jobs, discard_video=discard)
    if stage_done:
        stage_done("frame_preparation")
    return frames


def _monte_carlo_season(args) -> tuple[int, dict[str, object]]:
    """Worker: one season's `repetitions` draws of the true sensor errors (results only)."""
    from common import Sky
    from experiments import accelerometer_calibration, magnetometer_calibration, static_position
    from experiments.common import seed
    from experiments.monte_carlo import draw_sensor_parameters

    month, repetitions, camera = args
    scenario = _scenario()
    sky = Sky(magnitude_limit=7)
    accelerometer_input, magnetometer_input, position_input = _experiment_inputs(camera, sky, scenario)
    frames = _frame_store(camera, sky)
    for module in (accelerometer_calibration, magnetometer_calibration, static_position):
        logging.getLogger(module.__name__).setLevel(logging.WARNING)  # per-sample progress x N repetitions
    locations = tuple(dataclasses.replace(location, observation_time=location.observation_time.replace(month=month))
                      for location in scenario["locations"])
    draws = [
        draw_sensor_parameters(np.random.default_rng(seed(_RANDOM_SEED, "monte-carlo", month, repetition)),
                               scenario["magnetometer_parameters"].noise_stddev)
        for repetition in range(repetitions)
    ]
    accelerometer_parameters = tuple(accelerometer for accelerometer, _ in draws)
    common = {"locations": locations, "repetitions": repetitions, "keep_traces": False}
    clock = time.perf_counter()
    accelerometer = accelerometer_calibration.run(dataclasses.replace(
        accelerometer_input, true_parameters=accelerometer_parameters, **common), frames)
    LOGGER.info("Monte Carlo month %d: accelerometer done in %.0f s", month, time.perf_counter() - clock)
    magnetometer = magnetometer_calibration.run(dataclasses.replace(
        magnetometer_input, true_parameters=tuple(magnetometer for _, magnetometer in draws), **common), frames)
    LOGGER.info("Monte Carlo month %d: magnetometer done in %.0f s", month, time.perf_counter() - clock)
    position = static_position.run(dataclasses.replace(
        position_input, true_accelerometer_parameters=accelerometer_parameters,
        accelerometer_models=accelerometer.models, **common), frames)
    LOGGER.info("Monte Carlo month %d done in %.0f s", month, time.perf_counter() - clock)
    return month, {"accelerometer": accelerometer, "magnetometer": magnetometer, "position": position}


def _run_monte_carlo(repetitions: int) -> dict[int, dict[str, object]]:
    """R1.09: per season, `repetitions` draws of the true sensor errors on the shared solved frames."""
    from concurrent.futures import ProcessPoolExecutor

    from common import Sky
    from experiments.serialization import load_experiment_outputs

    camera = load_experiment_outputs(_OUTPUT_CACHE)["renderer"].camera  # tuned camera of the last full run
    sky = Sky(magnitude_limit=7)
    _prepared_frames(camera, sky, *_experiment_inputs(camera, sky, _scenario()))
    LOGGER.info("Monte Carlo: %d seasons x %d draws, one process per season", len(_SEASON_MONTHS), repetitions)
    workers = int(os.environ.get("CELESTIAL_NAV_MC_WORKERS", len(_SEASON_MONTHS)))  # 1: seasons in sequence (companion-computer timing)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(_monte_carlo_season, [(month, repetitions, camera) for month in _SEASON_MONTHS]))


def _seasonal_locations(locations):
    """The locations on each season's night: same UTC hour, other months."""
    return tuple(
        dataclasses.replace(location, observation_time=location.observation_time.replace(month=month))
        for month in _SEASON_MONTHS
        for location in locations
    )


def _run_convergence(outputs: dict[str, object]):
    """Separate, on-demand experiment: not part of the article pipeline run."""
    from common import Sky
    from experiments import accelerometer_calibration

    sky = Sky(magnitude_limit=7)
    camera = outputs["renderer"].camera
    accelerometer_input = _accelerometer_input(camera, sky, _scenario())
    frames = _frame_store(camera, sky)
    LOGGER.info("Rendering convergence frames")
    frames.render(accelerometer_calibration.plan_convergence(accelerometer_input))
    LOGGER.info("Starting accelerometer convergence")
    convergence = accelerometer_calibration.run_convergence(accelerometer_input, frames)
    return dataclasses.replace(outputs["accelerometer"], convergence=convergence)


def _write_reports(outputs: dict[str, object]) -> tuple[Path, ...]:
    from experiments.benchmark import report_benchmark
    from experiments.reporting import (
        report_accelerometer_calibration,
        report_magnetometer_calibration,
        report_renderer_tuning,
        report_static_position,
    )

    return (
        *report_renderer_tuning(
            outputs["renderer"],
            _RESULTS_DIRECTORY / "renderer_tuning",
            tuple(("Big Dipper", "Cassiopeia", "Lyra, Hercules, and Draco (partially)")),
            tuple(_MARKED_IMAGES),
        ),
        *report_accelerometer_calibration(
            outputs["accelerometer"],
            _RESULTS_DIRECTORY / "accelerometer_calibration",
            outputs["locations"],
        ),
        *report_magnetometer_calibration(
            outputs["magnetometer"],
            _RESULTS_DIRECTORY / "magnetometer_calibration",
        ),
        *report_static_position(
            outputs["position"],
            _RESULTS_DIRECTORY / "static_position",
        ),
        *report_benchmark(
            outputs,
            _RESULTS_DIRECTORY / "benchmark",
            outputs.get("stage_seconds"),
        ),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="regenerate reports from results/experiment_outputs.pkl",
    )
    parser.add_argument(
        "--reuse-tuning",
        action="store_true",
        help="skip renderer tuning and reuse the tuned camera from results/experiment_outputs.pkl",
    )
    parser.add_argument(
        "--monte-carlo",
        type=int,
        metavar="N",
        help="run the R1.09 Monte Carlo: N random sensor-error draws per season on the cached "
        "solved frames (needs results/experiment_outputs.pkl for the tuned camera)",
    )
    parser.add_argument(
        "--convergence",
        action="store_true",
        help="run only the on-demand accelerometer convergence trace on the "
        "cached pipeline outputs and add it to them",
    )
    arguments = parser.parse_args(argv)

    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(_RESULTS_DIRECTORY / ".matplotlib"),
    )

    from experiments.serialization import (
        load_experiment_outputs,
        save_experiment_outputs,
    )

    if arguments.monte_carlo:
        import pickle
        from experiments.monte_carlo import report_monte_carlo

        seasons = _run_monte_carlo(arguments.monte_carlo)
        _MONTE_CARLO_DIRECTORY.mkdir(parents=True, exist_ok=True)
        with (_MONTE_CARLO_DIRECTORY / "outputs.pkl").open("wb") as file:
            pickle.dump(seasons, file)
        for path in report_monte_carlo(seasons, _MONTE_CARLO_DIRECTORY):
            LOGGER.info("Wrote %s", path)
        return
    if arguments.convergence:
        outputs = load_experiment_outputs(_OUTPUT_CACHE)
        outputs["accelerometer"] = _run_convergence(outputs)
        path = save_experiment_outputs(_OUTPUT_CACHE, outputs)
        LOGGER.info("Saved experiment outputs with convergence to %s", path)
    elif arguments.from_cache:
        LOGGER.info("Loading experiment outputs from %s", _OUTPUT_CACHE)
        outputs = load_experiment_outputs(_OUTPUT_CACHE)
    else:
        reused = load_experiment_outputs(_OUTPUT_CACHE)["renderer"] if arguments.reuse_tuning else None
        outputs = _run_experiments(reused)
        path = save_experiment_outputs(_OUTPUT_CACHE, outputs)
        LOGGER.info("Saved experiment outputs to %s", path)

    for path in _write_reports(outputs):
        LOGGER.info("Wrote %s", path)


if __name__ == "__main__":
    main()
