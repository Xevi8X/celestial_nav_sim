"""Accelerometer calibration along a synchronized figure-eight maneuver."""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from celestial_nav import Navigator
from common import Config, Sky
from imu import Accelerometer, AccelerometerCalibration, AccelerometerParameters
from sky_render import Camera, Renderer

from .common import (
    Location,
    for_repetition,
    trace_list,
    frame_timing,
    rotation_error_deg,
    seed,
    sensor_parameters,
    solve_body_attitude,
    validate_simulation_settings,
)
from .frames import FrameStore, PlannedFrame, frame_attitudes, frame_images


__all__ = ["Input", "Output", "navigator_options", "plan", "plan_convergence", "run", "run_convergence"]


LOGGER = logging.getLogger(__name__)


_INITIAL_AZIMUTHS_DEG = (0.0, 90.0, 180.0, 270.0)
_PATTERN_PERIOD_S = 10.0
_AZIMUTH_AMPLITUDE_DEG = 15.0
_ELEVATION_CENTER_DEG = 50.0
_ELEVATION_AMPLITUDE_DEG = 30.0
_ROLL_AMPLITUDE_DEG = 45.0
# Stop when the standard errors sigma*sqrt(P_jj) of the matrix coefficients (~0.23 deg, 0.4 %)
# and of the offset are below target, so noisier sensors collect more samples.
_MATRIX_STANDARD_ERROR_LIMIT = 0.004
_BIAS_STANDARD_ERROR_LIMIT_MPS2 = 0.05
_MAXIMUM_CONDITION_NUMBER = np.inf
_CONSECUTIVE_UPDATES = 3
_MAXIMUM_OBSERVATIONS = 1000
_CONVERGENCE_LOCATION = "Warsaw"
_CONVERGENCE_AZIMUTH_DEG = 0.0
_CONVERGENCE_ACCEPTED_SAMPLES = 500
_CONVERGENCE_MAXIMUM_ATTEMPTS = 1000


@dataclass(frozen=True)
class Input:
    camera: Camera
    sky: Sky
    camera_to_body: np.ndarray
    true_parameters: AccelerometerParameters | tuple[AccelerometerParameters, ...]  # one per repetition
    locations: tuple[Location, ...]
    repetitions: int
    random_seed: int
    keep_traces: bool = True  # per-sample update/observation/timing records


@dataclass(frozen=True)
class Output:
    models: Mapping[tuple[str, int], AccelerometerParameters]
    results: tuple[Mapping[str, object], ...]
    updates: tuple[Mapping[str, object], ...]
    convergence: tuple[Mapping[str, object], ...] = ()
    timings: tuple[Mapping[str, object], ...] = ()


def _validate_input(value: Input) -> None:
    if not isinstance(value, Input):
        raise TypeError("input must be an accelerometer calibration Input")
    validate_simulation_settings(
        value.camera,
        value.locations,
        value.repetitions,
        value.random_seed,
    )
    if not isinstance(value.sky, Sky):
        raise TypeError("sky must be a Sky")
    camera_to_body = np.asarray(value.camera_to_body)
    if camera_to_body.shape != (3, 3) or not np.isfinite(camera_to_body).all():
        raise ValueError("camera_to_body must be a finite 3x3 matrix")
    for parameters in sensor_parameters(value.true_parameters, AccelerometerParameters,
                                        value.repetitions, "true_parameters"):
        parameter_values = (
            parameters.assembly_matrix,
            parameters.axis_scale,
            parameters.bias,
            parameters.noise_stddev,
        )
        if not all(np.isfinite(part).all() for part in parameter_values):
            raise ValueError("accelerometer parameters must be finite")


def _maneuver_pose(
    time_s: float,
    center_azimuth_deg: float,
) -> tuple[float, float, float]:
    """Return roll, camera elevation, and azimuth on the figure eight."""

    phase = 2.0 * np.pi * time_s / _PATTERN_PERIOD_S
    camera_azimuth_deg = (
        center_azimuth_deg
        + _AZIMUTH_AMPLITUDE_DEG * np.cos(phase)
    )
    camera_elevation_deg = (
        _ELEVATION_CENTER_DEG
        + _ELEVATION_AMPLITUDE_DEG * np.sin(2.0 * phase)
    )
    roll_deg = -_ROLL_AMPLITUDE_DEG * np.sin(phase)
    return (
        float(roll_deg),
        float(camera_elevation_deg),
        float(camera_azimuth_deg),
    )


def _parameter_errors(
    actual: AccelerometerParameters,
    estimate: AccelerometerParameters | None,
) -> dict[str, float | None]:
    """Return rotation, scale, and bias errors for one fitted model."""

    if estimate is None:
        return {
            "rotation_error_deg": None,
            "scale_rmse": None,
            "bias_error_mps2": None,
        }
    return {
        "rotation_error_deg": rotation_error_deg(
            actual.assembly_matrix,
            estimate.assembly_matrix,
        ),
        "scale_rmse": float(np.sqrt(np.mean(np.square(
            estimate.axis_scale - actual.axis_scale
        )))),
        "bias_error_mps2": float(np.linalg.norm(
            estimate.bias - actual.bias
        )),
    }


def _maneuver_frames(input: Input, location: Location, label, center_azimuth_deg: float, count: int):
    exposure_s = input.camera.image_model.exposure_time
    frames = []
    for observation in range(count):
        time_s = observation * exposure_s
        roll, elevation, azimuth = _maneuver_pose(time_s, center_azimuth_deg)
        frames.append(PlannedFrame(
            location,
            location.observation_time + dt.timedelta(seconds=time_s),
            roll,
            elevation,
            azimuth,
            seed(input.random_seed, "accelerometer", location.name, location.observation_time.isoformat(),
                 label, observation, "render"),
        ))
    return tuple(frames)


def _run_seed(input: Input, repetition, location: Location, azimuth: float) -> int:
    return seed(input.random_seed, "accelerometer", repetition, location.name,
                location.observation_time.isoformat(), azimuth)


def plan(input: Input) -> dict[str, tuple[PlannedFrame, ...]]:
    """Every frame the calibration runs may use (up to the observation limit)."""

    return {
        _frame_run_name(location, azimuth): _maneuver_frames(input, location, azimuth, azimuth, _MAXIMUM_OBSERVATIONS)
        for location in input.locations
        for azimuth in _INITIAL_AZIMUTHS_DEG
    }


def _frame_run_name(location: Location, azimuth) -> str:
    label = f"{azimuth:g}" if isinstance(azimuth, (int, float)) else str(azimuth)  # or a run label
    return FrameStore.location_run_name("accelerometer", location, label)


def _convergence_location(input: Input) -> Location:
    location = next((loc for loc in input.locations if loc.name == _CONVERGENCE_LOCATION), None)
    if location is None:
        raise ValueError(f"convergence run needs location {_CONVERGENCE_LOCATION}")
    return location


def plan_convergence(input: Input) -> dict[str, tuple[PlannedFrame, ...]]:
    """Frames of the on-demand convergence trace (not part of the main pipeline)."""

    location = _convergence_location(input)
    name = _frame_run_name(location, f"convergence-{_CONVERGENCE_AZIMUTH_DEG:g}")
    return {name: _maneuver_frames(input, location, "convergence", _CONVERGENCE_AZIMUTH_DEG, _CONVERGENCE_MAXIMUM_ATTEMPTS)}


def navigator_options(input: Input) -> dict:
    fov = input.camera.geometry.fov
    return {"fov_range": (max(1, round(fov) - 2), min(179, round(fov) + 2))}


def _navigator(input: Input) -> Navigator:
    return Navigator(input.sky, **navigator_options(input))


def run_convergence(input: Input, frames: FrameStore | None = None) -> tuple[Mapping[str, object], ...]:
    """Run an independent Warsaw/North trace through 500 accepted samples."""

    _validate_input(input)
    location = _convergence_location(input)
    navigator = _navigator(input)
    renderer = Renderer(input.sky, input.camera) if frames is None else None
    actual = for_repetition(input.true_parameters, 0)
    run_seed = _run_seed(input, "convergence", location, _CONVERGENCE_AZIMUTH_DEG)
    [(name, planned)] = plan_convergence(input).items()
    sensor = Accelerometer(actual, seed=run_seed)
    calibration = AccelerometerCalibration(
        matrix_standard_error_limit=_MATRIX_STANDARD_ERROR_LIMIT,
        bias_standard_error_limit=_BIAS_STANDARD_ERROR_LIMIT_MPS2,
        max_condition_number=_MAXIMUM_CONDITION_NUMBER,
        consecutive_updates=_CONSECUTIVE_UPDATES,
    )
    exposure_s = input.camera.image_model.exposure_time
    records = []
    rejected_observations = 0

    LOGGER.info(
        "Accelerometer convergence: %s/North, target %d accepted samples",
        location.name,
        _CONVERGENCE_ACCEPTED_SAMPLES,
    )
    images = frame_images(frames, renderer, name, planned, input.camera_to_body)
    for observation, (frame, image) in enumerate(zip(planned, images)):
        time_s = observation * exposure_s
        roll, elevation, azimuth = frame.roll_deg, frame.pitch_deg, frame.yaw_deg
        reading = sensor.measure(frame.attitude)
        reference_attitude = solve_body_attitude(
            navigator, input.camera_to_body, location, frame.timestamp, image,
        )
        if reference_attitude is None:
            rejected_observations += 1
            continue

        estimate = calibration.update(reference_attitude, reading)
        accepted_observations = calibration.fit.count
        records.append({
            "location": location.name,
            "repetition": 0,
            "azimuth_deg": _CONVERGENCE_AZIMUTH_DEG,
            "observation": observation,
            "elapsed_s": time_s + exposure_s,
            "roll_deg": roll,
            "camera_elevation_deg": elevation,
            "camera_azimuth_deg": azimuth,
            "accepted": True,
            "accepted_observations": accepted_observations,
            "rejected_observations": rejected_observations,
            "initialized": calibration.initialized,
            **_parameter_errors(actual, estimate),
            "converged": calibration.converged,
            "condition_number": (
                calibration.condition_number
                if np.isfinite(calibration.condition_number) else None
            ),
            "stable_updates": calibration.stable_updates,
        })

        if (
            accepted_observations == 1
            or accepted_observations % 50 == 0
        ):
            LOGGER.info(
                "Accelerometer convergence %s/North: %d/%d accepted "
                "samples, %d rejected",
                location.name,
                accepted_observations,
                _CONVERGENCE_ACCEPTED_SAMPLES,
                rejected_observations,
            )
        if accepted_observations == _CONVERGENCE_ACCEPTED_SAMPLES:
            break
    images.close()

    if calibration.fit.count != _CONVERGENCE_ACCEPTED_SAMPLES:
        raise RuntimeError(
            "accelerometer convergence run accepted "
            f"{calibration.fit.count} of {_CONVERGENCE_ACCEPTED_SAMPLES} "
            f"samples after {_CONVERGENCE_MAXIMUM_ATTEMPTS} attempts"
        )
    return tuple(records)


def run(input: Input, frames: FrameStore | None = None) -> Output:
    """Run the maneuver and return its fitted models and raw records.

    Images come from ``frames`` when given, otherwise they are rendered on the fly.
    The convergence trace is a separate experiment: see run_convergence.
    """

    _validate_input(input)
    results = []
    updates = trace_list(input.keep_traces)
    timings = trace_list(input.keep_traces)
    models = {}

    planned = plan(input)
    navigator = _navigator(input)
    renderer = Renderer(input.sky, input.camera) if frames is None else None

    options = navigator_options(input)
    for repetition in range(input.repetitions):
        actual = for_repetition(input.true_parameters, repetition)
        for location in input.locations:
            estimates = []
            for initial_azimuth in _INITIAL_AZIMUTHS_DEG:
                LOGGER.info(
                    "Accelerometer calibration: %s, repetition %d/%d, "
                    "initial azimuth %.0f deg",
                    location.name,
                    repetition + 1,
                    input.repetitions,
                    initial_azimuth,
                )
                run_seed = _run_seed(input, repetition, location, initial_azimuth)
                sensor = Accelerometer(actual, seed=run_seed)
                calibration = AccelerometerCalibration(
                    matrix_standard_error_limit=_MATRIX_STANDARD_ERROR_LIMIT,
                    bias_standard_error_limit=_BIAS_STANDARD_ERROR_LIMIT_MPS2,
                    max_condition_number=_MAXIMUM_CONDITION_NUMBER,
                    consecutive_updates=_CONSECUTIVE_UPDATES,
                )
                elapsed = 0.0
                estimate = None
                exposure_s = input.camera.image_model.exposure_time
                rejected_observations = 0

                name = _frame_run_name(location, initial_azimuth)
                solved = frame_attitudes(frames, renderer, navigator, options, name, planned[name],
                                         input.camera_to_body)
                for observation, (frame, (reference_attitude, timing)) in enumerate(zip(planned[name], solved)):
                    time_s = observation * exposure_s
                    roll, elevation, azimuth = frame.roll_deg, frame.pitch_deg, frame.yaw_deg
                    reading = sensor.measure(frame.attitude)

                    accepted = reference_attitude is not None
                    timings.append(frame_timing("accelerometer", name, observation, timing, accepted))
                    elapsed = time_s + exposure_s

                    if accepted:
                        estimate = calibration.update(reference_attitude, reading)
                        errors = _parameter_errors(actual, estimate)
                    else:
                        rejected_observations += 1
                        errors = _parameter_errors(actual, None)

                    indicators = calibration.indicators
                    condition_number = calibration.condition_number

                    valid_indicators = (
                        indicators is not None
                        and len(indicators) == 4
                        and np.all(np.isfinite(indicators))
                    )
                    if valid_indicators:
                        LOGGER.debug(
                            "Indicators: %s",
                            ", ".join(f"{value:.3f}" for value in indicators),
                        )
                        i = {
                            "i1": float(indicators[0]),
                            "i2": float(indicators[1]),
                            "i3": float(indicators[2]),
                            "i4": float(indicators[3]),
                        }
                    else:
                        i = {
                            "i1": None,
                            "i2": None,
                            "i3": None,
                            "i4": None,
                        }

                    updates.append({
                        "location": location.name,
                        "repetition": repetition,
                        "azimuth_deg": initial_azimuth,
                        "observation": observation,
                        "elapsed_s": elapsed,
                        "roll_deg": roll,
                        "camera_elevation_deg": elevation,
                        "camera_azimuth_deg": azimuth,
                        "accepted": accepted,
                        "accepted_observations": calibration.fit.count,
                        "initialized": calibration.initialized,
                        **errors,
                        **i,
                        "converged": calibration.converged,
                        "condition_number": (
                            condition_number
                            if np.isfinite(condition_number) else None
                        ),
                        "stable_updates": calibration.stable_updates,
                    })

                    completed = observation + 1
                    if (
                        completed == 1
                        or completed % 10 == 0
                        or calibration.converged
                    ):
                        LOGGER.info(
                            "Accelerometer calibration %s/%.0f deg: "
                            "%d/%d samples, %d accepted, %d rejected",
                            location.name,
                            initial_azimuth,
                            completed,
                            _MAXIMUM_OBSERVATIONS,
                            calibration.fit.count,
                            rejected_observations,
                        )
                    if calibration.converged:
                        LOGGER.info(
                            "Accelerometer calibration converged after %d "
                            "accepted samples",
                            calibration.fit.count,
                        )
                        break
                solved.close()

                initialized = calibration.initialized and estimate is not None
                errors = _parameter_errors(
                    actual,
                    estimate if initialized else None,
                )

                if calibration.converged:
                    status = "converged"
                elif initialized:
                    status = "maximum_observations"
                else:
                    status = "unobservable"

                results.append({
                    "location": location.name,
                    "repetition": repetition,
                    "azimuth_deg": initial_azimuth,
                    **errors,
                    "accepted_observations": calibration.fit.count,
                    "rejected_observations": rejected_observations,
                    "status": status,
                    "true_rotation": actual.assembly_matrix.tolist(),
                    "estimated_rotation": (
                        estimate.assembly_matrix.tolist()
                        if initialized else None
                    ),
                    "true_scale": actual.axis_scale.tolist(),
                    "estimated_scale": (
                        estimate.axis_scale.tolist() if initialized else None
                    ),
                    "true_bias_mps2": actual.bias.tolist(),
                    "estimated_bias_mps2": (
                        estimate.bias.tolist() if initialized else None
                    ),
                })

                if initialized and calibration.converged:
                    estimates.append(estimate)

            if estimates:
                models[(location.name, repetition)] = (
                    AccelerometerParameters.average(estimates)
                )

    return Output(models, tuple(results), tuple(updates), timings=tuple(timings))
