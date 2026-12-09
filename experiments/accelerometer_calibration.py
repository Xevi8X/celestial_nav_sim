"""Accelerometer calibration along a synchronized figure-eight maneuver."""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from celestial_nav import Navigator
from common import Config, Sky, gravity_ned
from imu import Accelerometer, AccelerometerCalibration, AccelerometerParameters
from sky_render import Camera, Renderer

from .common import (
    Location,
    assembly_rotation,
    for_repetition,
    trace_list,
    frame_timing,
    rotation_error_deg,
    seed,
    sensor_parameters,
    validate_simulation_settings,
)
from .frames import FrameStore, PlannedFrame, frame_attitudes


__all__ = ["Input", "Output", "navigator_options", "plan", "plan_convergence", "run", "run_convergence"]


LOGGER = logging.getLogger(__name__)


_INITIAL_AZIMUTHS_DEG = (0.0, 90.0, 180.0, 270.0)
_PATTERN_PERIOD_S = 10.0
_AZIMUTH_AMPLITUDE_DEG = 15.0
_ELEVATION_CENTER_DEG = 50.0
_ELEVATION_AMPLITUDE_DEG = 30.0
_ROLL_AMPLITUDE_DEG = 30.0  # operational limit (Section VI); was 45
# Stop when the standard errors sigma*sqrt(P_jj) of the matrix coefficients (~0.23 deg, 0.4 %)
# and of the offset are below target, so noisier sensors collect more samples.
_MATRIX_STANDARD_ERROR_LIMIT = 0.004
_BIAS_STANDARD_ERROR_LIMIT_MPS2 = 0.05
_MAXIMUM_CONDITION_NUMBER = np.inf
_CONSECUTIVE_UPDATES = 3
_MINIMUM_SAMPLES = 30
# A false plate solution (tens of degrees off) is rejected; the simulated sensor errors tilt the
# measured specific force by at most a few degrees.
_MAXIMUM_DIRECTION_ERROR_DEG = 15.0
_PLANNED_OBSERVATIONS = 1000  # rendered frames per run (20 maneuver periods)
# Observation limit: the periodic maneuver is replayed from the rendered frames beyond 1000 (as in Fig. 6).
_MAXIMUM_OBSERVATIONS = 3000
_CONVERGENCE_LOCATION = "Warsaw"
_CONVERGENCE_AZIMUTH_DEG = 0.0
_CONVERGENCE_ACCEPTED_SAMPLES = 20000  # the figure shows the first 200
# Excitation study (Fig. 6): camera elevation from 20 deg up to 50 or 80 deg, for two roll amplitudes that are
# easy to fly (15 and 30 deg). The maneuver is periodic, so one period
# is rendered and solved and then replayed until 20000 samples are accepted.
_CONVERGENCE_ELEVATION_MIN_DEG = 20.0
_CONVERGENCE_ELEVATION_MAX_DEG = (50.0, 80.0)
_CONVERGENCE_ROLL_AMPLITUDES_DEG = (15.0, 30.0)
# Mid-range sensor: half of every Monte Carlo limit (3 deg, 5 %, 0.2 m/s^2, 0.1 m/s^2).
_CONVERGENCE_PARAMETERS = AccelerometerParameters(
    assembly_matrix=assembly_rotation((1.5, -1.5, 1.5)),
    axis_scale=(1.025, 0.975, 1.025),
    bias=0.1 * np.array((1.0, -1.0, 1.0)) / np.sqrt(3.0),
    noise_stddev=(0.02, 0.02, 0.02),  # typical (sigma of the Monte Carlo draw)
)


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
    roll_amplitude_deg: float = _ROLL_AMPLITUDE_DEG,
    elevation_range_deg: tuple[float, float] = (
        _ELEVATION_CENTER_DEG - _ELEVATION_AMPLITUDE_DEG,
        _ELEVATION_CENTER_DEG + _ELEVATION_AMPLITUDE_DEG,
    ),
) -> tuple[float, float, float]:
    """Return roll, camera elevation, and azimuth on the figure eight."""

    phase = 2.0 * np.pi * time_s / _PATTERN_PERIOD_S
    camera_azimuth_deg = (
        center_azimuth_deg
        + _AZIMUTH_AMPLITUDE_DEG * np.cos(phase)
    )
    low, high = elevation_range_deg
    camera_elevation_deg = low + 0.5 * (high - low) * (1.0 + np.sin(2.0 * phase))
    roll_deg = -roll_amplitude_deg * np.sin(phase)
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


def _maneuver_frames(input: Input, location: Location, label, center_azimuth_deg: float, count: int, **shape):
    exposure_s = input.camera.image_model.exposure_time
    frames = []
    for observation in range(count):
        time_s = observation * exposure_s
        roll, elevation, azimuth = _maneuver_pose(time_s, center_azimuth_deg, **shape)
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
        _frame_run_name(location, azimuth): _maneuver_frames(input, location, azimuth, azimuth, _PLANNED_OBSERVATIONS)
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


def _convergence_variants():
    return tuple((roll, (_CONVERGENCE_ELEVATION_MIN_DEG, high))
                 for high in _CONVERGENCE_ELEVATION_MAX_DEG for roll in _CONVERGENCE_ROLL_AMPLITUDES_DEG)


def _convergence_run_name(location: Location, roll: float, elevation_range) -> str:
    return _frame_run_name(location, f"convergence-r{roll:g}-e{elevation_range[0]:g}-{elevation_range[1]:g}")


def _period_frames(input: Input) -> int:
    frames = _PATTERN_PERIOD_S / input.camera.image_model.exposure_time
    if abs(frames - round(frames)) > 1e-9:
        raise ValueError("the maneuver period must be a whole number of exposures")
    return int(round(frames))


def plan_convergence(input: Input) -> dict[str, tuple[PlannedFrame, ...]]:
    """One maneuver period per excitation variant (not part of the main pipeline)."""

    location = _convergence_location(input)
    count = _period_frames(input)
    return {
        _convergence_run_name(location, roll, elevation_range): _maneuver_frames(
            input, location, ("convergence", roll, *elevation_range), _CONVERGENCE_AZIMUTH_DEG, count,
            roll_amplitude_deg=roll, elevation_range_deg=elevation_range)
        for roll, elevation_range in _convergence_variants()
    }


def _solve_timeout() -> dict:
    timeout = Config.PLATE_SOLVE_TIMEOUT_MS
    return {} if timeout is None else {"solve_timeout_ms": timeout}


def navigator_options(input: Input) -> dict:
    fov = input.camera.geometry.fov
    return {"fov_range": (max(1, round(fov) - 2), min(179, round(fov) + 2)),
            "distortion": input.camera.geometry.distortion,
            **_solve_timeout()}


def _navigator(input: Input) -> Navigator:
    return Navigator(input.sky, **navigator_options(input))


def run_convergence(input: Input, frames: FrameStore | None = None) -> tuple[Mapping[str, object], ...]:
    """Error traces up to 20000 accepted samples for each excitation variant (Fig. 6).

    The mid-range sensor is used for every variant. One maneuver period is solved once
    and replayed; every replay gets new accelerometer noise.
    """

    _validate_input(input)
    location = _convergence_location(input)
    navigator = _navigator(input)
    renderer = Renderer(input.sky, input.camera) if frames is None else None
    exposure_s = input.camera.image_model.exposure_time
    plans = plan_convergence(input)
    records = []
    for roll, elevation_range in _convergence_variants():
        name = _convergence_run_name(location, roll, elevation_range)
        planned = plans[name]
        attitudes = [attitude for attitude, _ in frame_attitudes(
            frames, renderer, navigator, navigator_options(input), name, planned, input.camera_to_body)]
        if not any(attitude is not None for attitude in attitudes):
            raise RuntimeError(f"no frame of {name} was solved")
        gravity = gravity_ned(location.latitude_deg, location.longitude_deg)
        sensor = Accelerometer(_CONVERGENCE_PARAMETERS, seed=seed(
            input.random_seed, "accelerometer", "convergence", roll, *elevation_range))
        calibration = AccelerometerCalibration(
            matrix_standard_error_limit=_MATRIX_STANDARD_ERROR_LIMIT,
            bias_standard_error_limit=_BIAS_STANDARD_ERROR_LIMIT_MPS2,
            max_condition_number=_MAXIMUM_CONDITION_NUMBER,
            consecutive_updates=_CONSECUTIVE_UPDATES,
            max_direction_error_deg=_MAXIMUM_DIRECTION_ERROR_DEG,
            min_samples=_MINIMUM_SAMPLES,
        )
        observation = 0
        while calibration.fit.count < _CONVERGENCE_ACCEPTED_SAMPLES:
            frame = planned[observation % len(planned)]
            reference_attitude = attitudes[observation % len(planned)]
            reading = sensor.measure(frame.attitude, gravity_ned=gravity)
            observation += 1
            if reference_attitude is None or not calibration.consistent(reference_attitude, reading,
                                                                        gravity_ned=gravity):
                continue
            estimate = calibration.update(reference_attitude, reading, gravity_ned=gravity)
            records.append({
                "location": location.name,
                "roll_amplitude_deg": roll,
                "elevation_min_deg": elevation_range[0],
                "elevation_max_deg": elevation_range[1],
                "observation": observation - 1,
                "elapsed_s": observation * exposure_s,
                "accepted_observations": calibration.fit.count,
                **_parameter_errors(_CONVERGENCE_PARAMETERS, estimate),
                "converged": calibration.converged,
            })
        stop = next((r["accepted_observations"] for r in records
                     if r["roll_amplitude_deg"] == roll and r["elevation_max_deg"] == elevation_range[1]
                     and r["converged"]), None)
        LOGGER.info("Accelerometer convergence roll %g, elevation %g-%g deg: %d/%d frames solved, stop at %s",
                    roll, *elevation_range, sum(a is not None for a in attitudes), len(attitudes), stop)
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
                gravity = gravity_ned(location.latitude_deg, location.longitude_deg)
                calibration = AccelerometerCalibration(
                    matrix_standard_error_limit=_MATRIX_STANDARD_ERROR_LIMIT,
                    bias_standard_error_limit=_BIAS_STANDARD_ERROR_LIMIT_MPS2,
                    max_condition_number=_MAXIMUM_CONDITION_NUMBER,
                    consecutive_updates=_CONSECUTIVE_UPDATES,
                    max_direction_error_deg=_MAXIMUM_DIRECTION_ERROR_DEG,
                    min_samples=_MINIMUM_SAMPLES,
                )
                elapsed = 0.0
                estimate = None
                exposure_s = input.camera.image_model.exposure_time
                rejected_observations = 0

                name = _frame_run_name(location, initial_azimuth)
                solved = frame_attitudes(frames, renderer, navigator, options, name, planned[name],
                                         input.camera_to_body)
                cycle = []  # (frame, solution) of the rendered period, replayed after the last frame
                for observation in range(_MAXIMUM_OBSERVATIONS):
                    if observation < len(planned[name]):
                        cycle.append((planned[name][observation], next(solved)))
                    frame, (reference_attitude, timing) = cycle[observation % len(cycle)]
                    time_s = observation * exposure_s
                    roll, elevation, azimuth = frame.roll_deg, frame.pitch_deg, frame.yaw_deg
                    reading = sensor.measure(frame.attitude, gravity_ned=gravity)

                    accepted = reference_attitude is not None and calibration.consistent(
                        reference_attitude, reading, gravity_ned=gravity)
                    timings.append(frame_timing("accelerometer", name, observation, timing, accepted))
                    elapsed = time_s + exposure_s

                    if accepted:
                        estimate = calibration.update(reference_attitude, reading, gravity_ned=gravity)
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
