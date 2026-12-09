"""Magnetometer calibration experiment from the article."""

from __future__ import annotations

import datetime as dt
import functools
import logging
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from celestial_nav import Navigator
from common import Config, Sky
from imu import (
    EllipsoidCalibration,
    Magnetometer,
    MagnetometerCalibration,
    MagnetometerParameters,
    WMM2025Provider,
    magnetic_heading_deg,
)
from sky_render import Camera, Renderer

from .common import (
    Location,
    angle_difference_deg,
    body_from_ned,
    for_repetition,
    trace_list,
    frame_timing,
    rotation_error_deg,
    seed,
    sensor_parameters,
    validate_simulation_settings,
)
from .frames import FrameStore, PlannedFrame, frame_attitudes


__all__ = ["Input", "Output", "navigator_options", "plan", "run"]



LOGGER = logging.getLogger(__name__)


_HEADING_STEP_DEG = 15.0
_CONSTRAINED_ROLL_DEG = 2.0
_CONSTRAINED_PITCH_DEG = 3.0
_FULL_SWEEPS_DEG = (
    (30.0, 30.0, 1.0),
    (-30.0, 45.0, -1.0),
    (30.0, 60.0, 1.0),
    (-30.0, 75.0, -1.0),
)

_HELD_OUT_ORIENTATIONS = 96
_INDICATOR_LIMIT = 0.03
_OFFSET_INDICATOR_LIMIT = 0.3
_MAXIMUM_CONDITION_NUMBER = 100.0
_CONSECUTIVE_UPDATES = 3
_REFERENCE_SCALE_UT = 50.0
_HANDOFF_PROCEDURE = "Complete pattern"
_PROCEDURES = ((_HANDOFF_PROCEDURE, False), ("One constrained turn", True))
# Classic comparison (R1.03): ellipsoid fit on uniformly spread orientations, aligned by a perfect
# operator who levels the vehicle and points it north, east, south and west.
_ELLIPSOID_PROCEDURE = "Ellipsoid and four headings"
_ALIGNMENT_HEADINGS_DEG = (0.0, 90.0, 180.0, 270.0)
_ELLIPSOID_ORIENTATIONS = 512


@dataclass(frozen=True)
class Input:
    camera: Camera
    sky: Sky
    camera_to_body: np.ndarray
    true_parameters: MagnetometerParameters | tuple[MagnetometerParameters, ...]  # one per repetition
    locations: tuple[Location, ...]
    repetitions: int
    random_seed: int
    keep_traces: bool = True  # per-sample update/observation/timing records


@dataclass(frozen=True)
class Output:
    models: Mapping[tuple[str, int], MagnetometerParameters]
    results: tuple[Mapping[str, object], ...]
    updates: tuple[Mapping[str, object], ...]
    timings: tuple[Mapping[str, object], ...] = ()


def _validate_input(value: Input) -> None:
    if not isinstance(value, Input):
        raise TypeError("input must be a magnetometer calibration Input")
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
    for parameters in sensor_parameters(value.true_parameters, MagnetometerParameters,
                                        value.repetitions, "true_parameters"):
        parameter_values = (
            parameters.transformation_matrix,
            parameters.offset,
            parameters.noise_stddev,
        )
        if not all(np.isfinite(part).all() for part in parameter_values):
            raise ValueError("magnetometer parameters must be finite")


def _orientations(constrained: bool):
    headings = np.arange(0.0, 360.0, _HEADING_STEP_DEG)
    if constrained:
        for yaw in headings:
            yield (
                _CONSTRAINED_ROLL_DEG,
                _CONSTRAINED_PITCH_DEG,
                float(yaw),
            )
        return

    for roll, pitch, direction in _FULL_SWEEPS_DEG:
        sweep = headings if direction > 0 else headings[::-1]
        for yaw in sweep:
            yield roll, pitch, float(yaw)


@functools.lru_cache(maxsize=64)
def _uniform_attitudes_cached(field_key, count):
    return tuple(_uniform_attitudes(np.array(field_key), count))


def _uniform_attitudes(field_ned, count):
    """Attitudes that put the field direction on `count` uniformly spread (Fibonacci) body directions."""
    from scipy.spatial.transform import Rotation

    index = np.arange(count) + 0.5
    z = 1.0 - 2.0 * index / count
    azimuth = np.pi * (1.0 + 5.0 ** 0.5) * index
    directions = np.column_stack([np.sqrt(1 - z * z) * np.cos(azimuth), np.sqrt(1 - z * z) * np.sin(azimuth), z])
    field = np.asarray(field_ned, dtype=float) / np.linalg.norm(field_ned)
    return [Rotation.align_vectors([direction], [field])[0].as_matrix() for direction in directions]


def _rms(values):
    return None if not values else float(np.sqrt(np.mean(np.square(values))))


def _mean(values):
    return None if not values else float(np.mean(values))


def _held_out_heading_sweep():
    """Yield evenly spaced near-level attitudes over one complete turn."""

    headings = np.linspace(
        0.0,
        360.0,
        _HELD_OUT_ORIENTATIONS,
        endpoint=False,
    )
    for yaw in headings:
        yield body_from_ned(
            _CONSTRAINED_ROLL_DEG,
            _CONSTRAINED_PITCH_DEG,
            float(yaw),
        )


def _decompose_rotation_and_scale(
    transformation_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return effective rotation and column scales for an affine matrix.

    The definition matches ``AccelerometerCalibration.get_parameters``:
    column lengths define the three positive scale factors, after which the
    normalized matrix is projected onto the nearest proper rotation matrix.
    This also gives a deterministic effective decomposition when soft-iron or
    cross-axis terms mean that the normalized columns are not exactly
    orthogonal.
    """

    matrix = np.asarray(transformation_matrix, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("transformation_matrix must be a finite 3x3 matrix")

    scale = np.linalg.norm(matrix, axis=0)
    if np.any(scale <= np.finfo(float).eps):
        raise ValueError("transformation_matrix columns must be nonzero")

    normalized = matrix / scale
    left, _, right = np.linalg.svd(normalized)
    correction = np.eye(3)
    correction[2, 2] = np.sign(np.linalg.det(left @ right))
    rotation = left @ correction @ right
    return rotation, scale


def _parameter_errors(
    actual: MagnetometerParameters,
    estimated: MagnetometerParameters,
) -> dict[str, float]:
    """Calculate effective rotation, scale, and affine-bias errors.

    ``bias_error_ut`` compares the directly observable affine offsets
    (``h_m`` in the article's magnetometer model), expressed in microtesla.
    """

    if not isinstance(actual, MagnetometerParameters):
        raise TypeError("actual must be MagnetometerParameters")
    if not isinstance(estimated, MagnetometerParameters):
        raise TypeError("estimated must be MagnetometerParameters")

    actual_rotation, actual_scale = _decompose_rotation_and_scale(
        actual.transformation_matrix
    )
    estimated_rotation, estimated_scale = _decompose_rotation_and_scale(
        estimated.transformation_matrix
    )
    return {
        "rotation_error_deg": rotation_error_deg(
            actual_rotation,
            estimated_rotation,
        ),
        "scale_rmse": float(np.sqrt(np.mean(np.square(
            estimated_scale - actual_scale
        )))),
        "bias_error_ut": float(np.linalg.norm(
            estimated.offset - actual.offset
        )),
    }


def _iron_errors(actual: MagnetometerParameters, matrix, offset) -> dict[str, float]:
    """Errors of T_m (Frobenius norm, RMS and largest element; -) and of h_m (Euclidean norm, uT)."""

    difference = np.asarray(matrix, dtype=float) - actual.transformation_matrix
    return {
        "matrix_error_norm": float(np.linalg.norm(difference)),
        "soft_iron_rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "soft_iron_max_error": float(np.max(np.abs(difference))),
        "hard_iron_error_ut": float(np.linalg.norm(np.asarray(offset, dtype=float) - actual.offset)),
    }


def _raw_parameters(actual: MagnetometerParameters, field_ned, estimate) -> dict:
    """True and estimated T_m, h_m (kept so any metric can be recomputed)."""

    return {
        "true_matrix": actual.transformation_matrix.tolist(),
        "true_offset_ut": actual.offset.tolist(),
        "estimated_matrix": None if estimate is None else estimate.transformation_matrix.tolist(),
        "estimated_offset_ut": None if estimate is None else estimate.offset.tolist(),
        "estimated_noise_ut": None if estimate is None else np.asarray(estimate.noise_stddev).tolist(),
        "field_ned_ut": np.asarray(field_ned, dtype=float).tolist(),
    }


def _run_name(location: Location, procedure: str) -> str:
    return FrameStore.location_run_name("magnetometer", location, procedure)


def _run_seed(input: Input, repetition, location: Location, procedure: str) -> int:
    return seed(input.random_seed, "magnetometer", repetition, location.name,
                location.observation_time.isoformat(), procedure)


def _solve_timeout() -> dict:
    timeout = Config.PLATE_SOLVE_TIMEOUT_MS
    return {} if timeout is None else {"solve_timeout_ms": timeout}


def navigator_options(input: Input) -> dict:
    fov = input.camera.geometry.fov
    return {"fov_range": (max(1, round(fov) - 2), min(179, round(fov) + 2)),
            "distortion": input.camera.geometry.distortion,
            **_solve_timeout()}


def plan(input: Input) -> dict[str, tuple[PlannedFrame, ...]]:
    """Every frame of both maneuvers at every location."""

    exposure_s = input.camera.image_model.exposure_time
    runs = {}
    for location in input.locations:
        for procedure, constrained in _PROCEDURES:
            runs[_run_name(location, procedure)] = tuple(
                PlannedFrame(
                    location,
                    location.observation_time + dt.timedelta(seconds=index * exposure_s),
                    roll,
                    pitch,
                    yaw,
                    seed(input.random_seed, "magnetometer", location.name,
                         location.observation_time.isoformat(), procedure, index, "render"),
                )
                for index, (roll, pitch, yaw) in enumerate(_orientations(constrained))
            )
    return runs


def run(input: Input, frames: FrameStore | None = None) -> Output:
    """Run both maneuvers and return their fitted models and raw records.

    Images come from ``frames`` when given, otherwise they are rendered on the fly.
    """

    _validate_input(input)
    planned = plan(input)
    wmm = WMM2025Provider()
    results = []
    updates = trace_list(input.keep_traces)
    timings = trace_list(input.keep_traces)
    models = {}

    options = navigator_options(input)
    navigator = Navigator(input.sky, **options)
    renderer = Renderer(input.sky, input.camera) if frames is None else None

    for repetition in range(input.repetitions):
        actual = for_repetition(input.true_parameters, repetition)
        for location in input.locations:
            field = wmm.field(
                location.latitude_deg,
                location.longitude_deg,
                location.elevation_m,
                location.observation_time,
            )
            field_ned = field.ned_uT
            fitted = {}

            for procedure, constrained in _PROCEDURES:
                name = _run_name(location, procedure)
                poses = planned[name]
                LOGGER.info(
                    "Magnetometer calibration: %s, repetition %d/%d, %s "
                    "(%d samples)",
                    location.name,
                    repetition + 1,
                    input.repetitions,
                    procedure,
                    len(poses),
                )
                run_seed = _run_seed(input, repetition, location, procedure)
                sensor = Magnetometer(actual, seed=run_seed)
                calibration = MagnetometerCalibration(
                    constrained=constrained,
                    indicator_limit=_INDICATOR_LIMIT,
                    offset_indicator_limit=_OFFSET_INDICATOR_LIMIT,
                    max_condition_number=_MAXIMUM_CONDITION_NUMBER,
                    consecutive_updates=_CONSECUTIVE_UPDATES,
                    reference_scale_ut=_REFERENCE_SCALE_UT,
                )

                accepted_observations = 0
                rejected_observations = 0
                solved = frame_attitudes(frames, renderer, navigator, options, name, poses, input.camera_to_body)
                for index, (frame, (estimated_attitude, timing)) in enumerate(zip(poses, solved)):
                    roll, pitch, yaw = frame.roll_deg, frame.pitch_deg, frame.yaw_deg
                    actual_attitude = frame.attitude
                    reading = sensor.measure(actual_attitude @ field_ned)

                    accepted = estimated_attitude is not None
                    timings.append(frame_timing("magnetometer", name, index, timing, accepted))
                    if accepted:
                        calibration.update(
                            estimated_attitude @ field_ned,
                            reading,
                        )
                        accepted_observations += 1
                    else:
                        rejected_observations += 1

                    condition_number = calibration.condition_number
                    updates.append({
                        "location": location.name,
                        "repetition": repetition,
                        "procedure": procedure,
                        "observation": index,
                        "roll_deg": roll,
                        "pitch_deg": pitch,
                        "yaw_deg": yaw,
                        "accepted": accepted,
                        "initialized": calibration.initialized,
                        "converged": calibration.converged,
                        "condition_number": (
                            condition_number
                            if np.isfinite(condition_number) else None
                        ),
                        "stable_updates": calibration.stable_updates,
                    })
                    completed = index + 1
                    if (
                        completed == 1
                        or completed % 10 == 0
                        or completed == len(poses)
                        or calibration.converged
                    ):
                        LOGGER.info(
                            "Magnetometer calibration %s/%s: %d/%d samples, "
                            "%d accepted, %d rejected",
                            location.name,
                            procedure,
                            completed,
                            len(poses),
                            accepted_observations,
                            rejected_observations,
                        )
                    if calibration.converged:
                        break
                solved.close()

                LOGGER.info(
                    "Magnetometer calibration %s/%s finished: %s, "
                    "%d accepted, %d rejected",
                    location.name,
                    procedure,
                    "converged" if calibration.converged else "maneuver complete",
                    accepted_observations,
                    rejected_observations,
                )

                fitted[procedure] = (
                    calibration,
                    accepted_observations,
                    rejected_observations,
                )
                if (
                    procedure == _HANDOFF_PROCEDURE
                    and calibration.initialized
                ):
                    models[(location.name, repetition)] = (
                        calibration.get_parameters()
                    )

            classic_sensor = Magnetometer(actual, seed=_run_seed(input, repetition, location, _ELLIPSOID_PROCEDURE))
            pattern_readings = [classic_sensor.measure(attitude @ field_ned)
                                for attitude in _uniform_attitudes_cached(tuple(field_ned), _ELLIPSOID_ORIENTATIONS)]
            alignment_references = [body_from_ned(0.0, 0.0, yaw) @ field_ned for yaw in _ALIGNMENT_HEADINGS_DEG]
            try:
                fitted[_ELLIPSOID_PROCEDURE] = (
                    EllipsoidCalibration(pattern_readings, np.linalg.norm(field_ned),
                                         [classic_sensor.measure(reference) for reference in alignment_references],
                                         alignment_references),
                    len(pattern_readings) + len(alignment_references),
                    0,
                )
            except ValueError as error:
                LOGGER.warning("Ellipsoid calibration %s failed: %s", location.name, error)

            evaluations = {
                procedure: ([], []) for procedure in fitted
            }
            uncalibrated_vector_errors = []
            uncalibrated_heading_errors = []
            test_sensor = Magnetometer(
                actual,
                seed=seed(
                    input.random_seed,
                    "magnetometer-test-noise",
                    repetition,
                    location.name,
                    location.observation_time.isoformat(),
                ),
            )

            for attitude in _held_out_heading_sweep():
                reference_body = attitude @ field_ned
                reading = test_sensor.measure(reference_body)

                uncalibrated_vector_errors.append(float(np.linalg.norm(
                    reading - reference_body
                )))
                if not field.in_blackout_zone:
                    raw_ned = attitude.T @ reading
                    try:
                        uncalibrated_heading_errors.append(
                            angle_difference_deg(
                                magnetic_heading_deg(raw_ned),
                                magnetic_heading_deg(field_ned),
                            )
                        )
                    except ValueError:
                        pass

                for procedure, (calibration, _accepted, _rejected) in (
                    fitted.items()
                ):
                    if not calibration.initialized:
                        continue
                    corrected_body = calibration.correct(reading)
                    vector_error = float(np.linalg.norm(
                        corrected_body - reference_body
                    ))
                    evaluations[procedure][0].append(vector_error)

                    if field.in_blackout_zone:
                        continue
                    corrected_ned = attitude.T @ corrected_body
                    try:
                        heading_error = angle_difference_deg(
                            magnetic_heading_deg(corrected_ned),
                            magnetic_heading_deg(field_ned),
                        )
                    except ValueError:
                        continue
                    evaluations[procedure][1].append(heading_error)

            results.append({
                "location": location.name,
                "repetition": repetition,
                "procedure": "Uncalibrated",
                "vector_error_ut": _rms(uncalibrated_vector_errors),
                "heading_error_deg": _mean(uncalibrated_heading_errors),
                "rotation_error_deg": None,
                "scale_rmse": None,
                "bias_error_ut": None,
                # initial errors: the uncalibrated sensor is taken as T_m = I, h_m = 0
                **_iron_errors(actual, np.eye(3), np.zeros(3)),
                **_raw_parameters(actual, field_ned, None),
                "condition_number": None,
                "converged": None,
                "test_orientation_count": len(uncalibrated_vector_errors),
                "accepted_observations": None,
                "rejected_observations": None,
                "wmm_blackout_zone": field.in_blackout_zone,
                "status": (
                    "heading_rejected_wmm_blackout"
                    if field.in_blackout_zone
                    else "baseline"
                ),
            })
            for procedure, (
                calibration,
                accepted_observations,
                rejected_observations,
            ) in fitted.items():
                vector_errors, heading_errors = evaluations[procedure]
                parameter_errors = {
                    "rotation_error_deg": None,
                    "scale_rmse": None,
                    "bias_error_ut": None,
                }
                if (
                    procedure == _HANDOFF_PROCEDURE
                    and calibration.initialized
                ):
                    parameter_errors = _parameter_errors(
                        actual,
                        calibration.get_parameters(),
                    )
                estimate = calibration.get_parameters() if calibration.initialized else None
                # one-turn parameters are a local model (fixed terms absorbed): stored, not compared
                iron_errors = (
                    _iron_errors(actual, estimate.transformation_matrix, estimate.offset)
                    if estimate is not None and not calibration.constrained
                    else {"matrix_error_norm": None, "soft_iron_rmse": None, "soft_iron_max_error": None, "hard_iron_error_ut": None}
                )
                condition_number = calibration.condition_number if estimate is not None else None
                results.append({
                    "location": location.name,
                    "repetition": repetition,
                    "procedure": procedure,
                    "vector_error_ut": _rms(vector_errors),
                    "heading_error_deg": _mean(heading_errors),
                    **parameter_errors,
                    **iron_errors,
                    **_raw_parameters(actual, field_ned, estimate),
                    "condition_number": (
                        condition_number if condition_number is not None and np.isfinite(condition_number) else None
                    ),
                    "converged": calibration.converged,
                    "test_orientation_count": len(vector_errors),
                    "accepted_observations": accepted_observations,
                    "rejected_observations": rejected_observations,
                    "wmm_blackout_zone": field.in_blackout_zone,
                    "status": (
                        "unobservable"
                        if not calibration.initialized
                        else "heading_rejected_wmm_blackout"
                        if field.in_blackout_zone
                        else "converged"
                        if calibration.converged
                        else "maneuver_complete"
                    ),
                })

    return Output(models, tuple(results), tuple(updates), tuple(timings))
