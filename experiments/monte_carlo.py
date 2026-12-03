"""Monte Carlo statistics (R1.09): seasons x random true sensor errors on shared, pre-solved frames."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from scipy import stats

from imu import AccelerometerParameters, MagnetometerParameters

from .common import assembly_rotation
from .reporting import write_records_csv


__all__ = ["draw_sensor_parameters", "report_monte_carlo", "summarize"]

# Normal draws (sigma = half the limit) clipped to the allowed ranges. Accelerometer:
# misalignment up to 3 deg per axis, scale up to 5 %, bias magnitude up to 0.2 m/s^2,
# noise standard deviation up to 0.1 m/s^2 per axis. Magnetometer: soft-iron matrix
# elements up to 0.1 from identity, hard-iron offset up to 10 uT per axis.
_ACC_ANGLE_SIGMA_DEG, _ACC_ANGLE_LIMIT_DEG = 1.5, 3.0
_ACC_SCALE_SIGMA, _ACC_SCALE_LIMIT = 0.025, 0.05
_ACC_BIAS_SIGMA, _ACC_BIAS_LIMIT = 0.08, 0.2
_ACC_NOISE_SIGMA, _ACC_NOISE_LIMIT = 0.05, 0.1
_MAG_MATRIX_SIGMA, _MAG_MATRIX_LIMIT = 0.05, 0.1
_MAG_OFFSET_SIGMA_UT, _MAG_OFFSET_LIMIT_UT = 5.0, 10.0


def _clipped_normal(rng, sigma, limit, size):
    return np.clip(rng.normal(0.0, sigma, size), -limit, limit)


def draw_sensor_parameters(rng: np.random.Generator, magnetometer_noise):
    """True accelerometer and magnetometer errors of one repetition (magnetometer noise is fixed)."""
    bias = _clipped_normal(rng, _ACC_BIAS_SIGMA, _ACC_BIAS_LIMIT, 3)
    bias *= min(1.0, _ACC_BIAS_LIMIT / max(np.linalg.norm(bias), 1e-12))
    accelerometer = AccelerometerParameters(
        assembly_matrix=assembly_rotation(_clipped_normal(rng, _ACC_ANGLE_SIGMA_DEG, _ACC_ANGLE_LIMIT_DEG, 3)),
        axis_scale=1.0 + _clipped_normal(rng, _ACC_SCALE_SIGMA, _ACC_SCALE_LIMIT, 3),
        bias=bias,
        noise_stddev=np.abs(_clipped_normal(rng, _ACC_NOISE_SIGMA, _ACC_NOISE_LIMIT, 3)),
    )
    magnetometer = MagnetometerParameters(
        transformation_matrix=np.eye(3) + _clipped_normal(rng, _MAG_MATRIX_SIGMA, _MAG_MATRIX_LIMIT, (3, 3)),
        offset=_clipped_normal(rng, _MAG_OFFSET_SIGMA_UT, _MAG_OFFSET_LIMIT_UT, 3),
        noise_stddev=magnetometer_noise,
    )
    return accelerometer, magnetometer


def summarize(values) -> dict:
    """n, mean, std, 95 % t-interval of the mean, median, p95 and max of the finite values."""
    x = np.array([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not x.size:
        return {"n": 0}
    std = float(x.std(ddof=1)) if x.size > 1 else 0.0
    half = float(stats.t.ppf(0.975, x.size - 1) * std / np.sqrt(x.size)) if x.size > 1 else 0.0
    return {"n": int(x.size), "mean": float(x.mean()), "std": std,
            "ci95_low": float(x.mean()) - half, "ci95_high": float(x.mean()) + half,
            "median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def _metric_rows(seasons: Mapping[int, Mapping[str, object]]):
    """(season, location, metric, value) for every repetition."""
    for season, outputs in seasons.items():
        for row in outputs["accelerometer"].results:
            for metric in ("rotation_error_deg", "scale_rmse", "bias_error_mps2", "accepted_observations"):
                yield season, row["location"], f"accelerometer {metric}", row[metric]
            yield season, row["location"], "accelerometer converged", float(row["status"] == "converged")
        for row in outputs["magnetometer"].results:
            for metric in ("heading_error_deg", "vector_error_ut", "rotation_error_deg", "scale_rmse",
                           "bias_error_ut", "accepted_observations"):
                yield season, row["location"], f"magnetometer {row['procedure']} {metric}", row[metric]
        for row in outputs["position"].results:
            for metric in ("four_pose_error_m", "individual_image_mean_error_m", "accepted_images",
                           "rejected_images"):
                yield season, row["location"], f"position {metric}", row[metric]
            yield season, row["location"], "position complete", float(row["status"] == "complete")


def report_monte_carlo(seasons: Mapping[int, Mapping[str, object]], destination: Path) -> tuple[Path, ...]:
    """Raw per-repetition records and summary.csv (per location and season, and pooled)."""
    destination = Path(destination)
    paths = []
    for key in ("accelerometer", "magnetometer", "position"):
        rows = [{"season_month": season, **row} for season, outputs in seasons.items()
                for row in outputs[key].results]
        paths.append(write_records_csv(destination / "raw" / f"{key}_results.csv", rows))
    groups = defaultdict(list)
    for month, location, metric, value in _metric_rows(seasons):
        season = f"{month:02d}"
        for group in ((metric, season, location), (metric, "all", location), (metric, "all", "all")):
            groups[group].append(value)
    summary = [{"metric": metric, "season_month": season, "location": location, **summarize(values)}
               for (metric, season, location), values in groups.items()]
    paths.append(write_records_csv(
        destination / "summary.csv", summary,
        fieldnames=("metric", "season_month", "location", "n", "mean", "std", "ci95_low", "ci95_high",
                    "median", "p95", "max"),
        sort_by=("metric", "season_month", "location"),
    ))
    return tuple(paths)
