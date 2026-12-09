"""Monte Carlo statistics (R1.09): seasons x random true sensor errors on shared, pre-solved frames."""

from __future__ import annotations

import csv
import functools
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy import stats

from imu import AccelerometerParameters, MagnetometerParameters

from .common import assembly_rotation
from .reporting import (
    FONT_PT,
    _HATCHES,
    _add_grid,
    _legend_below,
    _magnetometer_procedure_key,
    _magnetometer_procedure_label,
    _save_vector_eps,
    write_records_csv,
)


__all__ = ["draw_sensor_parameters", "plot_monte_carlo", "report_monte_carlo", "successful", "summarize"]

# A one-turn calibration fails when its plate-solved headings lie within one half of the turn
# (largest gap between them >= this angle): the horizontal offset is then poorly observable.
MAX_ONE_TURN_GAP_DEG = 180.0
FRAMES_DIRECTORY = Path(__file__).resolve().parents[1] / ".frames"


@functools.cache
def one_turn_gap_deg(location: str, month: int) -> float:
    """Largest heading gap between the solved frames of the night's one-turn run (frame store)."""
    pattern = f"magnetometer_{location.replace(' ', '-')}_????{month:02d}??_One-constrained-turn"
    (plan,) = FRAMES_DIRECTORY.glob(pattern + ".csv")
    attitudes = np.load(plan.with_suffix(".solved.npz"), allow_pickle=True)["attitudes"]
    with plan.open() as table:
        yaw = sorted(float(row["yaw_deg"]) % 360 for row, attitude in zip(csv.DictReader(table), attitudes)
                     if np.isfinite(attitude).all())
    return float(np.max(np.diff(yaw + [yaw[0] + 360]))) if yaw else 360.0

# Normal draws (sigma = half the limit) clipped to the allowed ranges. Accelerometer:
# misalignment up to 3 deg per axis, scale up to 5 %, bias magnitude up to 0.2 m/s^2,
# noise standard deviation up to 0.1 m/s^2 per axis. Magnetometer: soft-iron matrix
# elements up to 0.1 from identity, hard-iron offset up to 10 uT per axis.
_ACC_ANGLE_SIGMA_DEG, _ACC_ANGLE_LIMIT_DEG = 1.5, 3.0
_ACC_SCALE_SIGMA, _ACC_SCALE_LIMIT = 0.025, 0.05
_ACC_BIAS_SIGMA, _ACC_BIAS_LIMIT = 0.08, 0.2
_ACC_NOISE_SIGMA, _ACC_NOISE_LIMIT = 0.02, 0.06  # one 800 Hz sample of an ICM-42688 / ADIS16470 class IMU; cap 3 sigma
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
                           "bias_error_ut", "matrix_error_norm", "soft_iron_rmse", "soft_iron_max_error", "hard_iron_error_ut",
                           "accepted_observations"):
                yield season, row["location"], f"magnetometer {row['procedure']} {metric}", row.get(metric)
        for row in outputs["position"].results:
            for metric in ("four_pose_error_m", "individual_image_mean_error_m", "accepted_images",
                           "rejected_images"):
                yield season, row["location"], f"position {metric}", row[metric]
            yield season, row["location"], "position complete", float(row["status"] == "complete")


def _distribution_bars(axis, groups, offsets, width, hatch, color="C0", label=None, top=None):
    """Bar from the 5th to the 95th percentile, black line at the median, marker at the maximum.

    With ``top``, the axis ends there and a maximum above it is an arrow labelled with its value.
    """
    if top is not None:
        axis.set_ylim(0, top)
    for index, (values, offset) in enumerate(zip(groups, offsets)):
        x = np.array([v for v in values if v is not None and np.isfinite(v)], dtype=float)
        if not x.size:
            continue
        p5, median, p95 = np.percentile(x, (5, 50, 95))
        axis.bar(offset, p95 - p5, bottom=p5, width=width, color=color, hatch=hatch, edgecolor="black",
                 linewidth=0.8, label=label if index == 0 else None)
        axis.hlines(median, offset - width / 2, offset + width / 2, color="black", linewidth=1.6, zorder=3)
        if top is not None and x.max() > top:
            axis.annotate(f"{x.max():.0f}" if x.max() >= 100 else f"{x.max():.3g}", xy=(offset, top), xytext=(offset, top * 0.86), ha="center",
                          va="center", fontsize=FONT_PT, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
                          arrowprops={"arrowstyle": "->", "color": "black", "linewidth": 1.0}, zorder=4)
        else:
            axis.scatter([offset], [x.max()], marker="o", s=12, facecolors="none", edgecolors="black",
                         linewidths=0.8, zorder=3)


def _upper_limit(groups, margin=1.4):
    """Axis top that shows every 5th-95th percentile bar with some headroom."""
    return margin * max(np.percentile([v for v in values if v is not None and np.isfinite(v)], 95)
                        for values in groups if any(v is not None for v in values))


def _matrix_error_norm(row):
    """Frobenius norm of the T_m error; older outputs store only the RMS of the 9 elements (norm = 3 x RMS)."""
    if row.get("matrix_error_norm") is not None:
        return row["matrix_error_norm"]
    return None if row.get("soft_iron_rmse") is None else 3.0 * row["soft_iron_rmse"]


def _legend_entries(axis, arrow=False):
    axis.plot([], [], color="black", linewidth=1.6, label="Median")
    if arrow:  # every maximum is off scale: arrow with its value
        axis.plot([], [], color="black", marker=r"$\uparrow$", linestyle="none", label="Maximum (value)")
    else:
        axis.scatter([], [], marker="o", s=12, facecolors="none", edgecolors="black", linewidths=0.8,
                     label="Maximum")


def successful(row, month: int) -> bool:
    """Trial counted in the article statistics: a failed procedure would be repeated in practice."""
    if "four_pose_error_m" in row:  # static position: all four directions reached the target
        return row["status"] == "complete"
    if row.get("procedure") == "One constrained turn":
        return one_turn_gap_deg(row["location"], month) < MAX_ONE_TURN_GAP_DEG
    return True


def _rows(seasons, key):
    return [row for month, outputs in seasons.items() for row in outputs[key].results if successful(row, month)]


def _locations(rows):
    return list(dict.fromkeys(row["location"] for row in rows))


def plot_monte_carlo(seasons: Mapping[int, Mapping[str, object]], destination: Path) -> tuple[Path, ...]:
    """Article figures from all Monte Carlo trials: accelerometer, magnetometer, position."""
    destination = Path(destination)
    paths = []

    rows = _rows(seasons, "accelerometer")
    locations = _locations(rows)
    figure = Figure(figsize=(7.2, 5.4), constrained_layout=True)
    axes = figure.subplots(2, 2).ravel()
    for axis, (field, label) in zip(axes, (("rotation_error_deg", "Rotation error (deg)"),
                                           ("scale_rmse", "Scale-factor RMSE (-)"),
                                           ("bias_error_mps2", "Bias error (m/s²)"),
                                           ("accepted_observations", "Samples used"))):
        groups = [[row[field] for row in rows if row["location"] == location] for location in locations]
        # Samples up to 500 (user request); errors: rare outliers would hide the bars.
        top = 500 if field == "accepted_observations" else _upper_limit(groups)
        _distribution_bars(axis, groups, np.arange(len(locations)), 0.7, "...", top=top)
        axis.set_ylabel(label)
        axis.set_xticks(np.arange(len(locations)), locations)
        axis.tick_params(axis="x", labelrotation=20)
        _add_grid(axis)
    _legend_entries(axes[0], arrow=True)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    paths.append(_save_vector_eps(figure, destination / "accelerometer_monte_carlo.eps"))

    rows = _rows(seasons, "magnetometer")
    locations = _locations(rows)
    procedures = sorted({row["procedure"] for row in rows}, key=_magnetometer_procedure_key)
    figure = Figure(figsize=(3.5, 3.4), constrained_layout=True)
    axis = figure.subplots()
    # Only the calibrated procedures are drawn (~0.1 deg); the uncalibrated mean (~10 deg) is an arrow label.
    uncalibrated = [p for p in procedures if _magnetometer_procedure_key(p)[0] == 0]
    calibrated = [p for p in procedures if p not in uncalibrated]
    width = 0.8 / len(calibrated)
    for index, procedure in enumerate(procedures):
        if procedure in uncalibrated:
            continue
        position = calibrated.index(procedure)
        groups = [[row["heading_error_deg"] for row in rows if row["location"] == location
                   and row["procedure"] == procedure] for location in locations]
        offsets = np.arange(len(locations)) - 0.4 + width / 2 + position * width
        if all(len(group) <= 1 for group in groups):  # single run (no distribution): one marker per location
            points = [(offset, group[0]) for offset, group in zip(offsets, groups) if group and group[0] is not None]
            axis.scatter(*zip(*points), marker="D", s=22, color=f"C{position}", edgecolors="black", linewidths=0.8,
                         zorder=4, label=f"{_magnetometer_procedure_label(procedure)} (single run)")
            continue
        # style by position, as in the other plots: first bar blue dots, then orange, then green
        _distribution_bars(axis, groups, offsets, width, _HATCHES[position % len(_HATCHES)], f"C{position}",
                           _magnetometer_procedure_label(procedure))
    top = axis.get_ylim()[1] * 1.25
    axis.set_ylim(0, top)
    for position, location in enumerate(locations):
        values = [row["heading_error_deg"] for row in rows if row["location"] == location
                  and row["procedure"] in uncalibrated and row["heading_error_deg"] is not None]
        if values:
            axis.annotate(f"{np.mean(values):.1f}°", xy=(position, top), xytext=(position, top * 0.86),
                          ha="center", va="center", fontsize=FONT_PT, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
                          arrowprops={"arrowstyle": "->", "color": "C0", "linewidth": 1.0})
    if uncalibrated:
        axis.plot([], [], color="C0", marker=r"$\uparrow$", linestyle="none", label="Uncalibrated mean")
    axis.set_ylabel("Mean heading error (deg)")
    axis.set_xticks(np.arange(len(locations)), locations)
    axis.tick_params(axis="x", labelrotation=20)
    _add_grid(axis)
    _legend_entries(axis)
    handles, labels = axis.get_legend_handles_labels()
    wanted = [_magnetometer_procedure_label(p) for p in calibrated] + ["Uncalibrated mean", "Median", "Maximum"]
    rank = {label: index for index, label in enumerate(wanted)}
    pairs = sorted(zip(handles, labels), key=lambda pair: rank.get(pair[1].replace(" (single run)", ""), len(rank)))
    handles, labels = [h for h, _ in pairs], [l for _, l in pairs]
    columns = 2  # narrow enough for the legend to fit under the single-column plot
    # Legend fills column by column: reorder so that it reads row by row in the ranked order.
    legend_rows = -(-len(handles) // columns)
    order = [row * columns + column for column in range(columns) for row in range(legend_rows)
             if row * columns + column < len(handles)]
    figure.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside lower center",
                  ncols=columns, fontsize=FONT_PT)
    paths.append(_save_vector_eps(figure, destination / "magnetometer_heading_monte_carlo.eps"))

    # Complete pattern only: one-turn parameters are a local model and are not compared with the truth.
    complete = [row for row in rows if row["rotation_error_deg"] is not None]
    figure = Figure(figsize=(3.5, 4.4), constrained_layout=True)
    axes = figure.subplots(2, 1, sharex=True)
    for axis, (field, label) in zip(axes, (("matrix_error_norm", "$T_m$ error norm (-)"),
                                           ("hard_iron_error_ut", "$\\mathbf{h}_m$ error norm (µT)"))):
        groups = [[_matrix_error_norm(row) if field == "matrix_error_norm" else row.get(field)
                   for row in complete if row["location"] == location] for location in locations]
        _distribution_bars(axis, groups, np.arange(len(locations)), 0.7, "...")
        axis.set_ylabel(label)
        axis.set_ylim(bottom=0)
        _add_grid(axis)
    _legend_entries(axes[0])
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, fontsize=FONT_PT)
    axes[-1].set_xticks(np.arange(len(locations)), locations)
    axes[-1].tick_params(axis="x", labelrotation=20)
    paths.append(_save_vector_eps(figure, destination / "magnetometer_parameters_monte_carlo.eps"))

    rows = _rows(seasons, "position")
    locations = _locations(rows)
    figure = Figure(figsize=(3.5, 6.2), constrained_layout=True)
    axes = figure.subplots(2, 1)
    for axis, field, title in ((axes[0], "individual_image_mean_error_m", "Mean individual-image error"),
                               (axes[1], "four_pose_error_m", "Combined accepted-sample error")):
        groups = [[None if row[field] is None else row[field] / 1e3 for row in rows if row["location"] == location]
                  for location in locations]
        _distribution_bars(axis, groups, np.arange(len(locations)), 0.7, "...", top=_upper_limit(groups))
        axis.set_title(title)
        axis.set_ylabel("Position error (km)")
        axis.set_xticks(np.arange(len(locations)), locations)
        axis.tick_params(axis="x", labelrotation=20)
        _add_grid(axis)
    _legend_entries(axes[1], arrow=True)
    _legend_below(figure, axes[1])
    paths.append(_save_vector_eps(figure, destination / "position_monte_carlo.eps"))
    return tuple(paths)


def _blank(value):
    """Non-finite numbers (e.g. the noise of a turn with too few samples) as empty CSV cells."""
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [_blank(item) for item in value]
    return value


def report_monte_carlo(seasons: Mapping[int, Mapping[str, object]], destination: Path) -> tuple[Path, ...]:
    """Raw per-repetition records and summary.csv (per location and season, and pooled)."""
    destination = Path(destination)
    paths = []
    for key in ("accelerometer", "magnetometer", "position"):
        rows = [{"season_month": season, **{name: _blank(value) for name, value in row.items()}}
                for season, outputs in seasons.items() for row in outputs[key].results]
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
    paths.extend(plot_monte_carlo(seasons, destination))
    return tuple(paths)
