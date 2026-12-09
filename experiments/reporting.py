"""Deterministic reporting helpers for the article validation experiments.

The scientific code deliberately does not depend on this module.  Reporting
functions accept ordinary sequences of mappings, which keeps simulations,
record persistence, and publication formatting separate.
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import io
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox
import matplotlib

# One font size for every text element, so that all figures print with equal text height
# when they are placed in the article at a common scale.
FONT_PT = 9
_CAMERA_FRAME_PERIOD_S = 0.2  # 5 frames per second
matplotlib.rcParams.update({key: FONT_PT for key in (
    "font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize", "ytick.labelsize",
    "legend.fontsize", "legend.title_fontsize", "figure.titlesize", "figure.labelsize")})
from PIL import Image, ImageDraw, ImageFont, ImageOps


if TYPE_CHECKING:
    from .accelerometer_calibration import Output as AccelerometerCalibrationOutput
    from .common import Location
    from .magnetometer_calibration import Output as MagnetometerCalibrationOutput
    from .renderer_tuning import Output as RendererTuningOutput
    from .static_position import Output as StaticPositionOutput


ARTIFACT_FILENAMES = MappingProxyType(
    {
        "simulation_locations": "simulation_locations.csv",
        "renderer_tuning_results": "renderer_tuning_results.csv",
        "accelerometer_results": "accelerometer_results.csv",
        "magnetometer_results": "magnetometer_results.csv",
        "position_results": "position_results.csv",
        "renderer_image_comparison_png": "renderer_image_comparison.png",
        "renderer_image_comparison_eps": "renderer_image_comparison.eps",
        "renderer_histogram_comparison": "renderer_histogram_comparison.eps",
        "accelerometer_figure": "accelerometer_results.eps",
        "accelerometer_convergence_figure": "accelerometer_convergence.eps",
        "magnetometer_figure": "magnetometer_results.eps",
        "magnetometer_parameter_errors_figure": (
            "magnetometer_parameter_errors.eps"
        ),
        "position_figure": "position_results.eps",
    }
)


# Leading columns have a stable, article-oriented order.  Extra columns are
# retained by ``write_artifact_csv`` and appended alphabetically.
CSV_SCHEMAS = MappingProxyType(
    {
        "simulation_locations": (
            "location",
            "latitude_deg",
            "longitude_deg",
        ),
        "renderer_tuning_results": (
            "parameter",
            "image1",
            "image2",
            "image3",
            "average",
            "unit",
        ),
        "accelerometer_results": (
            "location",
            "azimuth_deg",
            "rotation_error_deg",
            "scale_rmse",
            "bias_error_mps2",
            "accepted_observations",
            "status",
        ),
        "magnetometer_results": (
            "location",
            "procedure",
            "vector_error_ut",
            "heading_error_deg",
            "rotation_error_deg",
            "scale_rmse",
            "bias_error_ut",
            "test_orientation_count",
            "status",
        ),
        "position_results": (
            "location",
            "latitude_deg",
            "longitude_deg",
            "individual_image_mean_error_m",
            "four_pose_error_m",
            "accepted_images",
            "rejected_images",
            "status",
        ),
    }
)


def _jsonable(value: Any) -> Any:
    """Return a stable JSON-compatible representation of ``value``."""

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite values cannot be serialized")
        return value
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dt.datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=dt.timezone.utc)
        value = value.astimezone(dt.timezone.utc)
        return value.isoformat().replace("+00:00", "Z")
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (set, frozenset)):
        items = [_jsonable(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_jsonable(item) for item in value]
    raise TypeError(f"unsupported value for serialization: {type(value).__name__}")


def _csv_value(value: Any, float_precision: int) -> str:
    value = _jsonable(value)
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, f".{float_precision}g")
    if isinstance(value, (list, dict)):
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    return str(value)


def _materialize_records(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} is not a mapping")
        row: dict[str, Any] = {}
        for key, value in record.items():
            if not isinstance(key, str):
                raise TypeError(f"record {index} contains a non-string field name")
            row[key] = value
        rows.append(row)
    return rows


def write_records_csv(
    path: str | Path,
    records: Iterable[Mapping[str, Any]],
    *,
    fieldnames: Sequence[str] | None = None,
    sort_by: str | Sequence[str] | None = None,
    float_precision: int = 12,
) -> Path:
    """Write records with canonical newlines, values, and column ordering.

    Input order is retained unless ``sort_by`` is supplied.  When field names
    are omitted, the union of all record fields is sorted alphabetically.
    """

    if float_precision < 1:
        raise ValueError("float_precision must be positive")
    rows = _materialize_records(records)
    if fieldnames is None:
        fields = sorted({key for row in rows for key in row})
        if not fields:
            raise ValueError("fieldnames are required when no records are supplied")
    else:
        fields = list(fieldnames)
        if not fields or len(fields) != len(set(fields)):
            raise ValueError("fieldnames must be non-empty and unique")
        extras = sorted({key for row in rows for key in row}.difference(fields))
        if extras:
            raise ValueError(f"fields absent from fieldnames: {', '.join(extras)}")

    if sort_by is not None:
        sort_fields = [sort_by] if isinstance(sort_by, str) else list(sort_by)
        unknown = set(sort_fields).difference(fields)
        if unknown:
            raise ValueError(f"unknown sort fields: {', '.join(sorted(unknown))}")

        def sort_key(row: Mapping[str, Any]) -> tuple[str, ...]:
            return tuple(_csv_value(row.get(field), float_precision) for field in sort_fields)

        rows.sort(key=sort_key)

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
            extrasaction="raise",
            lineterminator="\n",
        )
        writer.writeheader()
        for row_index, row in enumerate(rows):
            values = {}
            for field in fields:
                try:
                    values[field] = _csv_value(
                        row.get(field),
                        float_precision,
                    )
                except (TypeError, ValueError) as error:
                    raise type(error)(
                        f"record {row_index}, field {field!r}: {error}"
                    ) from error
            writer.writerow(values)
    return destination


def write_artifact_csv(
    output_directory: str | Path,
    artifact: str,
    records: Iterable[Mapping[str, Any]],
    *,
    sort_by: str | Sequence[str] | None = None,
    float_precision: int = 12,
) -> Path:
    """Write one of the named article CSV files using its stable schema."""

    if artifact not in CSV_SCHEMAS:
        raise KeyError(f"unknown CSV artifact: {artifact}")
    rows = _materialize_records(records)
    leading_fields = CSV_SCHEMAS[artifact]
    extras = sorted({key for row in rows for key in row}.difference(leading_fields))
    fields = (*leading_fields, *extras)
    path = Path(output_directory) / ARTIFACT_FILENAMES[artifact]
    return write_records_csv(
        path,
        rows,
        fieldnames=fields,
        sort_by=sort_by,
        float_precision=float_precision,
    )


def _ordered_unique(values: Iterable[Any]) -> list[Any]:
    unique: list[Any] = []
    for value in values:
        if value not in unique:
            unique.append(value)
    return unique


def _require_fields(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    for index, row in enumerate(rows):
        missing = [field for field in fields if field not in row]
        if missing:
            raise ValueError(f"record {index} is missing fields: {', '.join(missing)}")


def _finite_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _mean(rows: Iterable[Mapping[str, Any]], field: str) -> float:
    values = [number for row in rows if (number := _finite_number(row.get(field))) is not None]
    return float(np.mean(values)) if values else math.nan


def _centered_bbox(figure: Figure, pad_in: float = 0.1):
    """Centre the plot area over the figure legend and return a crop symmetric about it.

    The y-axis label shifts the axes right of the legend, which is centred on the figure:
    the layout is narrowed from the right until both centres meet, and the saved image gets
    the matching right padding. Figures without a figure-level legend are cropped tightly.
    """

    if not figure.legends or figure.get_layout_engine() is None:
        return "tight"
    FigureCanvasAgg(figure)
    for _ in range(30):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        boxes = [axis.get_window_extent(renderer) for axis in figure.axes if axis.get_visible()]
        legend = figure.legends[0].get_window_extent(renderer)
        span = max(b.x1 for b in boxes) - min(b.x0 for b in boxes)
        offset = ((min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) - (legend.x0 + legend.x1)) / 2
        if abs(offset) >= 0.5:  # centre the plot over the legend: narrow the layout from the right
            rect = figure.get_layout_engine().get()["rect"]
            figure.get_layout_engine().set(rect=(rect[0], rect[1], rect[2] - 2 * offset / figure.bbox.width, rect[3]))
            continue
        if span >= legend.width:
            break
        if figure.legends[0]._ncols > 1:  # plot at least as wide as the legend: fewer columns first,
            figure.legends[0].set_ncols(figure.legends[0]._ncols - 1)
            continue
        width, height = figure.get_size_inches()  # then a larger figure, same proportions and fonts
        factor = 1 + (legend.width - span) / figure.bbox.width + 0.01
        figure.set_size_inches(width * factor, height * factor)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    tight = figure.get_tightbbox(renderer)
    legend = figure.legends[0].get_window_extent(renderer)
    centre = (legend.x0 + legend.x1) / 2 / figure.dpi
    half = max(centre - tight.x0, tight.x1 - centre) + pad_in
    return Bbox.from_extents(centre - half, tight.y0 - pad_in, centre + half, tight.y1 + pad_in)


def _save_vector_eps(figure: Figure, path: str | Path) -> Path:
    """Save paired EPS/PNG figures and normalize EPS wall-clock metadata."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    png_destination = destination.with_suffix(".png")
    bbox = _centered_bbox(figure)
    figure.savefig(
        png_destination,
        format="png",
        dpi=300,
        bbox_inches=bbox,
        metadata={"Software": "celestial_nav_sim"},
    )
    buffer = io.BytesIO()
    figure.savefig(
        buffer,
        format="eps",
        bbox_inches=bbox,
        metadata={"Creator": "celestial_nav_sim"},
    )
    content = buffer.getvalue().decode("latin-1")
    content = re.sub(
        r"^%%CreationDate:.*$",
        "%%CreationDate: 1970-01-01T00:00:00Z",
        content,
        flags=re.MULTILINE,
    )
    content = re.sub(
        r"^%%Title:.*$",
        f"%%Title: {destination.name}",
        content,
        flags=re.MULTILINE,
    )
    destination.write_bytes(content.encode("latin-1"))
    figure.clear()
    return destination


def _legend_below(figure: Figure, axis: Any, title: str | None = None) -> None:
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        title=title,
        loc="outside lower center",
        ncols=len(labels),
    )


def _add_grid(axis: Any) -> None:
    axis.set_axisbelow(True)
    axis.grid()


_LINE_STYLES = ("-", "--", ":", "-.")
_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
_HATCHES = ("...", "///", "xxx", "+++")


_CARDINAL_DIRECTIONS = MappingProxyType(
    {
        0.0: "North",
        90.0: "East",
        180.0: "South",
        270.0: "West",
    }
)


def _direction_label(azimuth_deg: Any) -> str:
    azimuth = float(azimuth_deg)
    normalized = azimuth % 360.0
    for cardinal_azimuth, label in _CARDINAL_DIRECTIONS.items():
        if math.isclose(normalized, cardinal_azimuth, abs_tol=1e-9):
            return label
    return f"{azimuth:g}°"


def plot_renderer_histograms(
    records: Iterable[Mapping[str, Any]],
    path: str | Path,
    custom_names: tuple[str, ...],
    *,
    image_field: str = "image_id",
    series_field: str = "source",
    intensity_field: str = "intensity",
    value_field: str = "fraction",
) -> Path:
    """Plot real/rendered intensity distributions, one panel per image."""

    rows = _materialize_records(records)
    if not rows:
        raise ValueError("histogram records cannot be empty")
    _require_fields(
        rows,
        (image_field, series_field, intensity_field, value_field),
    )
    image_ids = _ordered_unique(row[image_field] for row in rows)
    series = _ordered_unique(row[series_field] for row in rows)
    # one column, panels stacked vertically (single-column figure)
    figure = Figure(
        figsize=(3.5, 6.2),  # same size as the other single-column figures (equal fonts in print)
        constrained_layout=True,
    )
    axes = np.asarray(
        figure.subplots(
            len(image_ids),
            1,
            squeeze=False,
            sharex=True,
            sharey=True,
        )
    )[:, 0]
    for axis, image_id, custom_name in zip(axes, image_ids, custom_names):
        axis.set_xlim(3000, 5000)
        for series_index, series_name in enumerate(series):
            selected = [
                row
                for row in rows
                if row[image_field] == image_id and row[series_field] == series_name
            ]
            selected.sort(key=lambda row: float(row[intensity_field]))
            x_values = [float(row[intensity_field]) for row in selected]
            y_values = [float(row[value_field]) for row in selected]
            if x_values:
                axis.plot(
                    x_values,
                    y_values,
                    label=str(series_name),
                    linestyle=_LINE_STYLES[
                        series_index % len(_LINE_STYLES)
                    ],
                )
        axis.set_title(str(custom_name))
        _add_grid(axis)
    axes[-1].set_xlabel("Pixel intensity")
    figure.supylabel("Pixel fraction")
    _legend_below(figure, axes[0])
    return _save_vector_eps(figure, path)


_ACCELEROMETER_METRICS = MappingProxyType(
    {
        "rotation_error_deg": "Rotation error (deg)",
        "scale_rmse": "Scale-factor RMSE (-)",
        "bias_error_mps2": "Bias error (m/s²)",
        "accepted_observations": "Samples used",
    }
)


def plot_accelerometer_results(
    records: Iterable[Mapping[str, Any]],
    path: str | Path,
    *,
    error_fields: Mapping[str, str] | None = None,
    location_field: str = "location",
    azimuth_field: str = "azimuth_deg",
) -> Path:
    """Plot calibration errors and sample counts by location and azimuth.

    Repeated records for one location/azimuth pair are represented by their
    arithmetic mean.  Missing or non-finite metric values are omitted.
    """

    rows = _materialize_records(records)
    if not rows:
        raise ValueError("accelerometer records cannot be empty")
    _require_fields(rows, (location_field, azimuth_field))
    if error_fields is None:
        metrics = {
            field: label
            for field, label in _ACCELEROMETER_METRICS.items()
            if any(_finite_number(row.get(field)) is not None for row in rows)
        }
    else:
        metrics = dict(error_fields)
    if not metrics:
        raise ValueError("no finite accelerometer metrics were found")

    locations = _ordered_unique(row[location_field] for row in rows)
    azimuths = sorted(
        _ordered_unique(row[azimuth_field] for row in rows),
        key=float,
    )
    figure = Figure(figsize=(7.2, 5.4), constrained_layout=True)
    axes = figure.subplots(2, 2, squeeze=False).ravel()
    x_values = np.arange(len(locations))
    for axis, (field, label) in zip(axes, metrics.items()):
        for azimuth_index, azimuth in enumerate(azimuths):
            values = []
            for location in locations:
                selected = [
                    row
                    for row in rows
                    if row[location_field] == location
                    and row[azimuth_field] == azimuth
                ]
                values.append(_mean(selected, field))
            axis.scatter(
                x_values,
                values,
                label=_direction_label(azimuth),
                marker=_MARKERS[azimuth_index % len(_MARKERS)],
            )
        axis.set_ylabel(label)
        axis.set_xticks(x_values, [str(location) for location in locations])
        axis.tick_params(axis="x", labelrotation=20)
        _add_grid(axis)
    for axis in axes[len(metrics):]:
        axis.set_visible(False)
    _legend_below(figure, axes[0], title="Initial direction")
    return _save_vector_eps(figure, path)


def plot_accelerometer_convergence(
    records: Iterable[Mapping[str, Any]],
    path: str | Path,
    *,
    sample_field: str = "accepted_observations",
    error_fields: Mapping[str, str] | None = None,
    maximum_samples: float | None = 200,
    limits: Mapping[str, float] | None = None,
) -> Path:
    """Plot parameter-error convergence against accepted samples.

    ``limits`` draws a red line per metric (the stopping-criterion standard-error
    targets); the x axis is cut at ``maximum_samples``.
    """

    rows = _materialize_records(records)
    if not rows:
        raise ValueError("accelerometer convergence records cannot be empty")
    metrics = dict(
        error_fields
        if error_fields is not None
        else {
            field: label
            for field, label in _ACCELEROMETER_METRICS.items()
            if field != "accepted_observations"
        }
    )
    _require_fields(rows, (sample_field, *metrics))
    rows = [
        row
        for row in rows
        if _finite_number(row.get(sample_field)) is not None
        and any(
            _finite_number(row.get(field)) is not None
            for field in metrics
        )
    ]
    if not rows:
        raise ValueError("no finite accelerometer convergence errors were found")
    rows.sort(key=lambda row: float(row[sample_field]))

    figure = Figure(figsize=(3.5, 6.2), constrained_layout=True)
    axes = np.asarray(
        figure.subplots(len(metrics), 1, squeeze=False, sharex=True)
    )[:, 0]
    # Excitation variants (roll amplitude x camera-elevation range), one colour each;
    # each trace ends where the stopping criterion was met,
    # and the legend gives that sample count.
    variants = list(dict.fromkeys(
        (row.get("roll_amplitude_deg"), row.get("elevation_min_deg"), row.get("elevation_max_deg"))
        for row in rows
    ))
    if variants[0][0] is not None:
        variants.sort(key=lambda v: (v[2], v[1], v[0]))  # by pitch range, then roll
    for axis, (field, label) in zip(axes, metrics.items()):
        for variant in variants:
            selected = [
                row
                for row in rows
                if (row.get("roll_amplitude_deg"), row.get("elevation_min_deg"),
                    row.get("elevation_max_deg")) == variant
                and _finite_number(row.get(field)) is not None
            ]
            color = f"C{variants.index(variant)}"  # one distinct colour per variant, solid lines
            stop = next((index for index, row in enumerate(selected) if row.get("converged")), None)
            if stop is not None:
                selected = selected[:stop + 1]
            label_text = None
            if variant[0] is not None:
                last = selected[-1]
                samples = f"{int(last[sample_field])}" if stop is not None else "–"
                # acquisition time of the accepted samples at the camera rate, as quoted in the article
                seconds = f"{int(last[sample_field]) * _CAMERA_FRAME_PERIOD_S:.0f} s" if stop is not None else "–"
                pitch = f"{variant[1]:g}–{variant[2]:g}°"
                label_text = f"{pitch:>7}  {f'±{variant[0]:g}°':>5}  {samples:>7}  {seconds:>6}"
            axis.plot(
                [float(row[sample_field]) for row in selected],
                [float(row[field]) for row in selected],
                color=color, linewidth=1.2, label=label_text,
            )
        if limits and field in limits:
            axis.axhline(limits[field], color="red", linewidth=1.2, zorder=4,
                         label="Stop-criterion limit" if axis is axes[0] else None)
        axis.set_yscale("log")
        axis.set_ylabel(label)
        _add_grid(axis)
    if maximum_samples is not None:
        axes[-1].set_xlim(0, maximum_samples)
    axes[-1].set_xlabel("Accepted samples")
    if variants[0][0] is not None:
        # one column laid out as a table: fixed-width font, header as the title
        header = f"{'Pitch':>7}  {'Roll':>5}  {'Samples':>7}  {'Time':>6}"
        figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=1,
                      prop={"family": "monospace", "size": FONT_PT}, handlelength=2.0, alignment="right",
                      title=header, title_fontproperties={"family": "monospace", "size": FONT_PT})
    return _save_vector_eps(figure, path)


def _magnetometer_procedure_key(procedure: Any) -> tuple[int, str]:
    normalized = str(procedure).strip().casefold()
    if normalized == "uncalibrated":
        return 0, normalized
    if "turn" in normalized or "constrained" in normalized:
        return 1, normalized
    if "pattern" in normalized:
        return 2, normalized
    if "ellipsoid" in normalized:  # classic reference last
        return 3, normalized
    return 4, normalized


def _magnetometer_procedure_label(procedure: Any) -> str:
    order, _ = _magnetometer_procedure_key(procedure)
    if order == 0:
        return "Uncalibrated"
    if order == 1:
        return "One turn"
    if order == 2:
        return "Full pattern"
    if order == 3:
        return "Ellipsoid"
    return str(procedure)


def plot_magnetometer_results(
    records: Iterable[Mapping[str, Any]],
    path: str | Path,
    *,
    location_field: str = "location",
    procedure_field: str = "procedure",
    vector_error_field: str = "vector_error_ut",
    heading_error_field: str = "heading_error_deg",
) -> Path:
    """Plot mean heading errors, capping the displayed range at 0.5 degrees.

    Values above the cap retain their numeric value in an annotation so that
    the uncalibrated result does not obscure the calibrated procedures.
    """

    rows = _materialize_records(records)
    if not rows:
        raise ValueError("magnetometer records cannot be empty")
    _require_fields(
        rows,
        (
            location_field,
            procedure_field,
            heading_error_field,
        ),
    )
    locations = _ordered_unique(row[location_field] for row in rows)
    procedures = sorted(
        _ordered_unique(row[procedure_field] for row in rows),
        key=_magnetometer_procedure_key,
    )
    figure = Figure(figsize=(3.5, 3.2), constrained_layout=True)
    axis = figure.subplots()
    x_values = np.arange(len(locations), dtype=float)
    width = 0.8 / max(1, len(procedures))
    maximum_display_error = 0.5
    for index, procedure in enumerate(procedures):
        values = []
        for location in locations:
            selected = [
                row
                for row in rows
                if row[location_field] == location
                and row[procedure_field] == procedure
            ]
            values.append(_mean(selected, heading_error_field))
        offsets = x_values - 0.4 + width / 2 + index * width
        displayed_values = [
            min(value, maximum_display_error)
            if math.isfinite(value)
            else value
            for value in values
        ]
        axis.bar(
            offsets,
            displayed_values,
            width=width,
            label=_magnetometer_procedure_label(procedure),
            hatch=_HATCHES[index % len(_HATCHES)],
            edgecolor="black",
            linewidth=0.8,
        )
        for offset, value in zip(offsets, values):
            if math.isfinite(value) and value > maximum_display_error:
                axis.annotate(
                    f"↑ {value:.2f}°",
                    xy=(offset, maximum_display_error),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=FONT_PT,
                    annotation_clip=False,
                )
    axis.set_ylabel("Mean heading error (deg)")
    axis.set_ylim(0, maximum_display_error)
    axis.set_xticks(x_values, [str(location) for location in locations])
    axis.tick_params(axis="x", labelrotation=20)
    _add_grid(axis)
    _legend_below(figure, axis)
    return _save_vector_eps(figure, path)


_MAGNETOMETER_PARAMETER_METRICS = MappingProxyType(
    {
        "rotation_error_deg": "Rotation error (deg)",
        "scale_rmse": "Scale-factor RMSE (-)",
        "bias_error_ut": "Bias error (µT)",
    }
)


def plot_magnetometer_parameter_errors(
    records: Iterable[Mapping[str, Any]],
    path: str | Path,
    *,
    location_field: str = "location",
    error_fields: Mapping[str, str] | None = None,
) -> Path:
    """Plot complete-pattern parameter errors at every location."""

    rows = _materialize_records(records)
    if not rows:
        raise ValueError("magnetometer parameter-error records cannot be empty")
    metrics = dict(
        _MAGNETOMETER_PARAMETER_METRICS
        if error_fields is None
        else error_fields
    )
    _require_fields(rows, (location_field, *metrics))
    rows = [
        row
        for row in rows
        if any(
            _finite_number(row.get(field)) is not None
            for field in metrics
        )
    ]
    if not rows:
        raise ValueError("no finite magnetometer parameter errors were found")

    locations = _ordered_unique(row[location_field] for row in rows)
    x_values = np.arange(len(locations), dtype=float)
    figure = Figure(figsize=(3.5, 6.2), constrained_layout=True)
    axes = np.asarray(
        figure.subplots(len(metrics), 1, squeeze=False, sharex=True)
    )[:, 0]
    for axis, (field, label) in zip(axes, metrics.items()):
        values = [
            _mean(
                (row for row in rows if row[location_field] == location),
                field,
            )
            for location in locations
        ]
        axis.bar(
            x_values,
            values,
            width=0.7,
            color="C0",
            hatch="...",
            edgecolor="black",
            linewidth=0.8,
        )
        axis.set_ylabel(label)
        axis.set_ylim(bottom=0)
        _add_grid(axis)
    axes[-1].set_xticks(
        x_values,
        [str(location) for location in locations],
    )
    axes[-1].tick_params(axis="x", labelrotation=20)
    return _save_vector_eps(figure, path)


def plot_position_results(
    records: Iterable[Mapping[str, Any]],
    path: str | Path,
    *,
    location_field: str = "location",
    individual_field: str = "individual_image_mean_error_m",
    sequence_field: str = "four_pose_error_m",
) -> Path:
    """Plot calibrated mean and combined errors on independent scales."""

    rows = _materialize_records(records)
    if not rows:
        raise ValueError("position records cannot be empty")
    _require_fields(rows, (location_field, individual_field, sequence_field))
    locations = _ordered_unique(row[location_field] for row in rows)
    x_values = np.arange(len(locations), dtype=float)
    figure = Figure(figsize=(3.5, 6.2), constrained_layout=True)
    axes = np.asarray(figure.subplots(2, 1, squeeze=False))[:, 0]
    for axis, field, title in (
        (axes[0], individual_field, "Mean individual-image error"),
        (axes[1], sequence_field, "Combined accepted-sample error"),
    ):
        values = [
            _mean(
                (row for row in rows if row[location_field] == location),
                field,
            )
            for location in locations
        ]
        axis.bar(
            x_values,
            values,
            width=0.7,
            color="C0",
            hatch="...",
            edgecolor="black",
            linewidth=0.8,
        )
        axis.set_title(title)
        axis.set_ylabel("Position error (m)")
        axis.set_xticks(x_values, [str(location) for location in locations])
        axis.tick_params(axis="x", labelrotation=20)
        axis.set_ylim(bottom=0)
        _add_grid(axis)
    return _save_vector_eps(figure, path)


def _load_image(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.copy()
    if isinstance(value, np.ndarray):
        return Image.fromarray(value)
    path = Path(value)
    with Image.open(path) as image:
        return image.copy()


def _luminance(image: Image.Image) -> np.ndarray:
    data = np.asarray(image, dtype=np.float64)
    if data.ndim == 3:
        data = np.average(data[..., :3], axis=2, weights=(0.299, 0.587, 0.114))
    return data


def _preview_pair(real, rendered):
    previews = []

    for image in (real, rendered):
        data = _luminance(np.asarray(image)).astype(np.float32)
        lo, hi = np.percentile(data, [0.1, 99.9])

        if hi <= lo:
            hi = lo + 1.0

        normalized = np.clip(
            (data - lo) * 65535.0 / (hi - lo),
            0,
            65535,
        ).astype(np.uint16)

        output = (normalized >> 8).astype(np.uint8)
        previews.append(Image.fromarray(output).convert("RGB"))

    return previews[0], previews[1]


def write_renderer_montage(
    records: Iterable[Mapping[str, Any]],
    png_path: str | Path,
    *,
    eps_path: str | Path | None = None,
    image_field: str = "image_id",
    real_field: str = "real_image",
    rendered_field: str = "rendered_image",
    panel_width: int = 507,
    real_label: str = "Real",
    rendered_label: str = "Rendered",
    marked_label: str = "Threshold and constellations",
    label_font_size: int | None = None,
) -> tuple[Path, Path | None]:
    """Create a raster real/rendered montage and, optionally, an EPS wrapper.

    Images form the columns and the real/rendered sources form the two rows.
    When ``label_font_size`` is omitted, the label size follows ``panel_width``.
    """

    rows = _materialize_records(records)
    if not rows:
        raise ValueError("montage records cannot be empty")
    if panel_width < 32:
        raise ValueError("panel_width must be at least 32 pixels")
    if label_font_size is not None and label_font_size < 1:
        raise ValueError("label_font_size must be positive")
    _require_fields(rows, (image_field, real_field, rendered_field))
    prepared: list[tuple[str, Image.Image, Image.Image, Image.Image]] = []
    max_height = 1
    for row in rows:
        real, rendered = _preview_pair(
            _load_image(row[real_field]),
            _load_image(row[rendered_field]),
        )
        marked = ImageOps.expand(_load_image(row["marked_image"]), border=4, fill="black")

        

        resized = []
        for image in (real, rendered, marked):
            height = max(1, round(image.height * panel_width / image.width))
            resized_image = image.resize(
                (panel_width, height), Image.Resampling.LANCZOS
            )
            resized.append(resized_image)
            max_height = max(max_height, height)
        prepared.append((str(row[image_field]), resized[0], resized[1], resized[2]))

    margin = 12
    font_size = (
        max(10, round(panel_width / 20))
        if label_font_size is None
        else label_font_size
    )
    font = ImageFont.load_default(size=font_size)

    def label_extent(label: str) -> tuple[int, int]:
        left, top, right, bottom = font.getbbox(label)
        return right - left, bottom - top

    image_labels = [image_id for image_id, _, _, _ in prepared]
    source_labels = (real_label, rendered_label, marked_label)
    header_height = max(
        34,
        max(label_extent(label)[1] for label in image_labels) + 2 * margin,
    )
    row_label_width = max(
        100,
        max(label_extent(label)[1] for label in source_labels) + 2 * margin,
    )
    row_height = max_height + margin
    width = (
        row_label_width
        + len(prepared) * panel_width
        + (len(prepared) + 1) * margin
    )
    height = header_height + len(source_labels) * row_height + margin
    montage = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(montage)

    def draw_centered_label(label: str, center_x: int, center_y: int, angle: int = 0) -> None:
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)

        if angle == 0:
            draw.text(
                (
                    round(center_x - (left + right) / 2),
                    round(center_y - (top + bottom) / 2),
                ),
                label,
                fill="black",
                font=font,
            )
            return

        text_width = right - left
        text_height = bottom - top

        text_image = Image.new(
            "RGBA",
            (text_width + 20, text_height + 20),
            (255, 255, 255, 0),
        )

        text_draw = ImageDraw.Draw(text_image)
        text_draw.text(
            (10 - left, 10 - top),
            label,
            fill="black",
            font=font,
        )

        text_image = text_image.rotate(angle, expand=True)

        montage.paste(
            text_image,
            (
                round(center_x - text_image.width / 2),
                round(center_y - text_image.height / 2),
            ),
            text_image,
        )

    for column, image_id in enumerate(image_labels):
        x = row_label_width + margin * (column + 1) + panel_width * column
        draw_centered_label(
            image_id,
            x + panel_width // 2,
            header_height // 2,
        )

    for row_index, source_label in enumerate(source_labels):
        y = header_height + row_index * row_height
        draw_centered_label(
            source_label,
            row_label_width // 2,
            y + max_height // 2,
            angle=90,
        )
        for column, (_, real, rendered, marked) in enumerate(prepared):
            image = (real, rendered, marked)[row_index]
            x = row_label_width + margin * (column + 1) + panel_width * column
            image_y = y + (max_height - image.height) // 2
            montage.paste(image, (x, image_y))

    # for column in range(len(prepared) - 1):
    #     separator_x = (
    #         row_label_width
    #         + (column + 1) * panel_width
    #         + (column + 1) * margin
    #         + margin // 2
    #     )
    #     draw.line(
    #         (separator_x, margin, separator_x, height - margin),
    #         fill=(204, 204, 204),
    #     )

    png_destination = Path(png_path)
    png_destination.parent.mkdir(parents=True, exist_ok=True)
    montage.save(png_destination, format="PNG", compress_level=9, optimize=False)
    eps_destination = None
    if eps_path is not None:
        eps_destination = Path(eps_path)
        eps_destination.parent.mkdir(parents=True, exist_ok=True)
        montage.save(eps_destination, format="EPS")
    return png_destination, eps_destination


def _camera_parameters(camera: Any) -> Mapping[str, float]:
    return {
        "field_of_view_deg": float(camera.geometry.fov),
        "radial_distortion": float(camera.geometry.distortion),
        "black_level_counts": float(camera.image_model.black_level),
        "stellar_flux_counts_per_s": float(camera.image_model.flux),
        "point_spread_fwhm_px": float(camera.image_model.fwhm),
        "background_counts_per_s": float(camera.image_model.sky_background),
        "read_noise_counts": float(camera.image_model.read_noise),
        "impulsive_noise_probability": float(
            camera.image_model.impulsive_noise_probability
        ),
        "impulsive_noise_sigma_counts": float(
            camera.image_model.impulsive_noise_sigma
        ),
    }


def _renderer_parameter_table(
    output: "RendererTuningOutput",
) -> list[dict[str, object]]:
    definitions = (
        ("Field of view", "field_of_view_deg", "deg"),
        ("Radial distortion", "radial_distortion", "-"),
        (
            "Stellar flux",
            "stellar_flux_counts_per_s",
            "counts s^-1 for magnitude 0",
        ),
        ("Point-spread width", "point_spread_fwhm_px", "px FWHM"),
        ("Background", "background_counts_per_s", "counts s^-1"),
        ("Read noise", "read_noise_counts", "counts RMS"),
        (
            "Impulsive-noise probability",
            "impulsive_noise_probability",
            "per pixel",
        ),
        (
            "Impulsive-noise scale",
            "impulsive_noise_sigma_counts",
            "counts RMS",
        ),
    )
    fitted = tuple(_camera_parameters(camera) for camera in output.fitted_cameras)
    average = _camera_parameters(output.camera)
    return [
        {
            "parameter": label,
            **{
                f"image{index}": parameters[field]
                for index, parameters in enumerate(fitted, start=1)
            },
            "average": average[field],
            "unit": unit,
        }
        for label, field, unit in definitions
    ]


def _validate_renderer_output(output: "RendererTuningOutput") -> int:
    counts = {
        len(output.observers),
        len(output.photos),
        len(output.rendered_photos),
    }
    if len(counts) != 1 or 0 in counts or len(output.fitted_cameras) < len(output.photos):
        raise ValueError("renderer output photo counts must match and be nonzero")
    return len(output.fitted_cameras)


def report_renderer_tuning(
    output: "RendererTuningOutput",
    output_directory: str | Path,
    custom_names: tuple[str, ...],
    marked_photos: tuple[Image.Image, ...],
) -> tuple[Path, ...]:
    """Write renderer-tuning tables, comparisons, and histogram artifacts."""

    destination = Path(output_directory)
    photo_count = _validate_renderer_output(output)
    image_fields = tuple(
        f"image{index}"
        for index in range(1, photo_count + 1)
    )
    parameter_csv = write_records_csv(
        destination / ARTIFACT_FILENAMES["renderer_tuning_results"],
        _renderer_parameter_table(output),
        fieldnames=("parameter", *image_fields, "average", "unit"),
    )
    montage_rows = (
        {
            "image_id": name,
            "real_image": real,
            "rendered_image": rendered,
            "marked_image": marked,
        }
        for (name, real, rendered, marked) in zip(
            custom_names, output.photos, output.rendered_photos, marked_photos
        )
    )
    montage_png, montage_eps = write_renderer_montage(
        montage_rows,
        destination / ARTIFACT_FILENAMES["renderer_image_comparison_png"],
        eps_path=(
            destination / ARTIFACT_FILENAMES["renderer_image_comparison_eps"]
        ),
    )
    assert montage_eps is not None
    histogram_eps = plot_renderer_histograms(
        output.histograms,
        destination / ARTIFACT_FILENAMES["renderer_histogram_comparison"],
        custom_names
    )
    histogram_csv = write_records_csv(
        destination / "raw" / "renderer_histograms.csv",
        output.histograms,
    )
    metric_csvs = ()
    blank = lambda row: {key: None if isinstance(value, float) and not np.isfinite(value) else value
                         for key, value in row.items()}  # unsolved frame or unmatched star -> empty cell
    if output.image_metrics:
        metrics = output.image_metrics
        metric_csvs = (
            write_records_csv(destination / "raw" / "renderer_image_metrics.csv", map(blank, metrics)),
            write_records_csv(destination / "renderer_image_metrics.csv", map(blank, (
                {"metric": key, "mean": np.nanmean(values), "std": np.nanstd(values),
                 "min": np.nanmin(values), "max": np.nanmax(values)}
                for key in metrics[0] if key not in ("image", "exposure_ms")
                for values in [np.array([row[key] for row in metrics], dtype=float)]
            )), fieldnames=("metric", "mean", "std", "min", "max")),
        )
    if output.star_offsets:
        offsets = np.array([row["offset_px"] for row in output.star_offsets], dtype=float)
        found = offsets[np.isfinite(offsets)]
        metric_csvs = (
            *metric_csvs,
            write_records_csv(destination / "raw" / "renderer_star_offsets.csv", map(blank, output.star_offsets)),
            write_records_csv(destination / "renderer_star_offsets.csv", ({
                "stars": len(offsets), "found_in_render": len(found),
                "mean_px": float(np.mean(found)), "p95_px": float(np.percentile(found, 95)),
                "max_px": float(np.max(found)),
            },), fieldnames=("stars", "found_in_render", "mean_px", "p95_px", "max_px")),
        )
    return (
        *metric_csvs,
        parameter_csv,
        montage_png,
        montage_eps,
        histogram_eps,
        histogram_eps.with_suffix(".png"),
        histogram_csv,
    )


def report_accelerometer_calibration(
    output: "AccelerometerCalibrationOutput",
    output_directory: str | Path,
    locations: Sequence["Location"],
) -> tuple[Path, ...]:
    """Write accelerometer-calibration tables, plot, and raw updates."""

    destination = Path(output_directory)
    locations_csv = write_artifact_csv(
        destination,
        "simulation_locations",
        (
            {
                "location": location.name,
                "latitude_deg": location.latitude_deg,
                "longitude_deg": location.longitude_deg,
            }
            for location in locations
        ),
    )
    results_csv = write_artifact_csv(
        destination,
        "accelerometer_results",
        output.results,
    )
    figure_eps = plot_accelerometer_results(
        output.results,
        destination / ARTIFACT_FILENAMES["accelerometer_figure"],
    )
    artifacts = [
        locations_csv,
        results_csv,
        figure_eps,
        figure_eps.with_suffix(".png"),
    ]
    convergence = tuple(getattr(output, "convergence", ()))
    if convergence:
        convergence_eps = plot_accelerometer_convergence(
            convergence,
            destination
            / ARTIFACT_FILENAMES["accelerometer_convergence_figure"],
        )
        convergence_csv = write_records_csv(
            destination / "raw" / "accelerometer_convergence.csv",
            convergence,
        )
        artifacts.extend((
            convergence_eps,
            convergence_eps.with_suffix(".png"),
            convergence_csv,
        ))
    updates_csv = write_records_csv(
        destination / "raw" / "accelerometer_updates.csv",
        output.updates,
    )
    artifacts.append(updates_csv)
    return tuple(artifacts)


def report_magnetometer_calibration(
    output: "MagnetometerCalibrationOutput",
    output_directory: str | Path,
) -> tuple[Path, ...]:
    """Write magnetometer-calibration table, plot, and raw updates."""

    destination = Path(output_directory)
    results_csv = write_artifact_csv(
        destination,
        "magnetometer_results",
        output.results,
    )
    figure_eps = plot_magnetometer_results(
        output.results,
        destination / ARTIFACT_FILENAMES["magnetometer_figure"],
    )
    artifacts = [
        results_csv,
        figure_eps,
        figure_eps.with_suffix(".png"),
    ]
    parameter_fields = tuple(_MAGNETOMETER_PARAMETER_METRICS)
    parameter_rows = [
        row
        for row in output.results
        if all(
            _finite_number(row.get(field)) is not None
            for field in parameter_fields
        )
    ]
    if parameter_rows:
        parameter_eps = plot_magnetometer_parameter_errors(
            parameter_rows,
            destination
            / ARTIFACT_FILENAMES["magnetometer_parameter_errors_figure"],
        )
        artifacts.extend((
            parameter_eps,
            parameter_eps.with_suffix(".png"),
        ))
    updates_csv = write_records_csv(
        destination / "raw" / "magnetometer_updates.csv",
        output.updates,
    )
    artifacts.append(updates_csv)
    return tuple(artifacts)


def report_static_position(
    output: "StaticPositionOutput",
    output_directory: str | Path,
) -> tuple[Path, ...]:
    """Write static-position table, plot, and raw observations."""

    destination = Path(output_directory)
    results_csv = write_artifact_csv(
        destination,
        "position_results",
        output.results,
    )
    figure_eps = plot_position_results(
        output.results,
        destination / ARTIFACT_FILENAMES["position_figure"],
    )
    observations_csv = write_records_csv(
        destination / "raw" / "position_observations.csv",
        output.observations,
    )
    return (
        results_csv,
        figure_eps,
        figure_eps.with_suffix(".png"),
        observations_csv,
    )
