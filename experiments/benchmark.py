"""Performance report: per-frame solve-step timings, stage wall times and the machine."""

from __future__ import annotations

import json
import os
import platform
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path

import numpy as np

from .reporting import write_records_csv


__all__ = ["machine_info", "report_benchmark"]

_STEPS = ("read_ms", "pixels_ms", "detect_ms", "match_ms", "attitude_ms")


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith(("model name", "Model")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _memory_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024 ** 2, 1)
    except OSError:
        pass
    return None


def machine_info() -> dict:
    """What the timings were measured on (needed to compare PC and Raspberry Pi runs)."""
    versions = {}
    for package in ("numpy", "scipy", "opencv-python", "opencv-python-headless", "Pillow", "tetra3", "skyfield"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return {
        "cpu": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "memory_gb": _memory_gb(),
        "machine": platform.machine(),
        "system": platform.platform(),
        "python": platform.python_version(),
        "packages": versions,
    }


def _summary(rows: list[Mapping], experiment: str) -> list[dict]:
    out = []
    for step in (*_STEPS, "total_ms"):
        values = np.array([row[step] for row in rows if row.get(step) is not None], dtype=float)
        if values.size:
            out.append({
                "experiment": experiment, "step": step, "frames": int(values.size),
                "median_ms": float(np.median(values)), "mean_ms": float(values.mean()),
                "p95_ms": float(np.percentile(values, 95)), "max_ms": float(values.max()),
            })
    return out


def report_benchmark(outputs: Mapping[str, object], destination: Path,
                     stage_seconds: Mapping[str, float] | None = None) -> tuple[Path, ...]:
    """Write raw per-frame timings, a per-step summary, stage wall times and machine.json."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in ("accelerometer", "magnetometer", "position"):
        for record in getattr(outputs.get(key), "timings", ()):
            row = dict(record)
            row["total_ms"] = sum(row.get(step) or 0.0 for step in _STEPS)
            rows.append(row)
    paths = [destination / "machine.json"]
    paths[0].write_text(json.dumps(machine_info(), indent=2))
    if rows:
        paths.append(write_records_csv(destination / "raw" / "frame_timings.csv", rows))
        summary = _summary(rows, "all")
        for experiment in sorted({row["experiment"] for row in rows}):
            summary += _summary([row for row in rows if row["experiment"] == experiment], experiment)
        paths.append(write_records_csv(destination / "timing_summary.csv", summary,
                                       fieldnames=("experiment", "step", "frames", "median_ms", "mean_ms",
                                                   "p95_ms", "max_ms")))
    if stage_seconds:
        paths.append(write_records_csv(destination / "stage_seconds.csv",
                                       [{"stage": k, "seconds": v} for k, v in stage_seconds.items()],
                                       fieldnames=("stage", "seconds")))
    return tuple(paths)
