"""Pre-rendered simulator frames: lossless 16-bit MKV + per-frame CSV + camera.json.

Experiments first plan the frames they may need (time, location, attitude, noise
seed), the plan is rendered once into ``<directory>/<run>.mkv`` (FFV1, gray16le)
with ``<run>.csv`` beside it, and the experiments then read the frames back
instead of rendering. Rendering depends only on the camera, never on IMU errors,
so the same frames serve every sensor-error Monte Carlo run.
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import json
import logging
import os
import re
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from common import Config, Sky
from sky_render import Camera, ImageFormat, Renderer

from .common import Location, body_from_ned, camera_observer_from_body


__all__ = ["BINNING", "PlannedFrame", "FrameStore", "binned_readout", "frame_images"]


LOGGER = logging.getLogger(__name__)

_CSV_FIELDS = (
    "frame", "location", "latitude_deg", "longitude_deg", "elevation_m",
    "time_utc", "roll_deg", "pitch_deg", "yaw_deg", "noise_seed",
)
_FFMPEG = "ffmpeg"
BINNING = 2  # simulated 2x2 binned readout (IMX477 2028x1520 mode)


def binned_readout(image: Image.Image) -> Image.Image:
    """2x2 mean binning of a 16-bit frame, as the camera's binned readout delivers it."""
    pixels = np.asarray(image)
    height, width = (pixels.shape[0] // BINNING) * BINNING, (pixels.shape[1] // BINNING) * BINNING
    binned = cv2.resize(pixels[:height, :width], (width // BINNING, height // BINNING), interpolation=cv2.INTER_AREA)
    return Image.fromarray(binned)


@dataclass(frozen=True)
class PlannedFrame:
    """One frame an experiment may need; the attitude is body_from_ned(roll, pitch, yaw)."""

    location: Location
    timestamp: dt.datetime
    roll_deg: float
    pitch_deg: float
    yaw_deg: float
    noise_seed: int

    @property
    def attitude(self) -> np.ndarray:
        return body_from_ned(self.roll_deg, self.pitch_deg, self.yaw_deg)

    def row(self, index: int) -> dict[str, str]:
        return {
            "frame": str(index),
            "location": self.location.name,
            "latitude_deg": repr(float(self.location.latitude_deg)),
            "longitude_deg": repr(float(self.location.longitude_deg)),
            "elevation_m": repr(float(self.location.elevation_m)),
            "time_utc": self.timestamp.astimezone(dt.timezone.utc).isoformat(),
            "roll_deg": repr(float(self.roll_deg)),
            "pitch_deg": repr(float(self.pitch_deg)),
            "yaw_deg": repr(float(self.yaw_deg)),
            "noise_seed": str(int(self.noise_seed)),
        }


def _settings(camera: Camera, camera_to_body, magnitude_limit: float) -> dict:
    return {
        "camera": json.loads(json.dumps(dataclasses.asdict(camera), default=lambda v: v.name)),
        "camera_to_body": np.asarray(camera_to_body, dtype=float).tolist(),
        "sky_magnitude_limit": float(magnitude_limit),
        "binning": BINNING,
        "pixel_format": "gray16le",
        "codec": "ffv1",
    }


def _render_run(args) -> str:
    """Worker: render one run into <name>.mkv and <name>.csv (written last)."""
    directory, name, camera, camera_to_body, magnitude_limit, frames = args
    if camera.geometry.image_format is not ImageFormat.MONO16:
        raise ValueError("frame store expects a MONO16 camera")
    renderer = Renderer(Sky(magnitude_limit=magnitude_limit), camera)
    width, height = camera.geometry.width // BINNING, camera.geometry.height // BINNING
    video, table = directory / f"{name}.mkv", directory / f"{name}.csv"
    table.unlink(missing_ok=True)  # a run is complete only once its CSV exists
    encoder = subprocess.Popen(
        [_FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray16le",
         "-s", f"{width}x{height}", "-r", "5", "-i", "-",
         "-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "16", "-slicecrc", "1",
         "-threads", "2", str(video)],
        stdin=subprocess.PIPE,
    )
    try:
        for frame in frames:
            observer = camera_observer_from_body(frame.attitude, camera_to_body, frame.location, frame.timestamp)
            pixels = np.asarray(binned_readout(renderer.render(observer, noise_seed=frame.noise_seed)), dtype="<u2")
            encoder.stdin.write(pixels.tobytes())
    finally:
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {video}")
    with table.open("w", newline="") as file:
        writer = csv.DictWriter(file, _CSV_FIELDS)
        writer.writeheader()
        writer.writerows(frame.row(index) for index, frame in enumerate(frames))
    return name


class FrameStore:
    """A directory of pre-rendered runs sharing one camera.json."""

    def __init__(self, directory: Path, camera: Camera, camera_to_body, magnitude_limit: float):
        self.directory = Path(directory)
        self.camera = camera
        self.camera_to_body = np.asarray(camera_to_body, dtype=float)
        self.magnitude_limit = float(magnitude_limit)
        self._settings = _settings(camera, camera_to_body, magnitude_limit)

    @staticmethod
    def location_run_name(kind: str, location: Location, *parts: object) -> str:
        """Run name for frames that depend on the place and night, never on the repetition."""
        return FrameStore.run_name(kind, location.name, location.observation_time.strftime("%Y%m%d"), *parts)

    @staticmethod
    def run_name(*parts: object) -> str:
        return "_".join(re.sub(r"[^A-Za-z0-9.-]+", "-", str(part)).strip("-") for part in parts)

    def _settings_match(self) -> bool:
        path = self.directory / "camera.json"
        return path.exists() and json.loads(path.read_text()) == self._settings

    def _run_matches(self, name: str, frames: Sequence[PlannedFrame]) -> bool:
        table, video = self.directory / f"{name}.csv", self.directory / f"{name}.mkv"
        if not (table.exists() and video.exists()):
            return False
        with table.open(newline="") as file:
            rows = list(csv.DictReader(file))
        return rows == [frame.row(index) for index, frame in enumerate(frames)]

    def render(self, runs: Mapping[str, Sequence[PlannedFrame]], workers: int | None = None) -> None:
        """Render every planned run that is missing or differs from its plan."""
        self.directory.mkdir(parents=True, exist_ok=True)
        if not self._settings_match():
            for stale in self.directory.glob("*.csv"):
                stale.unlink()  # different camera: every run must be re-rendered
            (self.directory / "camera.json").write_text(json.dumps(self._settings, indent=2))
        todo = [(name, tuple(frames)) for name, frames in runs.items() if not self._run_matches(name, frames)]
        total = sum(len(frames) for _, frames in todo)
        LOGGER.info("Frame store %s: %d runs (%d frames) to render, %d up to date",
                    self.directory, len(todo), total, len(runs) - len(todo))
        if not todo:
            return
        workers = workers or max(1, min(6, (os.cpu_count() or 2) // 2))
        jobs = [(self.directory, name, self.camera, self.camera_to_body, self.magnitude_limit, frames)
                for name, frames in sorted(todo, key=lambda job: -len(job[1]))]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for done, name in enumerate(pool.map(_render_run, jobs), start=1):
                LOGGER.info("Rendered run %s (%d/%d)", name, done, len(jobs))

    def read(self, name: str, frames: Sequence[PlannedFrame]) -> Iterator[Image.Image]:
        """Yield the frames of one run in plan order; stops early without decoding the rest."""
        if not self._settings_match():
            raise ValueError(f"{self.directory}/camera.json does not match this camera; re-render")
        if not self._run_matches(name, frames):
            raise ValueError(f"frames of run {name} do not match the plan; re-render")
        width, height = self.camera.geometry.width // BINNING, self.camera.geometry.height // BINNING
        size = width * height * 2
        decoder = subprocess.Popen(
            [_FFMPEG, "-loglevel", "error", "-i", str(self.directory / f"{name}.mkv"),
             "-f", "rawvideo", "-pix_fmt", "gray16le", "-"],
            stdout=subprocess.PIPE,
        )
        try:
            for _ in frames:
                data = decoder.stdout.read(size)
                if len(data) != size:
                    raise RuntimeError(f"{name}.mkv ended before its CSV")
                yield Image.fromarray(np.frombuffer(data, "<u2").reshape(height, width).copy())
        finally:
            decoder.kill()
            decoder.wait()


def frame_images(store: FrameStore | None, renderer, name: str, frames: Sequence[PlannedFrame], camera_to_body):
    """Images for a planned run: read from the store, or rendered on the fly without one."""
    if store is not None:
        yield from store.read(name, frames)
        return
    for frame in frames:
        observer = camera_observer_from_body(frame.attitude, camera_to_body, frame.location, frame.timestamp)
        image = renderer.render(observer, noise_seed=frame.noise_seed)
        # Test doubles return non-image stand-ins; real renders get the camera readout.
        yield binned_readout(image) if isinstance(image, Image.Image) else image
