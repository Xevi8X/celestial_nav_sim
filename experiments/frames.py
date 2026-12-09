"""Pre-rendered simulator frames: lossless 16-bit MKV + per-frame CSV + camera.json.

Experiments first plan the frames they may need (time, location, attitude, noise
seed), the plan is rendered once into ``<directory>/<run>.mkv`` (FFV1, gray16le)
with ``<run>.csv`` beside it, and the experiments then read the frames back
instead of rendering. Rendering depends only on the camera, never on IMU errors,
so the same frames serve every sensor-error Monte Carlo run. Plate solving does not
depend on the IMU either: ``solve`` caches each run's solved body attitudes in
``<run>.solved.npz``, so Monte Carlo repetitions only simulate the sensors.
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import hashlib
import json
import logging
import os
import re
import subprocess
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from celestial_nav import Navigator
from common import Config, Sky
from sky_render import Camera, ImageFormat, Renderer

from .common import Location, body_from_ned, camera_observer_from_body, solve_body_attitude, timed


__all__ = ["BINNING", "PlannedFrame", "FrameStore", "binned_readout", "frame_attitudes", "frame_images"]


LOGGER = logging.getLogger(__name__)

_CSV_FIELDS = (
    "frame", "location", "latitude_deg", "longitude_deg", "elevation_m",
    "time_utc", "roll_deg", "pitch_deg", "yaw_deg", "noise_seed",
)
_FFMPEG = "ffmpeg"
_FRAME_PERIOD_S = 0.2  # videos are written at 5 frames/s ("-r 5")
BINNING = 1  # frames are rendered at the 2028x1520 superpixel size already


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
    settings = json.loads(json.dumps(dataclasses.asdict(camera), default=lambda v: v.name))
    if settings["geometry"].get("distortion") == 0.0:
        del settings["geometry"]["distortion"]  # zero distortion renders as before: keep existing frame stores valid
    return {
        "camera": settings,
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


def _solver_fingerprint() -> str:
    """Hash of the solver code: cached solutions are stale once it changes."""
    digest = hashlib.sha256()
    for path in sorted((Path(__file__).resolve().parents[1] / "celestial_nav").glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _solution_key(options: Mapping) -> str:
    return json.dumps({"navigator": options, "solver": _solver_fingerprint()}, sort_keys=True)


_THERMAL = Path("/sys/class/thermal/thermal_zone0/temp")
cooled_s = 0.0  # total cool-down wait, excluded from benchmark times


def _cool_down() -> None:
    """Between timed frames, wait while the CPU is above CELESTIAL_NAV_COOL_C (unset: never).

    shortcut: passive-cooled test unit only, drop once the companion computer has a fan.
    """
    limit = os.environ.get("CELESTIAL_NAV_COOL_C")
    if limit is None or not _THERMAL.exists():
        return
    global cooled_s
    if int(_THERMAL.read_text()) / 1000 > float(limit):
        start = time.perf_counter()
        while int(_THERMAL.read_text()) / 1000 > float(limit) - 5:
            time.sleep(1)
        cooled_s += time.perf_counter() - start


def _solve_run(args) -> str:
    """Worker: plate-solve every frame of one run into <name>.solved.npz."""
    directory, camera, camera_to_body, magnitude_limit, name, frames, options = args
    store = FrameStore(directory, camera, camera_to_body, magnitude_limit)
    navigator = Navigator(Sky(magnitude_limit=magnitude_limit), **options)
    attitudes = np.full((len(frames), 3, 3), np.nan)
    timings = []
    for index, (frame, (image, read_ms)) in enumerate(zip(frames, timed(store.read(name, frames)))):
        _cool_down()
        attitude = solve_body_attitude(navigator, store.camera_to_body, frame.location, frame.timestamp, image)
        if attitude is not None:
            attitudes[index] = attitude
        timings.append({"read_ms": read_ms, **navigator.last_timings})
    path = store._solutions_path(name)
    with open(path.with_suffix(".tmp"), "wb") as file:  # np.savez appends .npz to bare names
        np.savez(file, attitudes=attitudes, timings=json.dumps(timings), key=_solution_key(options))
    path.with_suffix(".tmp").replace(path)
    return name


def _render_solve_discard(args) -> str:
    """Worker: render one run, plate-solve it, keep the CSV and solutions, delete the video."""
    directory, camera, camera_to_body, magnitude_limit, name, frames, _options = args
    _render_run((directory, name, camera, camera_to_body, magnitude_limit, frames))
    _solve_run(args)
    (directory / f"{name}.mkv").unlink()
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

    def _plan_matches(self, name: str, frames: Sequence[PlannedFrame]) -> bool:
        table = self.directory / f"{name}.csv"
        if not table.exists():
            return False
        with table.open(newline="") as file:
            rows = list(csv.DictReader(file))
        return rows == [frame.row(index) for index, frame in enumerate(frames)]

    def _run_matches(self, name: str, frames: Sequence[PlannedFrame]) -> bool:
        return (self.directory / f"{name}.mkv").exists() and self._plan_matches(name, frames)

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

    def _solutions_path(self, name: str) -> Path:
        return self.directory / f"{name}.solved.npz"

    def _solutions_match(self, name: str, frames: Sequence[PlannedFrame], options: Mapping) -> bool:
        path = self._solutions_path(name)
        if not (path.exists() and self._settings_match() and self._plan_matches(name, frames)):
            return False  # the video itself may have been discarded after solving
        if path.stat().st_mtime < (self.directory / f"{name}.csv").stat().st_mtime:
            return False  # frames re-rendered after solving
        with np.load(path) as data:
            return str(data["key"]) == _solution_key(options)

    def solve(self, jobs: Mapping[str, tuple[Sequence[PlannedFrame], Mapping]], workers: int | None = None) -> None:
        """Plate-solve every frame of each run (``name -> (frames, Navigator options)``) not yet cached."""
        todo = [(name, tuple(frames), dict(options)) for name, (frames, options) in jobs.items()
                if not self._solutions_match(name, frames, options)]
        LOGGER.info("Frame store %s: %d runs (%d frames) to solve, %d cached", self.directory, len(todo),
                    sum(len(frames) for _, frames, _ in todo), len(jobs) - len(todo))
        if not todo:
            return
        # Each worker holds a Sky and a tetra3 database: fewer workers than rendering.
        workers = workers or max(1, min(4, (os.cpu_count() or 2) // 3))
        args = [(self.directory, self.camera, self.camera_to_body, self.magnitude_limit, name, frames, options)
                for name, frames, options in sorted(todo, key=lambda job: -len(job[1]))]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for done, name in enumerate(pool.map(_solve_run, args), start=1):
                LOGGER.info("Solved run %s (%d/%d)", name, done, len(args))

    def prepare(self, jobs: Mapping[str, tuple[Sequence[PlannedFrame], Mapping]],
                discard_video: frozenset[str] = frozenset(), workers: int | None = None) -> None:
        """Render and plate-solve every run (``name -> (frames, Navigator options)``).

        Runs named in ``discard_video`` keep only their CSV and solutions: they are too large
        to store, and need re-rendering only when the solver or the plan changes.
        """
        discard = {name: job for name, job in jobs.items()
                   if name in discard_video and not self._solutions_match(name, *job)}
        self.render({name: frames for name, (frames, _) in jobs.items() if name not in discard_video})
        if discard:
            LOGGER.info("Frame store %s: %d runs (%d frames) to render, solve and discard", self.directory,
                        len(discard), sum(len(frames) for frames, _ in discard.values()))
            workers = workers or max(1, min(5, (os.cpu_count() or 2) // 2))
            args = [(self.directory, self.camera, self.camera_to_body, self.magnitude_limit, name, tuple(frames),
                     dict(options)) for name, (frames, options) in sorted(discard.items(), key=lambda j: -len(j[1][0]))]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for done, name in enumerate(pool.map(_render_solve_discard, args), start=1):
                    LOGGER.info("Rendered, solved and discarded run %s (%d/%d)", name, done, len(args))
        self.solve({name: job for name, job in jobs.items() if name not in discard_video})

    def solutions(self, name: str, frames: Sequence[PlannedFrame], options: Mapping):
        """Cached (body attitude or None, timing record) per frame, or None when not cached."""
        if not self._solutions_match(name, frames, options):
            return None
        with np.load(self._solutions_path(name)) as data:
            attitudes, timings = data["attitudes"], json.loads(str(data["timings"]))
        return [(None if np.isnan(attitude).any() else attitude, timing)
                for attitude, timing in zip(attitudes, timings)]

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


    def read_selected(self, name: str, frames: Sequence[PlannedFrame], indices) -> Iterator[tuple[int, Image.Image]]:
        """(index, image) for the given frame indices only, in increasing order.

        A stream copy drops the other packets before anything is decoded (every frame is a keyframe),
        so only the selected frames cost decoding time.
        """
        if not self._run_matches(name, frames):
            raise ValueError(f"frames of run {name} do not match the plan; re-render")
        indices = sorted(set(int(index) for index in indices))
        if not indices:
            return
        width, height = self.camera.geometry.width // BINNING, self.camera.geometry.height // BINNING
        size = width * height * 2
        keep = "+".join(f"eq(n\\,{index})" for index in indices)
        selector = subprocess.Popen(
            [_FFMPEG, "-loglevel", "error", "-i", str(self.directory / f"{name}.mkv"), "-c", "copy",
             "-bsf:v", f"noise=drop=not({keep})", "-f", "matroska", "-"], stdout=subprocess.PIPE)
        decoder = subprocess.Popen(
            [_FFMPEG, "-loglevel", "error", "-i", "-", "-fps_mode", "passthrough",
             "-f", "rawvideo", "-pix_fmt", "gray16le", "-"], stdin=selector.stdout, stdout=subprocess.PIPE)
        selector.stdout.close()
        try:
            for index in indices:
                data = decoder.stdout.read(size)
                if len(data) != size:
                    raise RuntimeError(f"{name}.mkv: frame {index} missing")
                yield index, Image.fromarray(np.frombuffer(data, "<u2").reshape(height, width).copy())
        finally:
            for process in (decoder, selector):
                process.kill()
                process.wait()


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


def frame_attitudes(store: FrameStore | None, renderer, navigator, options: Mapping, name: str,
                    frames: Sequence[PlannedFrame], camera_to_body):
    """(solved body attitude or None, timing record) per planned frame.

    Cached solutions are used when the store has them; otherwise each frame is read
    (or rendered) and solved now with ``navigator``, built from ``options``.
    """
    cached = store.solutions(name, frames, options) if store is not None else None
    if cached is not None:
        yield from cached
        return
    images = frame_images(store, renderer, name, frames, camera_to_body)
    try:
        for frame, (image, read_ms) in zip(frames, timed(images)):
            _cool_down()
            attitude = solve_body_attitude(navigator, camera_to_body, frame.location, frame.timestamp, image)
            timings = getattr(navigator, "last_timings", None)
            yield attitude, {"read_ms": read_ms, **(timings if isinstance(timings, dict) else {})}
    finally:
        images.close()
