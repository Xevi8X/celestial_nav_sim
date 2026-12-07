"""Tune a renderer from photographs and render average-model comparisons."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from common import ImageData, Io, Observer, Sky
from sky_render import (
    CalibrationConfig,
    CalibrationError,
    Camera,
    CameraGeometry,
    CameraImageModel,
    Calibrator,
    Renderer,
    StepReport,
)


__all__ = ["Input", "Output", "run"]


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Input:
    """Photographs and sky model used for renderer tuning."""

    images: list[ImageData]
    sky: Sky
    # The first images are kept, with their renders, for the comparison figures; the rest only
    # contribute their fitted cameras (a full-resolution frame is ~25 MB).
    figure_images: int = 3


@dataclass(frozen=True)
class Output:
    """Calibrated models and real-versus-rendered comparison data."""

    camera: Camera
    fitted_cameras: tuple[Camera, ...]
    observers: tuple[Observer, ...]
    photos: tuple[Image.Image, ...]
    rendered_photos: tuple[Image.Image, ...]
    histograms: tuple[Mapping[str, object], ...]
    attitude_noise_std_deg: float


def _validate_input(value: Input) -> None:
    if not isinstance(value, Input):
        raise TypeError("input must be a renderer-tuning Input")
    if not isinstance(value.images, list) or not value.images:
        raise ValueError("images must be a non-empty list")
    if not all(isinstance(image, ImageData) for image in value.images):
        raise TypeError("images must contain ImageData values")
    if not isinstance(value.sky, Sky):
        raise TypeError("sky must be a Sky")
    if isinstance(value.figure_images, bool) or not isinstance(value.figure_images, int) or value.figure_images < 1:
        raise ValueError("figure_images must be a positive integer")

def _average_cameras(
    cameras: Sequence[Camera],
    *,
    exposure_s: float | None = None,
) -> Camera:
    if not cameras:
        raise ValueError("at least one camera is required")

    first = cameras[0]
    geometry_key = (
        first.geometry.width,
        first.geometry.height,
        first.geometry.image_format,
    )
    if any(
        (
            camera.geometry.width,
            camera.geometry.height,
            camera.geometry.image_format,
        )
        != geometry_key
        for camera in cameras[1:]
    ):
        raise ValueError("renderer photos must have equal dimensions and format")

    values = np.asarray(
        [
            (
                camera.geometry.fov,
                camera.geometry.distortion,
                camera.image_model.flux,
                camera.image_model.fwhm,
                camera.image_model.sky_background,
                camera.image_model.read_noise,
                camera.image_model.impulsive_noise_probability,
                camera.image_model.impulsive_noise_sigma,
                camera.image_model.black_level,
            )
            for camera in cameras
        ],
        dtype=float,
    )
    if not np.isfinite(values).all():
        raise ValueError("cannot average non-finite camera parameters")

    (
        fov,
        distortion,
        flux,
        fwhm,
        sky_background,
        read_noise,
        impulsive_noise_probability,
        impulsive_noise_sigma,
        black_level,
    ) = np.mean(values, axis=0)
    return Camera(
        geometry=CameraGeometry(
            fov=float(fov),
            width=first.geometry.width,
            height=first.geometry.height,
            image_format=first.geometry.image_format,
            distortion=float(distortion),
        ),
        image_model=CameraImageModel(
            exposure_time=(
                first.image_model.exposure_time
                if exposure_s is None
                else float(exposure_s)
            ),
            flux=float(flux),
            fwhm=float(fwhm),
            sky_background=float(sky_background),
            read_noise=float(read_noise),
            impulsive_noise_probability=float(impulsive_noise_probability),
            impulsive_noise_sigma=float(impulsive_noise_sigma),
            black_level=float(black_level),
        ),
    )


def _fit_photo(
    photo: ImageData,
    label: str,
    sky: Sky,
) -> tuple[Observer, Camera, tuple[StepReport, ...]]:
    calibration_options: dict[str, object] = {
        "exposure_time": photo.exposure_s,
        "time_reference": "start",
        # Each photograph gets the full rough search; tetra3 stalls on some faint frames, which are skipped.
        "plate_solve_timeout_s": 300.0,
        "black_level": float(photo.black_level),
    }
    calibrator = Calibrator(
        sky,
        config=CalibrationConfig(**calibration_options),
    )
    try:
        observer, camera = calibrator.estimate_camera(
            photo.image,
            photo.observation_time,
            float(photo.latitude_deg),
            float(photo.longitude_deg),
            photo.elevation_m,
        )
    except CalibrationError as error:
        raise CalibrationError(f"{label}/{error.step}", error.reason) from error

    return observer, camera, tuple(calibrator.last_reports)


def _luminance(image: Image.Image) -> np.ndarray:
    values = np.asarray(image, dtype=float)
    if values.ndim == 3:
        values = np.mean(values, axis=2)
    return values


HISTOGRAM_RANGE = (3000.0, 5000.0)  # counts, around the 4096 sensor black level
HISTOGRAM_BINS = 125  # 16-count bins


def _histograms(
    photos: Sequence[Image.Image],
    rendered_photos: Sequence[Image.Image],
    intensity_range: tuple[float, float] = HISTOGRAM_RANGE,
) -> tuple[Mapping[str, object], ...]:
    if len(photos) != len(rendered_photos):
        raise ValueError("real and rendered photo counts must match")
    rows: list[Mapping[str, object]] = []
    for index, (photo, rendered_photo) in enumerate(
        zip(photos, rendered_photos),
        start=1,
    ):
        real = _luminance(photo)
        rendered = _luminance(rendered_photo)
        edges = np.linspace(*intensity_range, HISTOGRAM_BINS + 1)
        centers = (edges[:-1] + edges[1:]) / 2.0

        for source, image in (("Real", real), ("Rendered", rendered)):
            counts, _ = np.histogram(image, bins=edges)
            rows.extend(
                {
                    "image_id": f"Image {index}",
                    "source": source,
                    "intensity": float(center),
                    "fraction": float(count / max(1, image.size)),
                }
                for center, count in zip(centers, counts)
            )
    return tuple(rows)


def _attitude_noise(reports: Sequence[Sequence[StepReport]]) -> float:
    residuals = [
        float(report.values["rmse_arcsec"]) / 3600.0
        for photo_reports in reports
        for report in photo_reports
        if report.name == "refined_fov"
    ]
    if not residuals:
        raise ValueError("renderer calibration did not report refined-FOV RMSE")
    return float(np.mean(residuals))


def run(input: Input) -> Output:
    """Fit every photograph, average the cameras that fitted, and compare with the average model.

    A photograph whose calibration fails (too few stars, no plate solution) is skipped with a
    warning; the comparison photographs (the first `figure_images`) must all fit.
    """

    _validate_input(input)
    records = input.images
    figure_count = min(input.figure_images, len(records))
    figure_records: list[ImageData] = []
    observers: list[Observer] = []
    fitted_cameras: list[Camera] = []
    reports: list[tuple[StepReport, ...]] = []
    skipped: list[str] = []
    for index, photo in enumerate(records, start=1):
        LOGGER.info("Tuning renderer from image %d/%d", index, len(records))
        try:
            observer, camera, photo_reports = _fit_photo(
                photo,
                f"Image {index}",
                input.sky,
            )
        except CalibrationError as error:
            if index <= figure_count:
                raise
            LOGGER.warning("Skipping image %d: %s", index, error)
            skipped.append(str(error))
            continue
        fitted_cameras.append(camera)
        reports.append(photo_reports)
        if index <= figure_count:
            figure_records.append(photo)
            observers.append(observer)
    LOGGER.info("Renderer tuned on %d of %d images", len(fitted_cameras), len(records))

    fitted_camera_tuple = tuple(fitted_cameras)
    average_camera = _average_cameras(fitted_camera_tuple)
    rendered_photos = tuple(
        Renderer(
            input.sky,
            _average_cameras(
                fitted_camera_tuple,
                exposure_s=photo.exposure_s,
            ),
        ).render(observer, noise_seed=0)
        for photo, observer in zip(figure_records, observers)
    )
    photos = tuple(photo.image for photo in figure_records)

    return Output(
        camera=average_camera,
        fitted_cameras=fitted_camera_tuple,
        observers=tuple(observers),
        photos=photos,
        rendered_photos=rendered_photos,
        histograms=_histograms(photos, rendered_photos),
        attitude_noise_std_deg=_attitude_noise(reports),
    )
