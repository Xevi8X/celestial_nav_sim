from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np


class ImageFormat(Enum):
    MONO8 = auto()
    MONO16 = auto()
    RGB8 = auto()

    @property
    def channels(self):
        return 3 if self is ImageFormat.RGB8 else 1

    @property
    def dtype(self):
        return np.uint16 if self is ImageFormat.MONO16 else np.uint8

    @property
    def max_value(self):
        return 65535 if self is ImageFormat.MONO16 else 255

    @property
    def output_scale(self):
        # Pixel values are physical camera counts. Bit depth changes only the
        # available range and dtype; it is not a radiometric gain.
        return 1.0

    @property
    def navigation_scale(self):
        # tetra3 works on an 8-bit copy. This conversion must not leak into
        # camera flux, background, or noise units.
        return 257.0 if self is ImageFormat.MONO16 else 1.0

    @property
    def monochromatic(self):
        return self is not ImageFormat.RGB8


@dataclass
class CameraGeometry:
    """Parameters that define the image plane and its projection."""

    fov: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    image_format: ImageFormat = ImageFormat.MONO8
    distortion: float = 0.0  # tetra3 radial k: shift at width/2 from the centre, negative is barrel


@dataclass
class CameraImageModel:
    """Parameters that turn projected sources into pixel values."""

    exposure_time: float = 0.1
    flux: float = 5e5
    fwhm: float = 3.0
    sky_background: float = 3.0
    read_noise: float = 1.0
    impulsive_noise_probability: float = 0.0
    impulsive_noise_sigma: float = 0.0
    black_level: float = 0.0  # noise-free sensor pedestal, output counts, added before clipping


@dataclass
class Camera:
    """Camera configuration that may be filled incrementally by a calibrator."""

    geometry: CameraGeometry = field(default_factory=CameraGeometry)
    image_model: CameraImageModel = field(default_factory=CameraImageModel)

    def is_valid(self) -> bool:
        geometry = self.geometry
        image_model = self.image_model
        try:
            return (
                isinstance(geometry, CameraGeometry)
                and isinstance(image_model, CameraImageModel)
                and geometry.fov is not None
                and np.isfinite(geometry.fov)
                and 0 < geometry.fov < 180
                and isinstance(geometry.width, (int, np.integer))
                and not isinstance(geometry.width, bool)
                and geometry.width > 0
                and isinstance(geometry.height, (int, np.integer))
                and not isinstance(geometry.height, bool)
                and geometry.height > 0
                and isinstance(geometry.image_format, ImageFormat)
                and np.isfinite((
                    image_model.exposure_time,
                    image_model.flux,
                    image_model.fwhm,
                    image_model.sky_background,
                    image_model.read_noise,
                    image_model.impulsive_noise_probability,
                    image_model.impulsive_noise_sigma,
                    image_model.black_level,
                )).all()
                and image_model.exposure_time > 0
                and image_model.flux > 0
                and image_model.fwhm > 0
                and image_model.sky_background >= 0
                and image_model.read_noise >= 0
                and image_model.impulsive_noise_probability >= 0
                and image_model.impulsive_noise_sigma >= 0
                and image_model.black_level >= 0
            )
        except (AttributeError, TypeError, ValueError):
            return False

    def set_image(
        self,
        width: int,
        height: int,
        image_format: ImageFormat,
    ) -> None:
        self.geometry.width = width
        self.geometry.height = height
        self.geometry.image_format = image_format

    def set_fov(self, fov: float) -> None:
        self.geometry.fov = fov

    def set_exposure_time(self, exposure_time: float) -> None:
        self.image_model.exposure_time = exposure_time

    def set_photometry(self, flux: float, fwhm: float) -> None:
        self.image_model.flux = flux
        self.image_model.fwhm = fwhm

    def set_noise(
        self,
        sky_background: float,
        read_noise: float,
        impulsive_noise_probability: float = 0.0,
        impulsive_noise_sigma: float = 0.0,
    ) -> None:
        self.image_model.sky_background = sky_background
        self.image_model.read_noise = read_noise
        self.image_model.impulsive_noise_probability = (
            impulsive_noise_probability
        )
        self.image_model.impulsive_noise_sigma = impulsive_noise_sigma

    @property
    def focal_length(self) -> float:
        if not self.is_valid():
            raise ValueError("camera is not valid")
        geometry = self.geometry
        return geometry.width / (
            2 * np.tan(np.radians(geometry.fov) / 2)
        )

    def distort(self, xy: np.ndarray) -> np.ndarray:
        """Pinhole pixel positions (N x 2, x y) moved by the radial distortion (inverse of tetra3's undistortion)."""
        k = float(self.geometry.distortion)
        xy = np.asarray(xy, dtype=np.float64)
        if k == 0.0 or xy.size == 0:
            return xy
        half_width = self.geometry.width / 2
        center = np.array([(self.geometry.width - 1) / 2, (self.geometry.height - 1) / 2])
        with np.errstate(invalid="ignore", divide="ignore"):
            r_undistorted = np.linalg.norm(xy - center, axis=1) / half_width
            r = r_undistorted.copy()
            for _ in range(20):  # Newton on r (1 - k r^2) / (1 - k) = r_undistorted
                r -= (r * (1 - k * r**2) / (1 - k) - r_undistorted) / ((1 - 3 * k * r**2) / (1 - k))
            scale = np.where(r_undistorted > 0, r / r_undistorted, 1.0)
        return center + (xy - center) * scale[:, None]

    @property
    def camera_matrix(self) -> np.ndarray:
        if not self.is_valid():
            raise ValueError("camera is not valid")
        geometry = self.geometry
        f = self.focal_length
        return np.array([
            [f, 0, (geometry.width - 1) / 2],
            [0, -f, (geometry.height - 1) / 2],
            [0, 0, 1],
        ])

    def ground_mask(self, observer_matrix) -> np.ndarray:
        if not self.is_valid():
            raise ValueError("camera is not valid")
        observer_matrix = np.asarray(observer_matrix, dtype=np.float64)
        if observer_matrix.shape != (3, 3):
            raise ValueError("observer_matrix must have shape (3, 3)")

        geometry = self.geometry
        focal_length = self.focal_length
        center_x = (geometry.width - 1) / 2
        center_y = (geometry.height - 1) / 2
        camera_x = (
            np.arange(geometry.width, dtype=np.float64) - center_x
        ) / focal_length
        camera_y = (
            center_y - np.arange(geometry.height, dtype=np.float64)
        ) / focal_length
        ray_down = (
            camera_x[None, :] * observer_matrix[0, 2]
            + camera_y[:, None] * observer_matrix[1, 2]
            + observer_matrix[2, 2]
        )
        return ray_down > 0
