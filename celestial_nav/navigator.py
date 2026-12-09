import datetime
import time as _time
import numpy as np
from dataclasses import dataclass
from PIL import Image
from typing import Iterable, Optional, Union

from common import Config, ECEF, Observer, Sky
from .lost_in_space import LostInSpace, _validate_pattern_checking_stars, star_centroids

class Navigator:
    def __init__(
        self,
        sky: Sky,
        fov_range: tuple[int, int] = (40, 60),
        star_max_magnitude=7,
        pattern_checking_stars: Optional[int] = None,
        distortion: float = 0.0,
        solve_timeout_ms: Optional[float] = None,
    ):
        self.sky = sky
        # Calibrated radial distortion k of the lens (tetra3 model), fixed in the plate solve.
        self._distortion = float(distortion)
        if solve_timeout_ms is not None and not solve_timeout_ms > 0:
            raise ValueError("solve_timeout_ms must be positive or None")
        self._solve_timeout_ms = solve_timeout_ms  # None: exhaustive, CPU-independent search
        if not -1 < self._distortion < 1:
            raise ValueError("distortion must be in (-1, 1)")
        self._pattern_checking_stars = _validate_pattern_checking_stars(
            pattern_checking_stars
        )
        db_path = LostInSpace.get_db_path(min_fov=fov_range[0], max_fov=fov_range[1], star_max_magnitude=star_max_magnitude)
        if not db_path.exists():
            db_path = LostInSpace.generate_db(min_fov=fov_range[0], max_fov=fov_range[1], star_max_magnitude=star_max_magnitude)
        self._lis = LostInSpace(db_path)

    def find_solution(
        self,
        image: Image.Image,
    ) -> Optional[LostInSpace.Solution]:
        solve_options = {"distortion": getattr(self, "_distortion", 0.0)}
        pattern_checking_stars = getattr(
            self,
            "_pattern_checking_stars",
            None,
        )
        if pattern_checking_stars is not None:
            solve_options["pattern_checking_stars"] = pattern_checking_stars
        tic = _time.perf_counter()
        pixels = self._pixels(image)
        pixels_done = _time.perf_counter()
        centroids = star_centroids(pixels)
        detect_done = _time.perf_counter()
        if getattr(self, "_solve_timeout_ms", None) is not None:
            # the limit covers the whole frame, star detection included
            left_ms = self._solve_timeout_ms - (detect_done - tic) * 1e3
            solve_options["solve_timeout_ms"] = max(left_ms, 1e-3)
        solution = self._lis.solve_centroids(centroids, pixels.shape, **solve_options)
        self.last_solution = solution
        self.last_timings = {  # per-step benchmark of the latest solve, in ms
            "pixels_ms": (pixels_done - tic) * 1e3,
            "detect_ms": (detect_done - pixels_done) * 1e3,
            "match_ms": (_time.perf_counter() - detect_done) * 1e3,
            "stars": len(centroids),
        }
        return solution

    @staticmethod
    def _pixels(image: Image.Image) -> np.ndarray:
        """Luminance as float; the image is solved at the resolution it arrives in."""
        if image.mode == "I;16" or image.mode == "I":
            return np.asarray(image, dtype=np.float32)
        return np.asarray(image.convert("L"), dtype=np.float32)

    def estimate_orientation(
        self,
        image: Image.Image,
        time: datetime.datetime,
        latitude_deg: float,
        longitude_deg: float,
        elevation_m: float = 0.0,
    ) -> Observer:
        observer = Observer()
        observer.set_time(time)
        observer.set_location(latitude=latitude_deg, longitude=longitude_deg, elevation=elevation_m)
        solution = self.find_solution(image)

        if solution is None:
            return observer

        tic = _time.perf_counter()
        dir_ecef, up_ecef = self.sky.radec_to_ecef(observer, solution.ra, solution.dec, solution.roll)
        ecef_to_ned = ECEF.ecef_to_ned(observer.latitude, observer.longitude)
        look_dir = ecef_to_ned @ dir_ecef
        look_up = ecef_to_ned @ up_ecef
        observer.set_look_direction(look_dir=look_dir, look_up=look_up)
        if isinstance(getattr(self, "last_timings", None), dict):
            self.last_timings["attitude_ms"] = (_time.perf_counter() - tic) * 1e3
        return observer

    @dataclass
    class Location:
        latitude_deg: float
        longitude_deg: float

    @dataclass
    class ImageTimeOrientation:
        image: Image.Image
        time: datetime.datetime
        look_dir_ned: np.ndarray
        look_up_ned: np.ndarray

    @dataclass
    class ImageTimeZenit:
        image: Image.Image
        time: datetime.datetime
        zenit_cam: np.ndarray

    def estimate_location_full_orientation(self, data : Union[ImageTimeOrientation, Iterable[ImageTimeOrientation]]) -> Optional[Location]:
        if isinstance(data, self.ImageTimeOrientation):
            data = [data]

        items = []

        for item in data:
            observer = Observer()
            observer.set_time(item.time)
            observer.set_look_direction(look_dir=item.look_dir_ned, look_up=item.look_up_ned)
            observer.set_location(latitude=0.0, longitude=0.0)
            solution = self.find_solution(item.image)
            if solution:
                items.append((observer, solution))

        if not items:
            return None

        lat, lon = 0.0, 0.0

        for _ in range(Config.MAX_NAVIGATION_ITERATIONS):
            ecef_vectors = []
            ned_vectors = []

            for observer, solution in items:
                observer.set_location(latitude=lat, longitude=lon)
                dir_ecef, up_ecef = self.sky.radec_to_ecef(observer, solution.ra, solution.dec, solution.roll)
                ecef_vectors.append(dir_ecef)
                ecef_vectors.append(up_ecef)
                ned_vectors.append(observer.look_dir)
                ned_vectors.append(observer.look_up)

            ecef_vectors = np.array(ecef_vectors)
            ned_vectors = np.array(ned_vectors)
            lat, lon = ECEF.find_location(
                ecef_vectors=ecef_vectors,
                ned_vectors=ned_vectors
            )

            diff = np.linalg.norm(ECEF.north_east_vector(lat, lon, observer.latitude, observer.longitude))
            if diff < 1.0:
                break


        return self.Location(latitude_deg=lat, longitude_deg=lon)

    def estimate_location(self, data: Union[ImageTimeZenit, Iterable[ImageTimeZenit]]) -> Optional[Location]:
        if isinstance(data, self.ImageTimeZenit):
            data = [data]

        items = []

        for item in data:
            zenit_cam = np.asarray(item.zenit_cam, dtype=float)
            if zenit_cam.shape != (3,) or not np.isfinite(zenit_cam).all():
                raise ValueError("zenit_cam must be a finite 3D vector")

            norm = np.linalg.norm(zenit_cam)
            if np.isclose(norm, 0.0, atol=Config.FLOAT_TOL):
                raise ValueError("zenit_cam must be non-zero")

            solution = self.find_solution(item.image)
            if solution:
                observer = Observer()
                observer.set_time(item.time)
                observer.set_location(latitude=0.0, longitude=0.0)
                items.append((observer, solution, zenit_cam / norm))

        if not items:
            return None

        lat, lon = 0.0, 0.0

        for _ in range(Config.MAX_NAVIGATION_ITERATIONS):
            previous_lat, previous_lon = lat, lon
            zenits_ecef = []

            for observer, solution, zenit_cam in items:
                observer.set_location(latitude=lat, longitude=lon)
                direction, up = self.sky.radec_to_ecef(observer, solution.ra, solution.dec, solution.roll)
                right = np.cross(direction, up)
                right /= np.linalg.norm(right)
                up = np.cross(right, direction)

                zenit_ecef = np.column_stack((right, up, direction)) @ zenit_cam
                zenits_ecef.append(zenit_ecef / np.linalg.norm(zenit_ecef))

            zenit_ecef = np.sum(zenits_ecef, axis=0)
            norm = np.linalg.norm(zenit_ecef)
            if np.isclose(norm, 0.0, atol=Config.FLOAT_TOL):
                return None

            x, y, z = zenit_ecef / norm
            lat = np.degrees(np.arctan2(z, np.hypot(x, y)))
            lon = np.degrees(np.arctan2(y, x))

            diff = np.linalg.norm(ECEF.north_east_vector(previous_lat, previous_lon, lat, lon))
            if diff < 1.0:
                break

        return self.Location(latitude_deg=lat, longitude_deg=lon)
