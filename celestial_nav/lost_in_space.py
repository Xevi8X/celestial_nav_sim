from dataclasses import dataclass
from numbers import Integral
from PIL import Image
from pathlib import Path
from shutil import copy2
from typing import Any, Optional
import cv2
import time
import numpy as np
import tetra3

from common import Config


def _validate_pattern_checking_stars(value: object) -> Optional[int]:
    """Return a valid tetra3 pattern-search depth."""

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("pattern_checking_stars must be an integer or None")
    if value < 4:
        raise ValueError("pattern_checking_stars must be at least 4")
    return int(value)


_MAX_REFINEMENT_DEG = 1.0
_QUICK_PATTERN_STARS = 12
_MAX_SKIPPED_SPOTS = 2


def _separation_deg(a, b) -> float:
    """Angle between the boresights of two tetra3 results."""
    ra1, dec1, ra2, dec2 = np.radians((a["RA"], a["Dec"], b["RA"], b["Dec"]))
    cos = np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(ra1 - ra2)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


class LostInSpace:

    @dataclass
    class Solution:
        ra: float
        dec: float
        roll: float

        fov: float
        distortion: float
        rmse: float
        matches: int
        false_positive_prob: float

        visual: Image.Image

        # Match payloads are intentionally kept exactly as tetra3 returned them.
        matched_centroids: Any = None
        matched_stars: Any = None
        matched_catalog_ids: Any = None

    @staticmethod
    def get_db_path(min_fov, max_fov, star_max_magnitude):
        return Config.CACHE_DIR / f"t3_{int(min_fov)}_{int(max_fov)}_{int(star_max_magnitude)}.npz"

    @staticmethod
    def generate_db(min_fov=40, max_fov=60, star_max_magnitude=7) -> Path:
        # tetra3 resolves star_catalog relative to its package root, not data/.
        target = Path(tetra3.__file__).resolve().parent / "hip_main.dat"
        source = Config.CACHE_DIR / "hip_main.dat"

        if not target.exists():
            copy2(source, target)

        db_path = LostInSpace.get_db_path(min_fov, max_fov, star_max_magnitude)
        t3 = tetra3.Tetra3(load_database=None)
        t3.generate_database(
            save_as=db_path,
            max_fov=max_fov,
            min_fov=min_fov,
            star_max_magnitude=star_max_magnitude,
            star_catalog="hip_main",
        )

        return db_path
    
    def __init__(self, db_path):
        self._t3 = tetra3.Tetra3(load_database=db_path)

    def solve(
        self,
        image: Image.Image,
        distortion=(-0.5, 0.5),
        pattern_checking_stars = 30,
        solve_timeout_ms: Optional[float] = None,
    ) -> Optional[Solution]:
        """Plate-solve an image; `solve_timeout_ms` (tetra3's own limit) bounds each search."""
        _validate_pattern_checking_stars(pattern_checking_stars)
        timeout = {} if solve_timeout_ms is None else {"solve_timeout": solve_timeout_ms}
        return self._two_step(
            lambda **kw: self._t3.solve_from_image(image, return_visual=True, **timeout, **kw),
            distortion, pattern_checking_stars,
        )

    def solve_centroids(
        self,
        centroids: np.ndarray,
        size: tuple[int, int],
        distortion=(-0.5, 0.5),
        pattern_checking_stars = 30,
        solve_timeout_ms: Optional[float] = None,
    ) -> Optional[Solution]:
        """Solve from (y, x) centroids sorted by brightness, in an image of size (height, width).

        `solve_timeout_ms` bounds the whole search (all attempts); None searches exhaustively.
        """
        _validate_pattern_checking_stars(pattern_checking_stars)
        # tetra3 builds patterns from the first stars in the list and matches all of them.
        # A bright non-catalogue spot (a planet) among the first stalls the search for ~1 s:
        # shallow searches with the 0-2 brightest spots moved to the end, then the full one.
        # Deterministic (no time limit), so results do not depend on the CPU.
        centroids = np.asarray(centroids)
        attempts = [(skip, min(_QUICK_PATTERN_STARS, pattern_checking_stars)) for skip in range(_MAX_SKIPPED_SPOTS + 1)]
        attempts.append((0, pattern_checking_stars))
        deadline = None if solve_timeout_ms is None else time.perf_counter() + solve_timeout_ms / 1e3
        def remaining():  # tetra3 limit for the next call: the time left until the deadline
            return {} if deadline is None else {"solve_timeout": (deadline - time.perf_counter()) * 1e3}

        for skip, depth in attempts:
            if deadline is not None and time.perf_counter() >= deadline:
                return None
            subset = np.concatenate((centroids[skip:], centroids[:skip]))
            solution = self._two_step(
                lambda **kw: self._t3.solve_from_centroids(subset, size, **remaining(), **kw),
                distortion, depth, deadline,
            )
            if solution is not None:
                return solution
        return None

    @staticmethod
    def _two_step(solve, distortion, pattern_checking_stars, deadline=None) -> Optional[Solution]:
        solve_options = {
            "distortion": distortion,
            "pattern_checking_stars": pattern_checking_stars,
            "return_matches": True,
        }
        res = solve(**solve_options)

        # A solution not refined within the time limit is discarded, like a timeout: the
        # unrefined attitude can be off by a few arcminutes.
        if res and res.get("RA") is not None:
            if deadline is not None and time.perf_counter() >= deadline:
                return None
            refined = solve(fov_estimate=res["FOV"], **solve_options)
            if deadline is not None and time.perf_counter() >= deadline and not (
                    refined and refined.get("RA") is not None):
                return None
            # Solutions over 1 deg apart are different patterns: one of them is a
            # false match, so keep the one with the lower false-match probability.
            if refined and refined.get("RA") is not None and (
                    _separation_deg(res, refined) <= _MAX_REFINEMENT_DEG
                    or refined["Prob"] < res["Prob"]):
                res = refined

        if (
            not res
            or res.get("RA") is None
            or res.get("Dec") is None
            or res.get("Roll") is None
        ):
            return None

        solution = LostInSpace.Solution(
            ra=res["RA"],
            dec=res["Dec"],
            roll=res["Roll"],

            fov=res["FOV"],
            distortion=res["distortion"],
            rmse=res["RMSE"],
            matches=res["Matches"],
            false_positive_prob=res["Prob"],
            visual=res.get("visual"),
            matched_centroids=res.get("matched_centroids"),
            matched_stars=res.get("matched_stars"),
            matched_catalog_ids=res.get("matched_catID"),
        )
        return solution


def star_centroids(pixels: np.ndarray, sigma: float = 4.0, background_px: int = 25,
                   max_area_px: int = 400) -> np.ndarray:
    """Brightness-weighted (y, x) star centroids, brightest first (tetra3 convention).

    Local-mean background subtraction, a robust global noise estimate, and OpenCV
    connected components; one pass instead of tetra3's numpy centroiding.
    """
    image = np.asarray(pixels, dtype=np.float32)
    signal = image - cv2.blur(image, (background_px, background_px))
    noise = 1.4826 * np.median(np.abs(signal[::4, ::4]))
    mask = (signal > sigma * max(float(noise), 1e-6)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    rows, cols = np.nonzero(mask)  # weighted moments over detected pixels only
    flat = labels[rows, cols]
    weight = signal[rows, cols]
    total = np.bincount(flat, weight, count)
    y = np.bincount(flat, weight * rows, count)
    x = np.bincount(flat, weight * cols, count)
    area = stats[:, cv2.CC_STAT_AREA]
    keep = np.flatnonzero((area >= 2) & (area <= max_area_px) & (total > 0))
    keep = keep[keep > 0]  # label 0 is the background
    keep = keep[np.argsort(-total[keep])]
    return np.column_stack((y[keep] / total[keep], x[keep] / total[keep])) + 0.5  # pixel centre
