import unittest
from unittest import mock

import numpy as np

from common import Config, ECEF
from common import geoid


def _pgm(heights, offset=-1000.0, scale=0.05):
    height, width = heights.shape
    header = (f"P5\n# Offset {offset}\n# Scale {scale}\n{width} {height}\n65535\n").encode()
    values = np.round((heights - offset) / scale).astype(">u2")
    return header + values.tobytes()


def _grid(width=360, height=181):
    latitude = np.linspace(90.0, -90.0, height)[:, None]
    longitude = np.arange(width)[None, :] * 360.0 / width
    heights = 5.0 * latitude + 20.0 * np.sin(np.radians(longitude)) * np.cos(np.radians(latitude))
    return geoid.deflection_grid(_pgm(heights))


class DeflectionTests(unittest.TestCase):
    def test_geoid_rising_north_tilts_plumb_line_south(self):
        with mock.patch.object(geoid, "_grid", _grid()):
            xi, eta = geoid.deflection_rad(10.5, 0.0)
        expected_xi = -5.0 * 180.0 / np.pi / 6371000.0  # N = 5 m per degree of latitude
        self.assertAlmostEqual(xi, expected_xi, delta=abs(expected_xi) * 0.01)
        self.assertLess(eta, 0.0)  # geoid rises eastwards at longitude 0

    def test_correction_recovers_geodetic_position_from_plumb_line(self):
        with mock.patch.object(geoid, "_grid", _grid()):
            for latitude, longitude in ((52.2, 21.0), (-33.9, 151.2), (40.7, -74.0)):
                up_ned = -geoid.gravity_ned(latitude, longitude) / Config.GRAVITY
                x, y, z = ECEF.ecef_to_ned(latitude, longitude).T @ up_ned
                astronomic = (np.degrees(np.arctan2(z, np.hypot(x, y))), np.degrees(np.arctan2(y, x)))
                self.assertGreater(np.linalg.norm(ECEF.north_east_vector(latitude, longitude, *astronomic)), 100.0)
                geodetic = geoid.astronomic_to_geodetic(*astronomic)
                error_m = np.linalg.norm(ECEF.north_east_vector(latitude, longitude, *geodetic))
                self.assertLess(error_m, 1.0)


if __name__ == "__main__":
    unittest.main()
