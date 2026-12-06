"""Deflection of the vertical from the EGM2008 geoid (GeographicLib 5' PGM grid).

xi (north) and eta (east) are the angles between the plumb line (astronomic vertical)
and the ellipsoid normal: xi = -dN/(R dphi), eta = -dN/(R cos(phi) dlambda), so that
astronomic Phi = phi + xi and Lambda = lambda + eta / cos(phi).
"""
import io
import tarfile
import urllib.request

import numpy as np

from .config import Config
from .ecef import ECEF

_URL = "https://downloads.sourceforge.net/project/geographiclib/geoids-distrib/egm2008-5.tar.bz2"
_MEMBER = "geoids/egm2008-5.pgm"
_EARTH_RADIUS_M = 6371000.0
_grid = None  # (xi_rad, eta_rad), rows 90N..90S, columns 0E..360E


def _path():
    return Config.CACHE_DIR / _MEMBER


def _download(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(_URL) as response:
        archive = tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:bz2")
    path.write_bytes(archive.extractfile(_MEMBER).read())


def deflection_grid(raw: bytes):
    """(xi, eta) in radians on the grid of a GeographicLib geoid PGM file."""
    offset = scale = None
    fields = []
    position = 0
    while len(fields) < 4:
        end = raw.index(b"\n", position)
        line = raw[position:end]
        position = end + 1
        if line.startswith(b"#"):
            words = line[1:].split()
            if words[:1] == [b"Offset"]:
                offset = float(words[1])
            elif words[:1] == [b"Scale"]:
                scale = float(words[1])
        else:
            fields += line.split()
    if fields[0] != b"P5" or offset is None or scale is None:
        raise ValueError("not a GeographicLib geoid PGM file")
    width, height = int(fields[1]), int(fields[2])
    heights = offset + scale * np.frombuffer(raw, ">u2", width * height, position).reshape(height, width)

    step = np.radians(360.0 / width)
    latitude = np.radians(np.linspace(90.0, -90.0, height))[:, None]
    north = -np.gradient(heights, axis=0) / step  # rows run north to south
    east = (np.roll(heights, -1, axis=1) - np.roll(heights, 1, axis=1)) / (2.0 * step)
    cos_latitude = np.cos(latitude)
    xi = -north / _EARTH_RADIUS_M
    eta = np.divide(-east, _EARTH_RADIUS_M * cos_latitude,
                    out=np.zeros_like(east), where=cos_latitude > 1e-9)
    return xi.astype(np.float32), eta.astype(np.float32)


def deflection_rad(latitude_deg, longitude_deg):
    """Bilinearly interpolated EGM2008 (xi, eta) in radians; downloads the grid on first use."""
    global _grid
    if _grid is None:
        path = _path()
        if not path.exists():
            _download(path)
        _grid = deflection_grid(path.read_bytes())
    xi, eta = _grid
    height, width = xi.shape
    row = (90.0 - float(latitude_deg)) * (height - 1) / 180.0
    column = (float(longitude_deg) % 360.0) * width / 360.0
    r0 = min(int(row), height - 2)
    c0 = int(column) % width
    c1 = (c0 + 1) % width
    dr, dc = row - r0, column - int(column)

    def interpolate(grid):
        top = (1 - dc) * grid[r0, c0] + dc * grid[r0, c1]
        bottom = (1 - dc) * grid[r0 + 1, c0] + dc * grid[r0 + 1, c1]
        return float((1 - dr) * top + dr * bottom)

    return interpolate(xi), interpolate(eta)


def gravity_ned(latitude_deg, longitude_deg):
    """Gravity vector in the geodetic NED frame, along the EGM2008 plumb line."""
    xi, eta = deflection_rad(latitude_deg, longitude_deg)
    direction = np.array([-xi, -eta, 1.0])
    return Config.GRAVITY * direction / np.linalg.norm(direction)


def _latitude_longitude(vector):
    x, y, z = vector
    return np.degrees(np.arctan2(z, np.hypot(x, y))), np.degrees(np.arctan2(y, x))


def geodetic_from_zenith(zenith_ecef):
    """Geodetic (lat, lon) whose EGM2008 plumb-line zenith points along zenith_ecef.

    The zenith is rotated by the rotation that maps the plumb-line zenith at the current
    estimate onto the ellipsoid normal [0, 0, -1] (NED), repeated until the estimate settles.
    """
    zenith = np.asarray(zenith_ecef, dtype=float)
    zenith = zenith / np.linalg.norm(zenith)
    latitude, longitude = _latitude_longitude(zenith)
    normal = np.array([0.0, 0.0, -1.0])
    for _ in range(Config.MAX_NAVIGATION_ITERATIONS):
        previous = latitude, longitude
        ecef_to_ned = ECEF.ecef_to_ned(latitude, longitude)
        plumb = -gravity_ned(latitude, longitude) / Config.GRAVITY
        axis = np.cross(plumb, normal)
        skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
        to_normal = np.eye(3) + skew + skew @ skew / (1.0 + plumb @ normal)  # Rodrigues, plumb -> normal
        latitude, longitude = _latitude_longitude(ecef_to_ned.T @ to_normal @ ecef_to_ned @ zenith)
        if np.hypot(latitude - previous[0], longitude - previous[1]) < 1e-8:  # ~1 mm
            break
    return float(latitude), float(longitude)
