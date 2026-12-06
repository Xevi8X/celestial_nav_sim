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

    The plumb-line zenith z^W = [a, b, c] (NED) is read at the rough (astronomic) position;
    then zenith = R_W^F(lat, lon) z^W is solved for (lat, lon) in closed form.
    """
    zenith = np.asarray(zenith_ecef, dtype=float)
    x, y, z = zenith / np.linalg.norm(zenith)
    a, b, c = -gravity_ned(*_latitude_longitude((x, y, z))) / Config.GRAVITY
    # z = a cos(lat) - c sin(lat)
    latitude = np.arcsin(np.clip(z / np.hypot(a, c), -1.0, 1.0)) - np.arctan2(a, -c)
    # [x, y] = rotation(lon) [h, b], h = -a sin(lat) - c cos(lat)
    horizontal = -a * np.sin(latitude) - c * np.cos(latitude)
    longitude = np.arctan2(y, x) - np.arctan2(b, horizontal)
    return float(np.degrees(latitude)), float((np.degrees(longitude) + 180.0) % 360.0 - 180.0)
