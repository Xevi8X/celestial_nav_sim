"""Per-image tuning (Lyra, then Big Dipper); real vs. rendered crops of the stars used in the fit."""
import sys, datetime as dt, pickle
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
root = Path("/home/wgajda/dev/celestial_nav/celestial_nav_sim"); sys.path.insert(0, str(root))
import sky_render.calibrator as cal
from sky_render import Renderer
from common import Sky, ImageData
from experiments import renderer_tuning
from experiments_location import LOCATION
captured = []; _orig = cal.CalibrationContext
cal.CalibrationContext = lambda *a, **k: captured.append(_orig(*a, **k)) or captured[-1]
sky = Sky(); half = 50; crops = []
for name, stamp in (("lyra", (22, 23, 48)), ("big_dipper", (22, 19, 34))):
    image = Image.open(root / f".data/20260829_{stamp[0]}{stamp[1]:02d}{stamp[2]:02d}.png")
    photo = ImageData(image=image, observation_time=dt.datetime(2026, 8, 29, *stamp, tzinfo=ZoneInfo("Europe/Warsaw")),
                      exposure_s=0.2, latitude_deg=LOCATION[0], longitude_deg=LOCATION[1], elevation_m=LOCATION[2])
    observer, camera, _ = renderer_tuning._fit_photo(photo, name, sky, 45.85)
    k = captured[-1].refined_solution.distortion
    stars = sorted(captured[-1].star_measurements, key=lambda s: s.magnitude)
    real = np.asarray(image, dtype=float)
    rend = np.asarray(Renderer(sky, camera).render(observer, noise_seed=0), dtype=float)
    print(name, 'real', real.shape, 'rend', rend.shape, flush=True)
    for s in stars:
        x, y = int(round(s.centroid_x)), int(round(s.centroid_y))
        r = 80
        y0, x0 = max(0, y - r), max(0, x - r)
        win = uniform_filter(rend[y0:y + r + 1, x0:x + r + 1], 5)
        dy, dx = np.unravel_index(np.argmax(win), win.shape); ry, rx = y0 + dy, x0 + dx
        mask = np.zeros((2 * half + 1, 2 * half + 1), bool)
        my, mx = s.patch_y0 - (y - half), s.patch_x0 - (x - half)
        mask[my:my + s.source_mask.shape[0], mx:mx + s.source_mask.shape[1]] = s.source_mask
        crops.append(dict(image=name, k=k, mask=mask, mag=s.magnitude, id=s.catalog_id, offset=(rx - x, ry - y),
                          real=real[y - half:y + half + 1, x - half:x + half + 1],
                          rend=rend[ry - half:ry + half + 1, rx - half:rx + half + 1],
                          flux=camera.image_model.flux, fwhm=camera.image_model.fwhm))
        print(name, round(s.magnitude, 2), s.catalog_id, "render offset px", (rx - x, ry - y), flush=True)
pickle.dump(crops, open(Path(__file__).with_name("five.pkl"), "wb"))
