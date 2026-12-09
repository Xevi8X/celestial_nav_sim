"""Fig. 3 data: real vs. rendered crops of the stars used in the flux/FWHM fit (RAW figure frames).

Run from celestial_nav_sim/: PYTHONPATH=. .venv/bin/python bin/star_fit_figure/five.py
"""
import importlib.util, pickle, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
root = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(root))
import sky_render.calibrator as cal
from sky_render import Renderer
from common import Sky, Io
from experiments import renderer_tuning
spec = importlib.util.spec_from_file_location("pipeline", root / "bin" / "experiments.py")
pipeline = importlib.util.module_from_spec(spec); spec.loader.exec_module(pipeline)
captured = []; _orig = cal.CalibrationContext
cal.CalibrationContext = lambda *a, **k: captured.append(_orig(*a, **k)) or captured[-1]
# Figure stars: single-region detection masks, round images, circles shrinking with magnitude.
LYRA, CAS, DIPPER = pipeline._FIGURE_FRAMES[2][0], pipeline._FIGURE_FRAMES[1][0], pipeline._FIGURE_FRAMES[0][0]
STARS = {"dubhe": (54061,), "schedar": (3179,), "phecda": (58001,), "hip112724": (112724,)}
FRAMES = {"dubhe": (DIPPER, 2), "schedar": (CAS, 2), "phecda": (DIPPER, 1), "hip112724": (CAS, 0)}
ALL = '--all' in sys.argv  # dump every photometry star, to choose the figure stars
sky = Sky(); half = 50; crops = []
for name, (session, frame) in FRAMES.items():
    path = pipeline._RAW_DIRECTORY / session / pipeline._FIGURE_EXPOSURE / f"frame_{frame:09d}.raw"
    photo = Io.load_raw(path, *pipeline._SECRET_LOCATION)
    observer, camera, _ = renderer_tuning._fit_photo(photo, name, sky)
    measured = {s.catalog_id: s for s in captured[-1].star_measurements}
    real = np.asarray(photo.image, dtype=float)
    rend = np.asarray(Renderer(sky, camera).render(observer, noise_seed=0), dtype=float)
    for hip in (measured if ALL else STARS.get(name, ())):
        s = measured.get(hip)
        if s is None:
            print(name, hip, "not among the photometry stars", flush=True); continue
        x, y = int(round(s.centroid_x)), int(round(s.centroid_y))
        r = 40
        y0, x0 = max(0, y - r), max(0, x - r)
        win = uniform_filter(rend[y0:y + r + 1, x0:x + r + 1], 3)
        dy, dx = np.unravel_index(np.argmax(win), win.shape); ry, rx = y0 + dy, x0 + dx
        mask = np.zeros((2 * half + 1, 2 * half + 1), bool)
        my, mx = s.patch_y0 - (y - half), s.patch_x0 - (x - half)
        mask[my:my + s.source_mask.shape[0], mx:mx + s.source_mask.shape[1]] = s.source_mask
        crops.append(dict(image=name, mask=mask, mag=s.magnitude, id=hip, offset=(rx - x, ry - y),
                          real=real[y - half:y + half + 1, x - half:x + half + 1],
                          rend=rend[ry - half:ry + half + 1, rx - half:rx + half + 1],
                          flux=camera.image_model.flux, fwhm=camera.image_model.fwhm))
        print(name, hip, round(s.magnitude, 2), "render offset px", (rx - x, ry - y), flush=True)
pickle.dump(crops, open(Path(__file__).with_name("five_all.pkl" if ALL else "five.pkl"), "wb"))
