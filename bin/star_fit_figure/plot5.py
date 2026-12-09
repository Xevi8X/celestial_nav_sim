import pickle; from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
here = Path(__file__).parent
crops = pickle.load(open(here / "five.pkl", "rb"))
import sys
R = int(sys.argv[1]) if len(sys.argv) > 1 else 10  # shown crop half-size; 10 px superpixels ~ 20 px of the old demosaiced frames
from scipy.ndimage import uniform_filter
for c in crops:
    # centre the real crop on the detected area and the rendered crop on its brightest spot nearby
    yy, xx = np.nonzero(c["mask"]); my, mx = int(round(yy.mean())), int(round(xx.mean()))
    m = c["rend"].shape[0] // 2; w = uniform_filter(c["rend"], 3)[m - 8:m + 9, m - 8:m + 9]
    ry, rx = np.add(np.unravel_index(w.argmax(), w.shape), m - 8)
    c["mask"] = c["mask"][my - R:my + R + 1, mx - R:mx + R + 1]
    c["real"] = c["real"][my - R:my + R + 1, mx - R:mx + R + 1]
    c["rend"] = c["rend"][ry - R:ry + R + 1, rx - R:rx + R + 1]
pick = sorted(crops, key=lambda c: c["mag"])
from matplotlib.colors import PowerNorm
# one common scale for all panels, so brightness can be compared across columns
lo = np.median([np.median(c[k]) for c in pick for k in ("real", "rend")]); hi = max(c[k].max() for c in pick for k in ("real", "rend"))
norms = [PowerNorm(0.5, vmin=lo, vmax=hi, clip=True)] * len(pick)
W, n, gap = 3.45, len(pick), 0.04  # inches: same gap between columns and between rows
left, right, top_text, bottom = 0.26, 0.02, 0.26, 0.02
a = (W - left - right - (n - 1) * gap) / n
H = top_text + 3 * a + 2 * gap + bottom
fig, axes = plt.subplots(3, n, figsize=(W, H))
fig.subplots_adjust(left=left / W, right=1 - right / W, top=1 - top_text / H, bottom=bottom / H, wspace=gap / a, hspace=gap / a)
for k, c in enumerate(pick):
    for row, key in enumerate(("real", "real", "rend")):
        a = c[key]; ax = axes[row, k]
        ax.imshow(a, cmap="gray", norm=norms[k], interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        if row == 1:
            ax.contour(c["mask"].astype(float), levels=[0.5], colors="red", linewidths=0.8)
            r3 = 3 * np.sqrt(c["mask"].sum() / np.pi)
            yy, xx = np.nonzero(c["mask"]); cx, cy = xx.mean(), yy.mean()
            ax.add_patch(plt.Circle((cx, cy), r3, fill=False, color="#2ca02c", linewidth=0.8))
    axes[0, k].set_title(f"{c['mag']:.1f} mag", fontsize=9, pad=4)
axes[0, 0].set_ylabel("Real", fontsize=9); axes[1, 0].set_ylabel("Real", fontsize=9); axes[2, 0].set_ylabel("Rendered", fontsize=9)
for ext in ("eps", "png"): fig.savefig(here / f"star_fit_{R}.{ext}", dpi=200)
print([(c["image"], round(c["mag"], 2), c["offset"]) for c in pick])
