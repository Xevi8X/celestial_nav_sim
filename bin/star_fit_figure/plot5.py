import pickle; from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
here = Path(__file__).parent
crops = pickle.load(open(here / "five.pkl", "rb"))
lyra = [c for c in crops if c["image"] == "lyra"]
other = sorted((c for c in crops if c["image"] != "lyra" and c["id"] not in (67301, 54061, 65477)), key=lambda c: c["mag"])
H = 20  # shown crop: 41x41 px
for c in crops:
    m = c["real"].shape[0] // 2
    for k in ("real", "rend", "mask"): c[k] = c[k][m - H:m + H + 1, m - H:m + H + 1]
pick = sorted(lyra + other[:max(0, 4 - len(lyra))], key=lambda c: c["mag"])
from matplotlib.colors import PowerNorm
lo = np.median([np.median(c[k]) for c in pick for k in ('real', 'rend')]); hi = max(c[k].max() for c in pick for k in ('real', 'rend'))
norm = PowerNorm(0.5, vmin=lo, vmax=hi, clip=True)
W, n, gap = 3.45, len(pick), 0.04  # inches: same gap between columns and between rows
left, right, top_text, bottom = 0.26, 0.02, 0.26, 0.02
a = (W - left - right - (n - 1) * gap) / n
H = top_text + 3 * a + 2 * gap + bottom
fig, axes = plt.subplots(3, n, figsize=(W, H))
fig.subplots_adjust(left=left / W, right=1 - right / W, top=1 - top_text / H, bottom=bottom / H, wspace=gap / a, hspace=gap / a)
for k, c in enumerate(pick):
    for row, key in enumerate(("real", "real", "rend")):
        a = c[key]; ax = axes[row, k]
        ax.imshow(a, cmap="gray", norm=norm, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        if row == 1:
            ax.contour(c["mask"].astype(float), levels=[0.5], colors="red", linewidths=0.8)
            r3 = 3 * np.sqrt(c["mask"].sum() / np.pi)
            yy, xx = np.nonzero(c["mask"]); cx, cy = xx.mean(), yy.mean()
            ax.add_patch(plt.Circle((cx, cy), r3, fill=False, color="#2ca02c", linewidth=0.8))
    axes[0, k].set_title(f"{c['mag']:.1f} mag", fontsize=9, pad=4)
axes[0, 0].set_ylabel("Real", fontsize=9); axes[1, 0].set_ylabel("Real", fontsize=9); axes[2, 0].set_ylabel("Rendered", fontsize=9)
for ext in ("eps", "png"): fig.savefig(here / f"star_fit.{ext}", dpi=200)
print([(c["image"], round(c["mag"], 2), c["offset"]) for c in pick])
