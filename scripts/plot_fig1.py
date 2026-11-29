"""
plot_fig1.py - Figure 1 of the paper: what the H.264 decoder already tells us.

For each video, the share of the 396 macroblocks of a P-frame in each class (first 60 frames,
P-frames only, the same frames as policy_eval.py):
  COPIED  inter, cbp = 0, mv = 0   (an exact copy of the previous frame: policy A reuses it)
  MOVED   inter, cbp = 0, mv != 0  (same content, another place)
  CHANGED inter, cbp != 0          (residual coded)
  INTRA   intra-coded in a P-frame
Prints the table (for the text) and draws one 100 % bar per video.

  python scripts/plot_fig1.py [out.pdf] [--frames 60]
  (reads mb_info_<clip>.txt for hall, coastguard, akiyo, news, container, foreman)
"""
import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edgevit_io as E

CLIPS = [("hall", "Hall"), ("coastguard", "Coastguard"), ("akiyo", "Akiyo"),
         ("news", "News"), ("container", "Container"), ("foreman", "Foreman")]
CLASSES = [("COPIED", "#257de0"), ("MOVED", "#f47230"), ("CHANGED", "#00b894"), ("INTRA", "#f2a600")]

ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default="fig1_mb_classes.pdf")
ap.add_argument("--frames", type=int, default=60)
ap.add_argument("--dir", default=".", help="folder with the mb_info_<clip>.txt files")
a = ap.parse_args()

share = {}
for key, name in CLIPS:
    frames = E.parse_mb_info(os.path.join(a.dir, f"mb_info_{key}.txt"))[:a.frames]
    tot = np.zeros(4)
    nP = 0
    for f in frames:
        if f["is_intra"]:
            continue
        nP += 1
        seen = f["seen"]
        intra = f["intra"] & seen
        inter = seen & ~f["intra"]
        tot += [np.sum(inter & (f["cls"] == E.TOK_COPIED)),
                np.sum(inter & (f["cls"] == E.TOK_MOVED)),
                np.sum(inter & (f["cls"] == E.TOK_ACTIVE)),
                np.sum(intra)]
    share[name] = 100.0 * tot / tot.sum()
    print(f"{name:11s} P-frames {nP:3d}  " +
          "  ".join(f"{c} {v:5.1f} %" for (c, _), v in zip(CLASSES, share[name])))

order = sorted(share, key=lambda n: -share[n][0])          # most COPIED first
INK, INK2, AXIS = "#191919", "#666666", "#c2c2c2"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8,
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK,
})
fig, ax = plt.subplots(figsize=(3.5, 2.2))
y = np.arange(len(order))[::-1]
left = np.zeros(len(order))
for k, (cname, color) in enumerate(CLASSES):
    v = np.array([share[n][k] for n in order])
    ax.barh(y, v, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.0)
    for yi, li, vi in zip(y, left, v):              # label the wide segments only
        if vi >= 12:
            ax.text(li + vi / 2, yi, f"{vi:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if k != 3 else INK)
    left += v
ax.set_yticks(y)
ax.set_yticklabels(order)
ax.set_xlim(0, 100)
ax.set_xlabel("Macroblocks of a P-frame (%)")
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", length=3, width=0.6)
ax.legend(handles=[Patch(color=c, label=n) for n, c in CLASSES], loc="lower center",
          bbox_to_anchor=(0.45, 1.0), ncol=4, frameon=False, fontsize=7, handlelength=1.0,
          handletextpad=0.4, columnspacing=1.0, labelcolor=INK)
fig.tight_layout(pad=0.3)
fig.savefig(a.out)
fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=300)
print("wrote", a.out)
