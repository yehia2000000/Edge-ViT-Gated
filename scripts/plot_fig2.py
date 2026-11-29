"""
plot_fig2.py - Figure 2 of the paper: the gating decisions, per frame and per token.

Runs the host-side gating of Algorithm 1 on the metadata of one clip (no model, no pixels),
with the same rules and arithmetic as the two-level loop of policy_eval.py:
  real change  C_k : macroblock INTRA, missing, or mean |residual| > R          (Eq. 2)
  U = union of C since the last computed frame; skip the P-frame if |U|/396 <= tau  (Eq. 3)
  on a computed P-frame, reuse macroblock m if it was COPIED (cbp = 0, mv = 0) in every
  frame since the last computed frame and its age < max-age                    (policy A)
  an I-frame is computed densely and resets U, the COPIED union and every age.
The simulation always starts at frame 0; only the window [start, start + count) is drawn.

Top:    |U_k| / 396 for every frame of the window, with the line tau (the skip rule).
Bottom: the 22 x 18 patch tokens of each frame: reused (blue) or computed (orange);
        a skipped frame computes nothing (gray).

  python scripts/plot_fig2.py mb_info_hall.txt [fig2_gating.pdf]
         [--R 1] [--tau 0.10] [--max-age 3] [--start auto] [--count 8] [--frames 60]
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

ap = argparse.ArgumentParser()
ap.add_argument("mb_info")
ap.add_argument("out", nargs="?", default="fig2_gating.pdf")
ap.add_argument("--R", type=float, default=1.0)
ap.add_argument("--tau", type=float, default=0.10)
ap.add_argument("--max-age", type=int, default=3)
ap.add_argument("--frames", type=int, default=60, help="frames simulated (as in policy_eval.py)")
ap.add_argument("--start", default="auto", help="first frame drawn, or 'auto'")
ap.add_argument("--count", type=int, default=8, help="frames drawn")
a = ap.parse_args()

N = E.NUM_IMAGE_PATCHES
frames = E.parse_mb_info(a.mb_info)[:a.frames]

# ---- the gating (Algorithm 1) --------------------------------------------------------------
union = np.zeros(N, bool)        # U: really changed since the last computed frame
union_tok = np.zeros(N, bool)    # not COPIED in some frame since the last computed frame
age = np.zeros(N, int)
rec = []                         # per frame: kind, |U|/396, reused mask
for k, f in enumerate(frames):
    if k == 0 or f["is_intra"]:
        union[:] = False; union_tok[:] = False; age[:] = 0
        rec.append(("I", None, np.zeros(N, bool)))
        continue
    real_change = (~f["seen"]) | f["intra"] | (f["rmean"] > a.R)
    not_copied = (~f["seen"]) | f["intra"] | (f["cbp"] != 0) | (np.abs(f["mv"]).max(1) > 0)
    union |= real_change
    union_tok |= not_copied
    frac = union.mean()
    if frac <= a.tau:
        rec.append(("skip", frac, np.zeros(N, bool)))
        continue
    ru = ~union_tok
    if a.max_age > 0:
        ru &= age < a.max_age
    age[ru] += 1
    age[~ru] = 0
    union[:] = False; union_tok[:] = False
    rec.append(("comp", frac, ru.copy()))

print(f"{a.mb_info}: R = {a.R:g}, tau = {a.tau:g}, max-age = {a.max_age}, {len(rec)} frames")
print(" frame  kind  |U|/396  reused")
for k, (kind, frac, ru) in enumerate(rec):
    fr = "   -   " if frac is None else f"{100 * frac:6.1f} %"
    print(f" {k:5d}  {kind:4s}  {fr}  {int(ru.sum()):4d}")
nP = sum(kind != "I" for kind, _, _ in rec)
nskip = sum(kind == "skip" for kind, _, _ in rec)
reuse_c = [int(ru.sum()) for kind, _, ru in rec if kind == "comp"]
print(f"P-frames {nP}, skipped {nskip} ({100 * nskip / max(nP, 1):.1f} %), "
      f"mean reused per computed P-frame {np.mean(reuse_c) if reuse_c else 0:.1f} of {N}")

# ---- the window drawn -----------------------------------------------------------------------
C = min(a.count, len(rec))
if a.start == "auto":
    # first window that starts at an I-frame and shows at least one skipped and two computed
    # P-frames; otherwise the window with the most skipped frames
    def score(s):
        kinds = [r[0] for r in rec[s:s + C]]
        return (kinds.count("skip") >= 1 and kinds.count("comp") >= 2, rec[s][0] == "I",
                kinds.count("skip"))
    cands = range(0, len(rec) - C + 1)
    best = max(cands, key=lambda s: (score(s)[0] and score(s)[1], score(s)[0], score(s)[2], -s))
    start = best
else:
    start = int(a.start)
win = rec[start:start + C]
print(f"window drawn: frames {start} to {start + C - 1}")

# ---- the figure -----------------------------------------------------------------------------
BLUE, ORANGE = "#257de0", "#f47230"            # same colors as Figs. 1 and 4-6
INK, INK2, GRID, AXIS, SKIP, IFR = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#e2e2e2", "#8a8a8a"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8,
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
})
W_IN, L_IN, R_IN = 7.0, 0.55, 0.50            # figure width and side margins (inches)
ax_w = W_IN - L_IN - R_IN
col = ax_w / C                                 # inches per frame
mw = 0.88                                      # map width in x units (one frame = 1 unit)
mh_in = mw * col * E.GRID_H / E.GRID_W         # map height in inches (square tokens)
TOP_IN, MAP_IN, LEG_IN, TXT_IN, BOT_IN = 1.05, mh_in, 0.28, 0.30, 0.05
H_IN = LEG_IN + TOP_IN + 0.12 + MAP_IN + TXT_IN + BOT_IN
fig = plt.figure(figsize=(W_IN, H_IN))
fx = lambda inch: inch / W_IN
fy = lambda inch: inch / H_IN
ax_top = fig.add_axes([fx(L_IN), fy(BOT_IN + TXT_IN + MAP_IN + 0.12), fx(ax_w), fy(TOP_IN)])
ax_map = fig.add_axes([fx(L_IN), fy(BOT_IN + TXT_IN), fx(ax_w), fy(MAP_IN)], sharex=ax_top)

# top: |U_k| / 396 and the skip line
ymax = max([100 * r[1] for r in win if r[1] is not None] + [100 * a.tau]) * 1.25
for i, (kind, frac, _) in enumerate(win):
    if kind == "I":
        ax_top.text(i, 0.04 * ymax, "I-frame\n(dense)", ha="center", va="bottom", fontsize=7,
                    color=INK2)
        continue
    c = ORANGE if kind == "comp" else SKIP
    ax_top.bar(i, 100 * frac, width=0.5, color=c, edgecolor="none", zorder=2)
    ax_top.text(i, 100 * frac + 0.02 * ymax, f"{100 * frac:.1f}", ha="center", va="bottom",
                fontsize=7, color=INK, zorder=4,          # white box: readable over the tau line
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
ax_top.axhline(100 * a.tau, color=INK2, lw=0.9, ls="--", zorder=3)
ax_top.text(C - 0.45, 100 * a.tau, f"$\\tau$ = {100 * a.tau:g} %", ha="left", va="center",
            fontsize=7, color=INK2, clip_on=False)
ax_top.set_ylim(0, ymax)
ax_top.set_xlim(-0.5, C - 0.5)
ax_top.set_ylabel("Really changed\nsince last computed (%)", fontsize=7)
ax_top.grid(axis="y", color=GRID, lw=0.6, zorder=0)
ax_top.set_axisbelow(True)
for side in ("top", "right", "bottom"):
    ax_top.spines[side].set_visible(False)
ax_top.tick_params(axis="x", length=0, labelbottom=False)
ax_top.tick_params(axis="y", length=3, width=0.6)

# bottom: token maps
cmap = matplotlib.colors.ListedColormap([ORANGE, BLUE])
for i, (kind, frac, ru) in enumerate(win):
    ext = (i - mw / 2, i + mw / 2, 0, 1)
    if kind == "skip":
        ax_map.imshow(np.zeros((E.GRID_H, E.GRID_W)), cmap=matplotlib.colors.ListedColormap([SKIP]),
                      extent=ext, aspect="auto", interpolation="nearest")
        ax_map.text(i, 0.5, "skipped:\nno token\ncomputed", ha="center", va="center", fontsize=6.5,
                    color=INK2)
        lab = "skipped"
    else:
        grid = ru.reshape(E.GRID_H, E.GRID_W).astype(int)
        ax_map.imshow(grid, cmap=cmap, vmin=0, vmax=1, extent=ext, aspect="auto",
                      interpolation="nearest")
        lab = "all computed" if kind == "I" else f"{int(ru.sum())} of {N} reused"
    ax_map.text(i, -0.08, f"frame {start + i}\n{lab}", ha="center", va="top", fontsize=7,
                color=INK)
ax_map.set_ylim(0, 1)
ax_map.axis("off")

fig.legend(handles=[Patch(color=ORANGE, label="computed (frame or token)"),
                    Patch(color=BLUE, label="reused token (exact copy)"),
                    Patch(color=SKIP, label="skipped frame")],
           loc="upper center", bbox_to_anchor=(0.5 + fx(L_IN) / 2, 1.0), ncol=3, frameon=False,
           fontsize=7, handlelength=1.0, handletextpad=0.4, columnspacing=1.4, labelcolor=INK)
fig.savefig(a.out)
fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=300)
print("wrote", a.out)
