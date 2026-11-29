"""
plot_fig6.py - Figure 6 of the paper: error of a moved token, layer by layer.

Reads the screen output of move_probe.py (part 1, controlled shifts of the whole frame) and
plots the unexplained variance of the guess at every level (x0 = patch embedding, L1..L12):
  whole-patch shift 16 px, "move"       -> the moved token is a good guess
  half-patch shift 8 px,   "move"       -> wrong already at the patch embedding (a splice)
  half-patch shift 8 px,   "stay"       -> keeping the old token in place is worse still

  python scripts/plot_fig6.py probe_hall.txt [fig6_probe.pdf]
"""
import os
import re
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

if len(sys.argv) < 2:
    sys.exit(__doc__)
src = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "fig6_probe.pdf"

# parse part 1: a group line starts at column 0, its strategy lines follow, indented
rows, group, levels = {}, None, None
for ln in open(src, encoding="utf-8", errors="ignore"):
    if ln.startswith("=== PART 2"):
        break
    if ln.startswith("group"):
        levels = ln.split()[2:-1]                    # x0 L1 L2 L3 L4 L6 L8 L10 L12
        continue
    m = re.match(r"^(global|local) (\d+),(\d+) \(\d+/fr\)\s+(\S+)\s+(.*)$", ln)
    if m:
        group = f"{m.group(1)} {m.group(2)},{m.group(3)}"
        strat, nums = m.group(4), m.group(5)
    else:
        m = re.match(r"^\s+(stay|move|move\+dx0|stay\+dx0)\s+(.*)$", ln)
        if not (m and group):
            continue
        strat, nums = m.group(1), m.group(2)
    rows[(group, strat)] = [float(v) for v in nums.split()][:-1]   # drop the L1-12 mean

SERIES = [  # (group, strategy, legend, color, line style, marker) - colors as in Figs. 4-5
    ("global 16,0", "move", "Whole-patch shift (16 px), move", "#257de0", "-",  "o"),
    ("global 8,0",  "move", "Half-patch shift (8 px), move",   "#f47230", "-",  "s"),
    ("global 8,0",  "stay", "Half-patch shift (8 px), stay",   "#00b894", "--", "^"),
]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8,
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
})
fig, ax = plt.subplots(figsize=(3.5, 2.4))
x = list(range(len(levels)))
handles = []
for g, s, name, c, ls, mk in SERIES:
    y = rows[(g, s)]
    ax.plot(x, y, color=c, ls=ls, lw=1.5, marker=mk, ms=5, mec="white", mew=0.8)
    handles.append(Line2D([], [], color=c, ls=ls, lw=1.5, marker=mk, ms=5, mec="white",
                          mew=0.8, label=name))
ax.set_xticks(x)
ax.set_xticklabels(levels)
ax.set_xlabel("Patch embedding (x0) and encoder layers")
ax.set_ylabel("Unexplained variance (%)")
ax.set_ylim(0, 110)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.tick_params(length=3, width=0.6)
ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=7, labelcolor=INK,
          handletextpad=0.4, borderaxespad=0.2)
fig.tight_layout(pad=0.3)
fig.savefig(out)
fig.savefig(os.path.splitext(out)[0] + ".png", dpi=300)
print("wrote", out)
