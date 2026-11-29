"""
plot_fig4.py - Figure 4 of the paper: mean AP over the six videos against the mean MACs saved.

Markers: one setting used for all six videos (the rows printed by results_summary.py).
Lines:   the upper envelope of each method (settings mixed frame by frame), the same
         hull() that results_summary.py uses for its "equal mean saving" table.
The numbers come from results_summary.py, so the figure and the tables always agree.

  python3 scripts/plot_fig4.py [out.pdf]        (default: fig4_ap_vs_saving.pdf)
"""
import contextlib, io, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):      # results_summary prints its tables
    import results_summary as rs

out = sys.argv[1] if len(sys.argv) > 1 else "fig4_ap_vs_saving.pdf"

# method in results_summary -> legend name, color, line style, marker
METHODS = [
    ("codec",                        "Codec skip",                "#257de0", "-",  "o"),
    ("two-level",                    "Codec skip + token reuse A", "#f47230", "-",  "s"),
    ("blind (same rate everywhere)", "Uniform skip",              "#00b894", "--", "^"),
]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8,
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],   # Arial on Windows
    "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType, no Type 3 (Elsevier)
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
})
fig, ax = plt.subplots(figsize=(3.5, 2.55))
handles = []

for key, name, color, ls, mk in METHODS:
    h = rs.hull(rs.summ[key], 2)                       # [(saved, AP), ...] incl. dense
    ax.plot(*zip(*h), color=color, ls=ls, lw=1.5, zorder=2)
    s = [p[0] for p in rs.summ[key]]
    a = [p[2] for p in rs.summ[key]]
    ax.plot(s, a, ls="none", marker=mk, ms=5, color=color, mec="white", mew=0.8, zorder=3)
    handles.append(Line2D([], [], color=color, ls=ls, lw=1.5, marker=mk, ms=5,
                          mec="white", mew=0.8, label=name))

# token reuse A alone: one setting only (B0/B1 are not in the paper), so a marker, no line
sA, _, aA = rs.summ["token only"][0]
ax.plot([sA], [aA], ls="none", marker="P", ms=7, color="#f2a600", mec="white", mew=0.5, zorder=4)
handles.append(Line2D([], [], ls="none", marker="P", ms=7, color="#f2a600", mec="white",
                      mew=0.5, label="Token reuse A (one setting)"))

ax.plot([0], [1.0], ls="none", marker="D", ms=4.5, color=INK, mec="white", mew=0.8, zorder=4)
ax.annotate("Dense", (0, 1.0), xytext=(-3, 5), textcoords="offset points", color=INK2,
            fontsize=7, ha="left", va="bottom")

# the comparison the text quotes: 40 % saved, best codec-guided method vs uniform skipping
x0 = 40
yc = max(float(np.interp(x0, *zip(*rs.hull(rs.summ[k], 2)))) for k in ("codec", "two-level"))
yu = float(np.interp(x0, *zip(*rs.hull(rs.summ["blind (same rate everywhere)"], 2))))
ax.plot([x0, x0], [yu, yc], color=INK2, lw=0.8, ls=":", zorder=1)
ax.annotate(f"{yc:.3f}", (x0, yc), xytext=(4, 6), textcoords="offset points",
            ha="left", va="bottom", color=INK, fontsize=7)
ax.annotate(f"{yu:.3f}", (x0, yu), xytext=(4, -3), textcoords="offset points",
            ha="left", va="top", color=INK, fontsize=7)

ax.set_xlim(-2, 85)
ax.set_ylim(0.65, 1.035)
ax.set_xlabel("Mean MACs saved (%)")
ax.set_ylabel("Mean AP (vs. dense model)")
ax.set_xticks(range(0, 81, 20))
ax.set_yticks([0.7, 0.8, 0.9, 1.0])
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.tick_params(length=3, width=0.6)
ax.legend(handles=handles, loc="lower left", frameon=False, handletextpad=0.4, borderaxespad=0.3,
                labelcolor=INK)
fig.tight_layout(pad=0.3)
fig.savefig(out)
fig.savefig(os.path.splitext(out)[0] + ".png", dpi=300)
print("wrote", out)
