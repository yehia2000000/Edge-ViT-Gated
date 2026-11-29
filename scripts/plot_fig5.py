"""
plot_fig5.py - Figure 5 of the paper: what ONE setting does on each video.

Top:    MACs saved on each video (bars start at zero).
Bottom: AP on each video (dots, so the axis does not have to start at zero).
Three methods, one setting each for all six videos (the rows of Table 6):
codec skip R=1 tau=0.10, the same + token reuse A, uniform skip 1 of 2.
The numbers come from results_summary.py, so the figure and the tables always agree.

  python3 scripts/plot_fig5.py [out.pdf]        (default: fig5_per_clip.pdf)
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

out = sys.argv[1] if len(sys.argv) > 1 else "fig5_per_clip.pdf"

# (family, setting) in results_summary -> legend name, color, marker (same colors as Fig. 4)
METHODS = [
    (("codec", "R1 t.10"),                         "Codec skip",                 "#257de0", "o"),
    (("two-level", "R1 t.10 +A"),                  "Codec skip + token reuse A", "#f47230", "s"),
    (("blind (same rate everywhere)", "1 of 2"),   "Uniform skip 1 of 2",        "#00b894", "^"),
]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# videos from the most static to the most moving (order of the codec saving)
codec = rs.S["codec"]["R1 t.10"]
order = sorted(range(len(rs.V)), key=lambda i: -codec[i][0])
names = [rs.V[i] for i in order]

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8,
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],   # Arial on Windows
    "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType, no Type 3 (Elsevier)
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK2,
})
fig, (top, bot) = plt.subplots(2, 1, figsize=(3.5, 3.7), sharex=True,
                               gridspec_kw={"height_ratios": [1.25, 1], "hspace": 0.12})
x = np.arange(len(names))
w = 0.26                                            # bar width; 3 bars + gaps per video

for k, ((fam, key), name, color, mk) in enumerate(METHODS):
    rows = [rs.S[fam][key][i] for i in order]
    saved = [r[0] for r in rows]
    ap = [r[2] for r in rows]
    off = (k - 1) * (w + 0.02)                      # small surface gap between bars
    top.bar(x + off, saved, width=w, color=color, edgecolor="none", zorder=2)
    bot.plot(x + off, ap, ls="none", marker=mk, ms=5, color=color, mec="white", mew=0.8,
             zorder=3)
    if k == 0:                                      # the values the text quotes
        for xi, v in zip(x + off, saved):
            top.annotate(f"{v:.0f}" if v >= 10 or v == 0 else f"{v:.1f}", (xi, v),
                         xytext=(0, 2), textcoords="offset points", ha="center",
                         va="bottom", fontsize=6.5, color=INK)

top.set_ylim(0, 105)
top.set_yticks([0, 25, 50, 75, 100])
top.set_ylabel("MACs saved (%)")
bot.set_ylim(0.6, 1.02)
bot.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
bot.set_ylabel("AP (vs. dense)")
bot.set_xticks(x)
bot.set_xticklabels(names, fontsize=7)
for ax in (top, bot):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=3, width=0.6)
bot.tick_params(axis="x", length=0)

# one legend for both panels: bar color (top) and marker (bottom) of each method
handles = [Line2D([], [], ls="none", marker=mk, ms=5, color=c, mec="white", mew=0.8,
                  label=n) for (_, n, c, mk) in METHODS]
bot.legend(handles=handles, loc="lower left", frameon=False, fontsize=7,
           handletextpad=0.3, borderaxespad=0.2, labelcolor=INK)
fig.subplots_adjust(left=0.15, right=0.99, top=0.98, bottom=0.08)
fig.savefig(out)
fig.savefig(os.path.splitext(out)[0] + ".png", dpi=300)
print("wrote", out)
