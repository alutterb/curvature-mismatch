"""The paper's Figure 1 redrawn at poster size, with plain-word labels.

    uv run python poster/figures/make_poster_fig.py   # writes poster/figures/poster_fig1.pdf

Same data, same loaders and the same checks as paper/latex/figures/make_fig_tstar_by_bending.py: the best scale t*
of each of the four bendings, fitted w_S held fixed, tuned probe, five encoders at d = 16, four labels, 512 anchors.
Only the size, type and wording change.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "paper/latex/figures"))

import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from fig_common import ENCODERS, FORMS, LABELS, BLUE, ORANGE, PURPLE, ctl_tstar, geom, pct_range, plt  # noqa: E402

PT = 26  # type size at print size; the figure is placed at 100% on the poster
plt.rcParams.update({"font.family": "Open Sans", "mathtext.fontset": "custom", "mathtext.rm": "Open Sans",
                     "mathtext.it": "Open Sans:italic", "font.size": PT, "axes.labelsize": PT,
                     "xtick.labelsize": PT, "ytick.labelsize": PT, "legend.fontsize": PT, "axes.linewidth": 2,
                     "xtick.major.width": 2, "xtick.major.size": 10, "xtick.major.pad": 8})

STY = {"S_model": dict(color=BLUE, ls="-", lw=8), "shuffle": dict(color=ORANGE, ls="--", lw=5),
       "rot_tangent": dict(color=PURPLE, ls="-.", lw=5), "rot_normal": dict(color="#808080", ls=":", lw=7)}
NAMES = {"S_model": "own bending", "shuffle": "a distant anchor's bending", "rot_tangent": "own bending, directions rotated",
         "rot_normal": "random direction"}

ts, helps = {f: [] for f, _ in FORMS}, {f: [] for f, _ in FORMS}
for enc in ENCODERS:
    z, rows = geom("alphastar", enc)
    for lab in LABELS:
        for f, _ in FORMS:
            t = ctl_tstar(z, lab, f)
            t = t[np.isfinite(t)]
            rec = rows[lab]["variants"][f]
            assert abs(np.mean(t > 0.5) - rec["help"]) < 1e-12 and abs(np.median(t) - rec["t_star_p50"]) < 1e-9
            ts[f].append(t)
            helps[f].append(np.mean(t > 0.5))
rng = {f: pct_range(helps[f]) for f, _ in FORMS}
# The ranges printed in the paper's Figure 1 legend.
assert rng == {"S_model": (93, 99), "shuffle": (28, 69), "rot_tangent": (3, 9), "rot_normal": (4, 13)}, rng

# The paper's figure spans -1.5 to 3.5; the poster trims the flat tails to -1 to 2.5 (under 1% of anchors per
# bending lie outside), piled into the end bins as in the paper. Same bin width, 0.1.
lo, hi = -1.0, 2.5
bins = np.linspace(lo, hi, 36)
fig, ax = plt.subplots(figsize=(52 / 2.54, 17 / 2.54), layout="constrained")
ax.axvspan(0.5, hi, color="#EAF2F9", zorder=0)  # the side where keeping beats removing
ax.axvspan(lo, 0.5, color="#F4F1EA", zorder=0)  # the side where removing beats keeping, a neutral sand
handles = []
for f, _ in FORMS:
    a, b = rng[f]
    t = np.clip(np.concatenate(ts[f]), lo + 1e-9, hi - 1e-9)
    if f == "S_model":  # the main result, filled so it reads first
        ax.hist(t, bins=bins, density=True, histtype="stepfilled", color=BLUE, alpha=0.22, lw=0)
    ax.hist(t, bins=bins, density=True, histtype="step", **STY[f])
    handles.append(Line2D([], [], **STY[f], label=f"{NAMES[f]}: {a}–{b}%"))
ax.axvline(0.5, color="#444444", lw=2.5, ls=":")
ax.axvline(1.0, ymax=0.86, color="#444444", lw=2.5)  # stops below the arrow's label
ax.set_xlim(lo, hi)
# Say on the plot which side of the dotted line is which.
ax.annotate("", xy=(1.45, 0.93), xytext=(0.53, 0.93), xycoords=("data", "axes fraction"),
            arrowprops=dict(arrowstyle="-|>", lw=3, color="#1A1A1A", mutation_scale=30))
ax.text(0.53, 0.97, "keeping beats removing", transform=ax.get_xaxis_transform(), ha="left", va="bottom",
        fontweight="bold")
# The mirror image on the other side of the dotted line, where removing wins.
ax.annotate("", xy=(-0.45, 0.93), xytext=(0.47, 0.93), xycoords=("data", "axes fraction"),
            arrowprops=dict(arrowstyle="-|>", lw=3, color="#1A1A1A", mutation_scale=30))
ax.text(0.47, 0.97, "removing beats keeping", transform=ax.get_xaxis_transform(), ha="right", va="bottom",
        fontweight="bold")
ax.set_xticks([-1, 0, 0.5, 1, 2], ["−1", "0", "½", "1", "2"])
ax.set_xlabel("best scale $t^*$ of the bend   ($t=0$ removes it, $t=1$ keeps it)")
ax.set_ylabel("density of anchors")
ax.set_yticks([])
ax.spines[["left", "top", "right"]].set_visible(False)
ax.set_ylim(0, 1.2 * ax.get_ylim()[1])  # headroom for the arrow
fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False, handlelength=2.2, labelspacing=0.3, columnspacing=2.5,
           title="share of anchors where keeping the bend lowers local error", title_fontsize=PT)
fig.savefig(HERE / "poster_fig1.pdf")
print("wrote poster_fig1.pdf", rng)
