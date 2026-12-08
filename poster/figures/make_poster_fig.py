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
from fig_common import ENCODERS, FORMS, LABELS, BLUE, ORANGE, PURPLE, ctl_tstar, geom, pct_range, plt  # noqa: E402

PT = 26  # type size at print size; the figure is placed at 100% on the poster
plt.rcParams.update({"font.family": "Open Sans", "mathtext.fontset": "custom", "mathtext.rm": "Open Sans",
                     "mathtext.it": "Open Sans:italic", "font.size": PT, "axes.labelsize": PT,
                     "xtick.labelsize": PT, "ytick.labelsize": PT, "legend.fontsize": PT, "axes.linewidth": 2,
                     "xtick.major.width": 2, "xtick.major.size": 10, "xtick.major.pad": 8})

STY = {"S_model": dict(color=BLUE, ls="-", lw=8), "shuffle": dict(color=ORANGE, ls="--", lw=5),
       "rot_tangent": dict(color=PURPLE, ls="-.", lw=5), "rot_normal": dict(color="#808080", ls=":", lw=7)}
NAMES = {"S_model": "own bending", "shuffle": "distant anchor's", "rot_tangent": "rotated",
         "rot_normal": "random"}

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
fig, ax = plt.subplots(figsize=(52 / 2.54, 21.4 / 2.54), layout="constrained")
ax.axvspan(0.5, hi, color="#EAF2F9", zorder=0)  # the side where keeping beats removing
ax.axvspan(lo, 0.5, color="#F4F1EA", zorder=0)  # the side where removing beats keeping, a neutral sand
peak = {}
for f, _ in FORMS:
    a, b = rng[f]
    t = np.clip(np.concatenate(ts[f]), lo + 1e-9, hi - 1e-9)
    if f == "S_model":  # the main result, filled so it reads first
        ax.hist(t, bins=bins, density=True, histtype="stepfilled", color=BLUE, alpha=0.22, lw=0)
    h, _, _ = ax.hist(t, bins=bins, density=True, histtype="step", **STY[f])
    peak[f] = h.max()
ax.axvline(0.5, color="#444444", lw=2.5, ls=":")
ax.axvline(1.0, ymax=0.80, color="#444444", lw=2.5)  # stops below the arrow's label
ax.set_xlim(lo, hi)
# Say on the plot which side of the dotted line is which.
ax.annotate("", xy=(1.45, 0.93), xytext=(0.53, 0.93), xycoords=("data", "axes fraction"),
            arrowprops=dict(arrowstyle="-|>", lw=3, color="#1A1A1A", mutation_scale=30))
ax.text(0.53, 0.97, "keeping beats removing", transform=ax.get_xaxis_transform(), ha="left", va="bottom",
        fontweight="bold")
# What every percentage on the plot is.
ax.text(0.56, 0.905, "%: share of anchors with $t^*>$½ (tuned $\\alpha^*$)", transform=ax.get_xaxis_transform(),
        ha="left", va="top")
# The mirror image on the other side of the dotted line, where removing wins.
ax.annotate("", xy=(-0.45, 0.93), xytext=(0.47, 0.93), xycoords=("data", "axes fraction"),
            arrowprops=dict(arrowstyle="-|>", lw=3, color="#1A1A1A", mutation_scale=30))
ax.text(0.47, 0.97, "removing beats keeping", transform=ax.get_xaxis_transform(), ha="right", va="bottom",
        fontweight="bold")
ax.set_xticks([-1, 0, 0.5, 1, 2], ["−1", "0", "½", "1", "2"])
ax.set_xlabel("best scale $t^*$")
ax.set_ylabel("anchors")
ax.set_yticks([])
ax.spines[["left", "top", "right"]].set_visible(False)
ax.set_ylim(0, 1.2 * ax.get_ylim()[1])  # headroom for the arrow
# Each curve is named on the plot, with its share of anchors where keeping wins and what it shows.
P = peak["S_model"]
COL = {"S_model": BLUE, "shuffle": "#A86F00", "rot_tangent": "#A8457E", "rot_normal": "#5A5A5A"}
# The bending each curve's probe reads, in the poster's simplified notation <w_N, II(u,u)> (geom-control README:
# shuffle = II of a non-overlapping anchor; rot_tangent = the chart rotated; rot_normal = a random normal direction).
NOTE = {"S_model": r"$\langle w_N,\mathrm{II}(u,u)\rangle$", "shuffle": r"$\langle w_N,\mathrm{II}_{\mathrm{far}}(u,u)\rangle$",
        "rot_tangent": r"$\langle w_N,\mathrm{II}(Ru,Ru)\rangle$", "rot_normal": r"$\langle v,\mathrm{II}(u,u)\rangle$"}
for f, x, y, ha in (("S_model", 1.75, 1.00, "left"), ("shuffle", 1.72, 0.78, "left"),
                    ("rot_tangent", -0.80, 1.00, "left"), ("rot_normal", -0.80, 0.78, "left")):
    a, b = rng[f]
    ax.text(x, y * P, f"{NAMES[f]}: {a}–{b}%", color=COL[f], fontweight="bold", ha=ha, va="bottom")
    # A short line in the curve's own style sits before its name, so name and curve match at a glance.
    ax.plot([x - 0.17, x - 0.03], [y * P + 0.035 * P] * 2, clip_on=False, solid_capstyle="butt",
            **{**STY[f], "lw": min(STY[f]["lw"], 6)})
    if NOTE[f]:
        ax.text(x, y * P, NOTE[f], color=COL[f], ha=ha, va="top")
fig.savefig(HERE / "poster_fig1.pdf", facecolor="none")  # the poster panel shows through the margins
print("wrote poster_fig1.pdf", rng)
