"""The chart in the poster's "Beyond galaxies" box: held-out local R^2 gain of the bend correction per label,
QM9 molecules (MoLFormer-XL) beside ViT-B galaxies on the same scale.

    uv run python poster/figures/make_poster_fig_qm9.py   # writes poster/figures/poster_fig_qm9.pdf

Values come from the committed records through curvature-experiment/results/qm9-local-probes/compare.py
(load and load_vitb), the loaders paper/ledger/g_qm9.py uses for the paper's Appendix D: `bend_gain` is
targets.label.tuned.gain.bend.total (tuned probe, d = 16, 512 anchors). The checks below hold them to the
ranges main.tex prints.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "paper/ledger"))

from _lib import CE, load_module  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

cmp = load_module(CE / "qm9-local-probes" / "compare.py", "compare")
q, v = cmp.load(CE / "qm9-local-probes" / "records", cmp.QM9_STEM), cmp.load_vitb()

QN = {"mu": "dipole moment", "alpha": "polarisability", "gap": "HOMO–LUMO gap", "cv": "heat capacity"}
VN = {"smooth_fraction": "smooth fraction", "mag_r": "r-band magnitude", "photo_z": "redshift",
      "stellar_mass": "stellar mass"}
qg = {k: q[k]["bend_gain"] for k in QN}
vg = {k: v[k]["bend_gain"] for k in VN}
# main.tex prints 0.044--0.049 (QM9) and 0.0059--0.0095 (ViT-B).
assert (round(min(qg.values()), 3), round(max(qg.values()), 3)) == (0.044, 0.049), qg
assert (round(min(vg.values()), 4), round(max(vg.values()), 4)) == (0.0059, 0.0095), vg

PT = 21  # type size at print size; the chart is placed at 100% on the poster
BLUE, GREY, INK, SOFT = "#0072B2", "#9A9A9A", "#1A1A1A", "#4D4D4D"
plt.rcParams.update({"font.family": "Open Sans", "font.size": PT, "mathtext.fontset": "custom",
                     "mathtext.rm": "Open Sans", "mathtext.it": "Open Sans:italic", "axes.linewidth": 2})

fig, axs = plt.subplots(1, 2, figsize=(26.8 / 2.54, 6.6 / 2.54), layout="constrained", sharex=True)
for ax, names, vals, col, tcol, title, fmt in ((axs[0], QN, qg, BLUE, BLUE, "molecules (QM9)", "{:.3f}"),
                                               (axs[1], VN, vg, GREY, SOFT, "galaxies (ViT-B)", "{:.4f}")):
    keys = list(names)
    ys = list(range(len(keys)))[::-1]
    ax.barh(ys, [vals[k] for k in keys], height=0.7, color=col)
    for y, k in zip(ys, keys):
        ax.text(vals[k] + 0.0008, y, fmt.format(vals[k]), va="center", ha="left", color=INK, fontsize=PT - 2,
                fontweight="bold")
    ax.set_yticks(ys, [names[k] for k in keys])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, pad=8, labelsize=PT, labelcolor=tcol)
    ax.set_title(title, color=tcol, fontsize=PT, fontweight="bold", loc="left", pad=6)
    ax.set_ylim(-0.5, len(keys) - 0.5)
axs[0].set_xlim(0, 0.072)  # room for the value labels inside each panel
fig.get_layout_engine().set(wspace=0.2)  # a clear gap between the two panels
fig.supxlabel("held-out local $R^2$ gain from the bend correction (same scale in both)", color=SOFT, fontsize=PT - 2)
fig.savefig(HERE / "poster_fig_qm9.pdf")
print("wrote poster_fig_qm9.pdf", {k: round(x, 6) for k, x in {**qg, **vg}.items()})
