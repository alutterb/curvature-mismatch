"""figures/qm9_vs_vitb.png: per label, ViT-B's four galaxy labels beside QM9's four, (a) what each curvature-only
refit gains in held-out local R² over the tuned probe, (b) how much of a neighbourhood's held-out variance the tuned
probe leaves unread as chart curvature. From the records alone (compare.py); the values are in TABLE.md.

    python curvature-experiment/results/qm9-local-probes/make_figures.py [records directory] [output directory]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare  # noqa: E402

STYLE = {"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "#fcfcfb",
         "axes.facecolor": "#fcfcfb", "axes.edgecolor": "#8a8a85", "axes.grid": True, "grid.color": "#e4e3df",
         "grid.linewidth": 0.6, "axes.axisbelow": True}  # fmt: skip
REFITS = (("ceiling_gain", "ceiling (any chart quadratic)", "#2a78d6"),
          ("sheet_gain", "sheet refit (decoder heights)", "#eb6834"),
          ("bend_gain", "bend refit (linear, along the normal directions)", "#1baf7a"))  # fmt: skip
INK = "#3d3d3a"


def qm9_vs_vitb(records: Path, out: Path) -> Path:
    vitb, qm9 = compare.load_vitb(), compare.load(records, compare.QM9_STEM)
    names = [*vitb, *qm9]
    rows = [*vitb.values(), *qm9.values()]
    x = np.arange(len(names)) + np.repeat([0.0, 0.6], [len(vitb), len(qm9)])  # a gap between the two datasets
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.6, 1]})
    width = 0.26
    for j, (key, label, color) in enumerate(REFITS):
        a.bar(x + (j - 1) * width, [r[key] for r in rows], width - 0.03, color=color, label=label)
    a.set_ylabel("gain in held-out local R²")
    a.set_title("(a) what a curvature-only refit buys, tuned penalty", loc="left")
    b.bar(x, [r["unread"] for r in rows], 0.6, color="#5f5e5a")
    b.set_ylabel("share of held-out variance")
    b.set_title("(b) chart curvature left unread", loc="left")
    for ax in (a, b):
        ax.set_xticks(x, [n.replace("_", " ") for n in names], rotation=40, ha="right")
        ax.grid(axis="x", visible=False)
        top = ax.get_ylim()[1] * 1.12
        ax.set_ylim(0, top)
        for x0, x1, tag in ((x[0], x[len(vitb) - 1], "galaxies, ViT-B"), (x[len(vitb)], x[-1], "QM9, MoLFormer-XL")):
            ax.text((x0 + x1) / 2, top * 0.98, tag, ha="center", va="top", color=INK, fontsize=7)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "qm9_vs_vitb.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


if __name__ == "__main__":
    records = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "records"
    with plt.rc_context(STYLE):
        print(qm9_vs_vitb(records, Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "figures"))
