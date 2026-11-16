"""Figures of the local-probe stage, from records/. No value typed by hand.

- gains.png: each refit's held-out gain over the optimal probe (with its local level), for each label and for its
  eight linear twins pooled, split into its curved and off-chart parts; tuned penalty.
- capture_by_band.png: stage R1's capture by band of decoder bending for the optimal probe and each refit; tuned
  penalty, label against twin.
- owner_test.png: the owner's test, each association's partial Spearman for the label against the range of its twins.

    python curvature-experiment/results/local-probes/make_figures.py [records directory] [output directory]
"""

import json
import sys
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


HERE = Path(__file__).resolve().parent
REFITS = ("bend", "sheet", "quad")
NAMES = {"optimal": "optimal probe", "bend": "bend refit (linear)", "sheet": "sheet refit", "quad": "ceiling (chart quadratic)"}
COLOURS = {"optimal": "#6b6b6b", "bend": "#2a78d6", "sheet": "#eb6834", "quad": "#1baf7a"}  # reference palette, slots 1-3
STYLE = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white",
         "axes.grid": True, "grid.color": "0.92", "grid.linewidth": 0.6}  # fmt: skip


def label_rows(records: Path):
    rows = [json.loads(line) for line in (records / "local_probes_vit_base_d16.jsonl").read_text().splitlines()]
    return [r for r in rows if r["row"] == "label"]


def gains(records: Path, out: Path) -> None:
    rows = label_rows(records)
    fig, axes = plt.subplots(1, len(rows), figsize=(7.2, 3.0), sharey=True)
    for ax, row in zip(np.atleast_1d(axes), rows):
        lab = row["targets"]["label"]["tuned"]["gain"]
        x = np.arange(len(REFITS))
        curved = [lab[r]["curved"]["value"] for r in REFITS]
        off = [lab[r]["off_chart"]["value"] for r in REFITS]
        for i, r in enumerate(REFITS):
            ax.bar(x[i], curved[i], width=0.55, color=COLOURS[r], edgecolor="white", linewidth=1)
            ax.bar(x[i], off[i], width=0.55, bottom=max(curved[i], 0) if off[i] >= 0 else min(curved[i], 0), color=COLOURS[r],
                   alpha=0.4, hatch="////", edgecolor="white", linewidth=1)  # fmt: skip
            total = lab[r]["total"]
            ax.errorbar(x[i] + 0.36, total["value"], yerr=[[total["value"] - total["lo"]], [total["hi"] - total["value"]]],
                        fmt="o", color="#0b0b0b", markersize=3, linewidth=0.8)  # fmt: skip
            ax.plot(x[i] + 0.36, row["label_minus_twin"][r]["twin"], marker="s", markerfacecolor="white",
                    markeredgecolor="#0b0b0b", markersize=4, linestyle="none")  # fmt: skip
        ax.axhline(0.0, color="0.4", linewidth=0.6)
        ax.set_xticks(x, ["bend", "sheet", "ceiling"])
        ax.set_title(row["label"])
    np.atleast_1d(axes)[0].set_ylabel("held-out gain in local R² over level")
    handles = [plt.Rectangle((0, 0), 1, 1, color="0.5"), plt.Rectangle((0, 0), 1, 1, color="0.5", alpha=0.4, hatch="////"),
               plt.Line2D([], [], marker="o", color="#0b0b0b", linestyle="none", markersize=3),
               plt.Line2D([], [], marker="s", markerfacecolor="white", markeredgecolor="#0b0b0b", linestyle="none", markersize=4)]  # fmt: skip
    fig.legend(handles, ["curved part", "off-chart part", "label, total, 95% interval", "linear twins, total"],
               loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))  # fmt: skip
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out / "gains.png", dpi=200)
    plt.close(fig)


def capture_by_band(records: Path, out: Path) -> None:
    rows = label_rows(records)
    fig, axes = plt.subplots(1, len(rows), figsize=(7.2, 3.4), sharey=True)
    for ax, row in zip(np.atleast_1d(axes), rows):
        bands = row["views"][:-3]
        x = np.arange(len(bands))
        for arm in ("optimal", "bend", "sheet", "quad"):
            lab = [row["targets"]["label"]["tuned"]["capture"][arm][i]["value"] for i in range(len(bands))]
            ax.plot(x, lab, marker="o", markersize=3, linewidth=1.5, color=COLOURS[arm], label=NAMES[arm])
        twin = [row["targets"]["linear_part"]["tuned"]["capture"]["optimal"][i]["value"] for i in range(len(bands))]
        ax.plot(x, twin, linestyle="--", linewidth=1, color="0.55", label="optimal probe, label's linear part")
        ax.axhline(1.0, color="0.4", linewidth=0.6)
        ax.set_xticks(x, bands, rotation=60)
        ax.set_title(row["label"])
    np.atleast_1d(axes)[0].set_ylabel("capture of the label's curvature")
    np.atleast_1d(axes)[0].set_xlabel("band of decoder bending (pattern ranks)")
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(out / "capture_by_band.png", dpi=200)
    plt.close(fig)


def owner_test(records: Path, out: Path) -> None:
    path = records / "local_probes_owner_test_vit_base_d16.jsonl"
    if not path.exists():
        return
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    labels = [r for r in rows if r.get("row") == "label"]
    keys = list(labels[0]["associations"])
    fig, axes = plt.subplots(1, len(labels), figsize=(7.2, 0.24 * len(keys) + 1.2), sharey=True, sharex=True)
    y = -np.arange(len(keys), dtype=float)
    for ax, row in zip(np.atleast_1d(axes), labels):
        for yi, k in zip(y, keys):
            a = row["associations"][k]
            ax.plot(a["twin_range"], [yi, yi], color="0.75", linewidth=4, solid_capstyle="butt")
            ax.errorbar(a["partial"], yi, xerr=[[a["partial"] - a["interval"][0]], [a["interval"][1] - a["partial"]]], fmt="o",
                        color="#2a78d6", markersize=3, linewidth=0.8)  # fmt: skip
        ax.axvline(0.0, color="0.4", linewidth=0.6)
        ax.set_title(row["label"])
    np.atleast_1d(axes)[0].set_yticks(y, [k.replace("quad", "ceiling").replace("_", " ").replace(":", ": ") for k in keys])
    fig.supxlabel("partial Spearman under the paper's controls: label with 95% interval (blue), the eight twins' range (grey)",
                  fontsize=7)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "owner_test.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    records = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "records"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update(STYLE)
    gains(records, out)
    capture_by_band(records, out)
    owner_test(records, out)
