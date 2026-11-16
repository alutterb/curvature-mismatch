"""Figures of stage R1 (real labels by band of decoder bending), from records/. Every plotted value is read from the
committed jsonl or computed from the committed per-anchor sums; nothing is typed by hand.

    python curvature-experiment/results/real-r1/make_figures.py [records directory] [figures directory]

Encoding. Points on a common scale, one position per band of decoder strength (strongest left). A filled circle is
the label, an open square its linear twin; colour repeats the marker and never carries meaning alone. Bars are the
2.5 to 97.5 percentiles of the 32-block bootstrap over the anchors. The dashed line marks the value a label reads
when its probe reproduces all of its curvature (1), or no difference (0).

Nothing is dropped silently. The vertical range of a panel is fixed in advance, so a bar that runs off it is cut at
the edge and a point beyond it is drawn as a triangle on the edge. A band whose denominator is not told from zero
(the lower bound of its interval is at or below zero, for the label or for its twin) cannot be read: it is drawn as
a grey cross on the bottom edge and no value is plotted for it.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_table import PENALTY_NAMES, energies  # noqa: E402


BLUE, VERMILLION, GREY, GREEN = "#0072B2", "#D55E00", "#666666", "#009E73"  # Okabe-Ito
STYLE = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white"}  # fmt: skip


def load(records):
    """The rows of the full-run record and its per-anchor sums."""
    path = sorted(p for p in Path(records).glob("real_r1_*.jsonl") if not p.stem.endswith("_gate"))[0]
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    env = next(r for r in rows if r.get("row") == "environment")
    npz = path.with_suffix(".npz")
    return env, rows, (np.load(npz) if npz.exists() else None)


def _bands(env):
    """Positions and tick labels of the bands (the views before strong, weak, all), and the position of 'all'."""
    views = env["views"]
    n = len(views) - 3
    return np.arange(n), views[:n], n + 0.8


def _points(ax, x, stat, idx, ylim, readable=None, **kw):
    """Values with their intervals inside the fixed range ``ylim``; a value beyond the range is a triangle on the
    edge; a view that is not readable is a grey cross on the bottom edge."""
    v, lo, hi = (np.asarray(stat[k], dtype=float)[idx] for k in ("value", "lo", "hi"))
    ok = np.ones(len(v), bool) if readable is None else np.asarray(readable)
    inside = ok & (v >= ylim[0]) & (v <= ylim[1])
    ax.errorbar(x[inside], v[inside], yerr=[(v - lo)[inside], (hi - v)[inside]], linestyle="none", capsize=1.5,
                elinewidth=0.8, markersize=4, **kw)  # fmt: skip
    for mask, y, marker, colour in (
        (ok & (v > ylim[1]), ylim[1], "^", kw.get("color")),
        (ok & (v < ylim[0]), ylim[0], "v", kw.get("color")),
        (~ok, ylim[0], "x", GREY),
    ):
        if mask.any():  # an empty unclipped artist has no extent and breaks the layout
            ax.plot(x[mask], np.full(mask.sum(), y), marker, color=colour, markersize=4, clip_on=False)
    ax.set_ylim(*ylim)


def _readable(entry, idx):
    """Views whose denominator is told from zero for the label and for its twin."""
    return (np.asarray(entry["label"]["denominator_lo"])[idx] > 0) & (np.asarray(entry["twin"]["denominator_lo"])[idx] > 0)


def _band_axis(ax, x, names, x_all):
    ax.set_xticks([*x, x_all], [*names, "all"], rotation=45, ha="right")
    ax.axvline(x[-1] + 0.4 + (x_all - x[-1] - 0.4) / 2, color="0.85", linewidth=0.6)


def fig_capture(env, rows):
    """Capture by band, label against twin: one row per penalty, one column per label."""
    labels = [r for r in rows if r.get("row") == "label"]
    x, names, x_all = _bands(env)
    idx = [*range(len(x)), len(env["views"]) - 1]
    xs = np.array([*x, x_all])
    penalties = list(labels[0]["penalties"])[::-1]  # tuned first
    limits = {"tuned": (0.0, 1.5), "fixed": (0.0, 1.0)}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(penalties), len(labels), figsize=(7.2, 4.4), sharex=True, sharey="row", layout="constrained", squeeze=False)
        for i, pen in enumerate(penalties):
            for j, row in enumerate(labels):
                ax, entry = axes[i, j], row["penalties"][pen]
                ax.axhline(1.0, color=GREY, linestyle="--", linewidth=0.7)
                ok = _readable(entry, idx)
                _points(ax, xs + 0.12, entry["twin"]["capture"], idx, limits[pen], ok, marker="s", markerfacecolor="white", color=VERMILLION, label="linear twin")
                _points(ax, xs - 0.12, entry["label"]["capture"], idx, limits[pen], ok, marker="o", color=BLUE, label="label")
                if i == 0:
                    ax.set_title(row["label"])
                if j == 0:
                    ax.set_ylabel(f"capture, {PENALTY_NAMES[pen]}")
                _band_axis(ax, x, names, x_all)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
        fig.supxlabel("decoder bending patterns by rank (strongest first)", fontsize=8)
    return fig


def fig_difference(env, rows, penalty="tuned"):
    """Label minus twin by band at one penalty, one panel per label."""
    labels = [r for r in rows if r.get("row") == "label"]
    x, names, x_all = _bands(env)
    idx = [*range(len(x)), len(env["views"]) - 1]
    xs = np.array([*x, x_all])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(labels), figsize=(7.2, 2.3), sharey=True, layout="constrained", squeeze=False)
        for j, row in enumerate(labels):
            ax = axes[0, j]
            ax.axhline(0.0, color=GREY, linestyle="--", linewidth=0.7)
            entry = row["penalties"][penalty]
            null = np.asarray(entry["twin_draw_minus_others"])[:, idx]
            ax.vlines(xs + 0.22, null.min(0), null.max(0), color=VERMILLION, linewidth=2.2, alpha=0.55, label="one twin draw − the others, range")
            _points(ax, xs - 0.08, entry["label_minus_twin"], idx, (-0.8, 0.6), _readable(entry, idx), marker="o", color=BLUE, label="label − twin")
            ax.set_title(row["label"])
            _band_axis(ax, x, names, x_all)
        axes[0, 0].set_ylabel(f"label − twin, {PENALTY_NAMES[penalty]}")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
        fig.supxlabel("decoder bending patterns by rank (strongest first)", fontsize=8)
    return fig


def fig_gate(env, rows):
    """The label-free targets: capture by band at the three probes, noisy copies with intervals, noise-free as lines."""
    gate = next(r for r in rows if r.get("row") == "gate")
    x, names, x_all = _bands(env)
    idx = [*range(len(x)), len(env["views"]) - 1]
    xs = np.array([*x, x_all])
    looks = {"ols": (GREEN, "^", "near least squares"), "tuned": (BLUE, "o", "tuned penalty"), "fixed": (VERMILLION, "s", "fixed penalty")}
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.6, 2.7), layout="constrained")
        ax.axhline(1.0, color=GREY, linestyle="--", linewidth=0.7)
        for k, (pen, (colour, marker, name)) in enumerate(looks.items()):
            entry = gate["penalties"][pen]
            clean = np.asarray(entry["noise_free_pooled"]["capture"]["value"])[idx]
            ax.plot(xs[:-1], clean[:-1], color=colour, linewidth=0.8, alpha=0.6)
            _points(ax, xs + 0.15 * (k - 1), entry["noisy_pooled"]["capture"], idx, (0.0, 1.15), marker=marker, color=colour, label=name)
        _band_axis(ax, x, names, x_all)
        ax.set_ylabel("capture of a linear target")
        ax.set_xlabel("decoder bending patterns by rank (strongest first)")
        ax.legend(frameon=False, loc="center left")
    return fig


def fig_energy(env, rows, arrays, penalty="tuned"):
    """Curvature energy per pattern by band: the label's, its probe's, and what the probe does not have (the
    cross-fit energy of label minus probe). A cross-fit energy can come out at or below zero; the log axis cannot
    show such a value, so it is left as a gap in the line."""
    labels = [r for r in rows if r.get("row") == "label"]
    x, names, _ = _bands(env)
    c = env["constants"]
    ranges = [*c["bands"], c["strong"], c["weak"]]
    counts = np.array([hi - lo for lo, hi in ranges] + [max(hi for _, hi in ranges)], dtype=float)
    a = list(labels[0]["penalties"]).index(penalty)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(labels), figsize=(7.2, 2.4), sharey=True, layout="constrained", squeeze=False)
        for j, row in enumerate(labels):
            ax, e = axes[0, j], energies(arrays, row["label"], env["views"], counts)[("label", a)]
            unit = e["label"][-1]
            for key, colour, marker, name in (("label", BLUE, "o", "label"), ("probe", VERMILLION, "s", "its probe"), ("unread", GREY, "^", "not in the probe")):
                values = e[key][: len(x)] / unit
                ax.plot(x, np.where(values > 0, values, np.nan), color=colour, marker=marker, markersize=3.5, linewidth=0.8,
                        markerfacecolor="white" if key == "probe" else colour, label=name)  # fmt: skip
            ax.set_yscale("log")
            ax.set_title(row["label"])
            ax.set_xticks(x, names, rotation=45, ha="right")
        axes[0, 0].set_ylabel("curvature energy per pattern\n(label's mean over all patterns = 1)")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
        fig.supxlabel("decoder bending patterns by rank (strongest first)", fontsize=8)
    return fig


def main(argv):
    plt.switch_backend("Agg")  # written to files; a notebook that imports this module keeps its own backend
    records = Path(argv[1]) if len(argv) > 1 else HERE / "records"
    out = Path(argv[2]) if len(argv) > 2 else HERE / "figures"
    out.mkdir(parents=True, exist_ok=True)
    env, rows, arrays = load(records)
    figures = {"gate": fig_gate(env, rows)}
    if any(r.get("row") == "label" for r in rows):
        figures.update({"capture_by_band": fig_capture(env, rows), "label_minus_twin": fig_difference(env, rows)})
        if arrays is not None:
            figures["energy_by_band"] = fig_energy(env, rows, arrays)
    for name, fig in figures.items():
        with plt.rc_context(STYLE):
            fig.savefig(out / f"{name}.png", dpi=200)
        plt.close(fig)
        print(f"wrote {out / (name + '.png')}")


if __name__ == "__main__":
    main(sys.argv)
