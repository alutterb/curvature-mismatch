"""Paths, style and loaders for Figure 1 (make_fig_tstar_by_bending.py).

Every number on the figure is read from the committed geometry-control records
(curvature-experiment/results/geom-control/records/); nothing is typed by hand. The figure is written next to this
file. Size: 0.8 of the NeurIPS text width (5.5 in) = 4.4 in wide, 1.65 in tall; 7.5 pt body, 8 pt labels, 7 pt ticks
and legend.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


HERE = Path(__file__).resolve().parent
GEOM = HERE.parents[2] / "curvature-experiment" / "results" / "geom-control" / "records"

ENCODERS = ["vit_base", "dinov3_vitb16", "clip_base", "convnext_base", "vit_large"]
LABELS = ["mag_r", "photo_z", "smooth_fraction", "stellar_mass"]
PROBES = {"alpha100": "$\\alpha=100$", "alphastar": "$\\alpha^{*}$"}

# Okabe-Ito, colour-blind safe; every series also differs by line style
BLUE, ORANGE, PURPLE = "#0072B2", "#E69F00", "#CC79A7"

# the four bendings of the geometry controls: each keeps the fitted w_S and changes the quadratic form only
FORMS = [("S_model", "own\nbending"), ("shuffle", "distant\nanchor's"), ("rot_tangent", "own, frame\nrotated"),
         ("rot_normal", "random\ndirection")]

WIDTH, HEIGHT = 4.4, 1.65
STYLE = {"font.size": 7.5, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
         "axes.titlesize": 8, "axes.linewidth": 0.6, "lines.linewidth": 0.9, "pdf.fonttype": 42, "axes.spines.top": False,
         "axes.spines.right": False, "savefig.facecolor": "white", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
         "xtick.major.size": 2.5, "ytick.major.size": 2.5}
plt.rcParams.update(STYLE)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=300)
    w, h = fig.get_size_inches()
    assert w <= WIDTH + 1e-9 and h <= HEIGHT + 1e-9, (w, h)
    print(f"wrote {name}.{{pdf,png}} at {w:.2f} x {h:.2f} in")


def geom(probe, enc):
    stem = GEOM / f"09_physics_normal_scaling_controls_{probe}_{enc}_d16"
    rows = [json.loads(line) for line in stem.with_suffix(".jsonl").read_text().splitlines() if line.strip()]
    return np.load(stem.with_suffix(".npz")), {r["label"]: r for r in rows if r.get("row") == "control"}


def ctl_tstar(z, lab, form):
    """Per-anchor best scale t* = <r0, q_c> / |q_c|^2 of one control quadratic (NaN/inf are filtered by callers)."""
    return z[f"{lab}:ctl:{form}:eq"] / z[f"{lab}:ctl:{form}:qq"]


def pct_range(values):
    """Shares as the paper prints them, whole percent."""
    return int(np.floor(100 * min(values) + 0.5)), int(np.floor(100 * max(values) + 0.5))
