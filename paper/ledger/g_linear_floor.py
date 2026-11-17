"""Section 5 and Appendix B, the linear floor on ViT-B at d = 16 (results/floor/, run on a remote server with
`python -m curvyprobes floor`, code src/curvyprobes/experiments/linear_floor.py).

The shares are recomputed from the held-out errors of the global split in results/floor/floor_<label>.json
(global.split.mse): refitting an affine readout removes (R_100 - R_lin) / R_100 of the alpha = 100 probe's error and
(R_star - R_lin) / R_star of the tuned probe's; the flexible readout removes a further
(R_lin - R_flex) / R_lin. The pre-registered test's Delta rho is recomputed from the committed per-anchor arrays
(floor_<label>_arrays.npz: predictors of one part, the floor target of the other) and the frozen halvings
(results/ksplit/ksplit_<label>_arrays.npz) with the run's own `geometry_test`, 1,000 block-bootstrap draws, in the
slow group `linear_floor_test` (`slow_values`, about 3 minutes); this group reads the same values from the committed record field
(geometry.tests.K_star_w).
"""
import numpy as np
from _lib import LABELS, REPO, load_json, rng
from curvyprobes.experiments import linear_floor as lf

FLOOR, KSPLIT = REPO / "results" / "floor", REPO / "results" / "ksplit"


def _shares(lab):
    d = load_json(FLOOR / f"floor_{lab}.json")
    mse = d["global"]["split"]["mse"]
    g = d["global"]["split"]
    r_lin, r_flex = mse[g["best_affine"]], mse[g["best_flex"]]
    r100, rstar = mse["alpha100"], mse["alpha_star"]
    return (r100 - r_lin) / r100, (rstar - r_lin) / rstar, (r_lin - r_flex) / r_lin, d["alpha_star"]


def delta_rho(lab):
    """(Delta rho, lo, hi) of the primary predictor, as linear_floor.run_label computes it."""
    z, k = np.load(FLOOR / f"floor_{lab}_arrays.npz"), np.load(KSPLIT / f"ksplit_{lab}_arrays.npz")
    assert np.array_equal(z["anchor_idx"], k["anchor_idx"]) and np.array_equal(z["blocks"], k["blocks"])
    j = lf.PREDICTORS.index(lf.PRIMARY)
    base = [z["P0_base"], z["P1_base"]]
    pred = [z["P0_pred"][:, [j]], z["P1_pred"][:, [j]]]
    target = [z["side1_G"], z["side0_G"]]  # predictors from part e, the floor target from the other part
    cfg = lf.Config()
    gt = lf.geometry_test(base, pred, target, z["blocks"], k["halvings"], cfg.n_boot, cfg.seed + lf.OFFSETS["blocks"])
    lo, hi = np.nanpercentile(gt["draws"][:, 0], lf.PRIMARY_Q)
    return float(gt["delta"][0]), float(lo), float(hi)


def values():
    s = {lab: _shares(lab) for lab in LABELS}
    out = [("lf.affine.100", rng(v[0] for v in s.values())),
           ("lf.affine.tuned", rng(v[1] for v in s.values())),
           ("lf.flex.tuned", rng(v[2] for v in s.values())),
           ("lf.alpha_loo", "; ".join(f"{lab} {v[3]:g}" for lab, v in s.items()))]
    for lab in lf.PRIMARY_LABELS:
        t = load_json(FLOOR / f"floor_{lab}.json")["geometry"]["tests"][lf.PRIMARY]
        out.append((f"lf.delta_rho.{lab}", f"{t['delta_rho']:+.6f} [{t['interval'][0]:+.6f}, {t['interval'][1]:+.6f}]"))
    out.append(("lf.interval_q", f"{lf.PRIMARY_Q[0]:g}th to {lf.PRIMARY_Q[1]:g}th percentile, "
                                 f"{lf.Config().n_blocks}-block bootstrap"))
    return out


def slow_values():
    """The pre-registered Delta rho recomputed from the arrays (about 3 minutes on a laptop CPU)."""
    out = []
    for lab in lf.PRIMARY_LABELS:
        d, lo, hi = delta_rho(lab)
        out.append((f"lf.delta_rho.{lab}", f"{d:+.6f} [{lo:+.6f}, {hi:+.6f}]"))
    return out
