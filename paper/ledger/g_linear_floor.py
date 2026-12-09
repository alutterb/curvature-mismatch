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


FLOOR = REPO / "results" / "floor"
KSPLIT = REPO / "results" / "ksplit"


def ci(d, lo, hi):
    """A value with its interval."""
    return f"{d:+.6f} [{lo:+.6f}, {hi:+.6f}]"


def shares(lab):
    d = load_json(FLOOR / f"floor_{lab}.json")
    g = d["global"]["split"]
    mse = g["mse"]
    r_lin, r_flex = mse[g["best_affine"]], mse[g["best_flex"]]
    r100, rstar = mse["alpha100"], mse["alpha_star"]
    return (r100 - r_lin) / r100, (rstar - r_lin) / rstar, (r_lin - r_flex) / r_lin, d["alpha_star"]


def values():
    s = {lab: shares(lab) for lab in LABELS}
    tests = {lab: load_json(FLOOR / f"floor_{lab}.json")["geometry"]["tests"][lf.PRIMARY] for lab in lf.PRIMARY_LABELS}
    return [
        ("lf.affine.100", rng(s[lab][0] for lab in LABELS)),
        ("lf.affine.tuned", rng(s[lab][1] for lab in LABELS)),
        ("lf.flex.tuned", rng(s[lab][2] for lab in LABELS)),
        ("lf.alpha_loo", "; ".join(f"{lab} {s[lab][3]:g}" for lab in LABELS)),
        *((f"lf.delta_rho.{lab}", ci(t["delta_rho"], *t["interval"])) for lab, t in tests.items()),
        ("lf.interval_q", f"{lf.PRIMARY_Q[0]:g}th to {lf.PRIMARY_Q[1]:g}th percentile, "
                          f"{lf.Config().n_blocks}-block bootstrap"),
    ]


def slow_values():
    """The pre-registered Delta rho recomputed from the arrays, about 3 minutes on a laptop CPU."""
    out = []
    j, cfg = lf.PREDICTORS.index(lf.PRIMARY), lf.Config()
    for lab in lf.PRIMARY_LABELS:
        z = np.load(FLOOR / f"floor_{lab}_arrays.npz")
        k = np.load(KSPLIT / f"ksplit_{lab}_arrays.npz")
        assert np.array_equal(z["anchor_idx"], k["anchor_idx"]) and np.array_equal(z["blocks"], k["blocks"])
        base = [z["P0_base"], z["P1_base"]]
        pred = [z["P0_pred"][:, [j]], z["P1_pred"][:, [j]]]
        target = [z["side1_G"], z["side0_G"]]  # predictors from part e, the floor target from the other part
        gt = lf.geometry_test(base, pred, target, z["blocks"], k["halvings"], cfg.n_boot, cfg.seed + lf.OFFSETS["blocks"])
        lo, hi = np.nanpercentile(gt["draws"][:, 0], lf.PRIMARY_Q)
        out.append((f"lf.delta_rho.{lab}", ci(float(gt["delta"][0]), float(lo), float(hi))))
    return out
