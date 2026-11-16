"""Section 5, Figure 1 and the response page: the normal-scaling intervention and its geometry controls.

Shares over anchors where t = 1 beats t = 0 (the decoder's bend K_S and a random in-sphere direction of matched
amplitude), removal wins (1 - share), the median best scale t* = <r0, q> / |q|^2, from the per-anchor arrays of
09_physics_normal_scaling_*.npz (alpha = 100, paper/records/) and *_alpha_star_*.npz (alpha*); the geometry controls
from the control rows of curvature-experiment/results/geom-control/records/.
"""
import numpy as np
from _lib import ALPHA_STAR, CE, ENCS, LABELS, RECORDS, jsonl, rng
from paper_numbers import RUNS, shares

GEOM = CE / "geom-control" / "records"
T_GRID = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)  # columns of <label>:<variant>:r2_curve


def _npz(pen, run):
    return RECORDS / f"09_physics_normal_scaling_{run}.npz" if pen == "100" else \
        ALPHA_STAR / f"09_physics_normal_scaling_alpha_star_{run}.npz"


def _figure_medians(pen):
    out = {"S_model": [], "random_qmatched": []}
    i0, ip, im = T_GRID.index(0.0), T_GRID.index(1.0), T_GRID.index(-1.0)
    for run in RUNS:
        z = np.load(_npz(pen, run))
        for lab in LABELS:
            for var in out:
                cv = z[f"{lab}:{var}:r2_curve"]
                cv = cv[np.isfinite(z[f"{lab}:{var}:eq"])]
                out[var].append((float(np.median(cv[:, ip] - cv[:, i0])), float(np.median(cv[:, im] - cv[:, i0]))))
    return out


def values():
    out = []
    for pen in ("100", "star"):
        cells = [c for run in RUNS for c in shares(_npz(pen, run))]
        h, rq, ts = zip(*cells)
        out += [(f"int.cells.{pen}", str(len(cells))),
                (f"int.keep.{pen}", rng(h)), (f"int.random.{pen}", rng(rq)),
                (f"int.remove.{pen}", rng([1 - x for x in h])), (f"int.tstar.{pen}", rng(ts))]
    fig = _figure_medians("100")
    keep_up = sum(p > 0 for p, _ in fig["S_model"])
    rand_down = sum(p < 0 and m < 0 for p, m in fig["random_qmatched"])
    out += [("int.fig.keep_raises", f"{keep_up} of {len(fig['S_model'])} run-label lines above 0 at t = 1; "
                                    f"median change {rng([p for p, _ in fig['S_model']])}"),
            ("int.fig.random_lowers", f"{rand_down} of {len(fig['random_qmatched'])} lines below 0 at t = 1 and -1")]
    beats, placebo = [], []
    for pen in ("alpha100", "alphastar"):
        for enc in ENCS:
            for c in jsonl(GEOM / f"09_physics_normal_scaling_controls_{pen}_{enc}_d16.jsonl"):
                if c.get("row") == "control":
                    beats.append(c["variants"]["shuffle"]["real_beats"])
                    placebo.append(c["variants"]["placebo:S_model"]["help"])
    out += [("int.distant", rng(beats)), ("int.distant.cells", str(len(beats))),
            ("int.placebo", rng(placebo)), ("int.placebo.cells", str(len(placebo)))]
    return out
