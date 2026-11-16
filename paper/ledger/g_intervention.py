"""Section 5 and the abstract: the normal-scaling intervention and the distant-anchor control.

Shares over anchors where t = 1 beats t = 0 for the decoder's bend K_S, from the per-anchor arrays of
09_physics_normal_scaling_*.npz (alpha = 100, paper/records/) and *_alpha_star_*.npz (alpha*); the share where the
anchor's own bending beats a distant anchor's, from the control rows of curvature-experiment/results/geom-control/records/.
"""
from _lib import ALPHA_STAR, CE, ENCS, RECORDS, jsonl, rng
from paper_numbers import RUNS, shares

GEOM = CE / "geom-control" / "records"


def _npz(pen, run):
    return RECORDS / f"09_physics_normal_scaling_{run}.npz" if pen == "100" else \
        ALPHA_STAR / f"09_physics_normal_scaling_alpha_star_{run}.npz"


def values():
    out = []
    for pen in ("100", "star"):
        h = [c[0] for run in RUNS for c in shares(_npz(pen, run))]
        out.append((f"int.keep.{pen}", rng(h)))
    beats = [c["variants"]["shuffle"]["real_beats"] for pen in ("alpha100", "alphastar") for enc in ENCS
             for c in jsonl(GEOM / f"09_physics_normal_scaling_controls_{pen}_{enc}_d16.jsonl") if c.get("row") == "control"]
    out.append(("int.distant", rng(beats)))
    return out
