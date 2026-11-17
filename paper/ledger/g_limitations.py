"""Limitations: the scope (one galaxy sample, four targets) and the per-anchor residual curvature's split-half
Spearman, recomputed from results/nlgain/nlgain_<label>_arrays.npz with nonlinear_gain.feature_gate.
"""
import numpy as np
from _lib import ENCODERS, LABELS, RECORDS, REPO, jsonl, num
from curvyprobes.experiments import nonlinear_gain as ng


def _nlgain(lab):
    z = np.load(REPO / "results" / "nlgain" / f"nlgain_{lab}_arrays.npz")
    return ng.feature_gate({"feats": z["feats"], "valid": z["valid"], "raw": z["raw"]})["rho_P0_P1"]


def _label_tables():
    """The galaxy label tables the encoder records were run on (their label_table_sha256), as 12-character prefixes."""
    envs = [next(r for r in jsonl(RECORDS / f"09_physics_normal_scaling_{stem}_d16.jsonl") if r.get("row") == "environment")
            for _, stem in ENCODERS]
    return sorted({e["label_table_sha256"][:12] for e in envs})


def values():
    return [
        ("lim.nlgain_rho", "; ".join(f"{lab} {num(_nlgain(lab))}" for lab in ("mag_r", "photo_z"))),
        ("lim.scope", f"{len(_label_tables())} galaxy sample (label table sha256 {', '.join(_label_tables())}), "
                      f"{len(LABELS)} targets"),
    ]
