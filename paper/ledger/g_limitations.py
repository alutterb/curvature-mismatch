"""Limitations: the scope (one galaxy sample, four targets) and the per-anchor residual curvature's split-half
Spearman, recomputed from results/nlgain/nlgain_<label>_arrays.npz with nonlinear_gain.feature_gate.

"""
import numpy as np
from _lib import ENCS, LABELS, RECORDS, REPO, env, num

from curvyprobes.experiments import nonlinear_gain as ng


def label_tables():
    """The galaxy label tables the encoder records were run on, as 12-character prefixes."""
    return sorted({env(RECORDS / f"09_physics_normal_scaling_{stem}_d16.jsonl")["label_table_sha256"][:12]
                   for stem in ENCS})


def values():
    tables = label_tables()
    rho = {}
    for lab in ("mag_r", "photo_z"):
        z = np.load(REPO / "results" / "nlgain" / f"nlgain_{lab}_arrays.npz")
        rho[lab] = ng.feature_gate({"feats": z["feats"], "valid": z["valid"], "raw": z["raw"]})["rho_P0_P1"]
    return [
        ("lim.nlgain_rho", "; ".join(f"{lab} {num(r)}" for lab, r in rho.items())),
        ("lim.scope", f"{len(tables)} galaxy sample (label table sha256 {', '.join(tables)}), {len(LABELS)} targets"),
    ]
