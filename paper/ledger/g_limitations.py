"""Limitations (and the same numbers on the response page).

Split-half Spearman of the label-Hessian norm on ViT-B (09_physics_probe_facing_split_xfit.jsonl, rho_hess_norm_A_B,
d = 16 and 20); the median split-half cosine of the label Hessian (hess_floor_table_gen.split_cos, the `split cos` row
of Table tab:floor); the surrogate's median absolute gap to the probe's local R^2 at t = 1 (alpha_star_table_gen.cells,
surrogate.median_abs_diff of the 11_review_robustness records, d = 16); the per-anchor residual curvature's split-half
Spearman, recomputed from results/nlgain/nlgain_<label>_arrays.npz with nonlinear_gain.feature_gate.

The floor alone: if both halves of a patch had the same true Hessian, the cosine between their fits would be at most
about (1 - f) / (1 + f), where f is the full patch's noise share of ||H||^2 (each half has half the points, so about
twice the floor). f is the median HC2 floor share of the hess-denoise records (floor.noise_share_hc2_p50), which comes
from the single fit's residuals, not from the split; the ceiling is compared cell by cell (alpha = 100, d = 16) with
the observed median split cosine.
"""
import numpy as np
from _lib import ENCODERS, LABELS, RECORDS, REPO, jsonl, num, rng
from alpha_star_table_gen import cells
from curvyprobes.experiments import nonlinear_gain as ng
from hess_floor_table_gen import split_cos


def _nlgain(lab):
    z = np.load(REPO / "results" / "nlgain" / f"nlgain_{lab}_arrays.npz")
    return ng.feature_gate({"feats": z["feats"], "valid": z["valid"], "raw": z["raw"]})["rho_P0_P1"]


def floor_ceiling():
    """The noise-only ceiling of the split cosine against the observed split cosine, per encoder and label."""
    from g_noise_floor import cells
    from scipy.stats import spearmanr

    obs, name = split_cos(), {stem: enc for enc, stem in ENCODERS}
    pairs = [((1 - f) / (1 + f), obs[(name[enc], lab)])
             for (enc, lab), r in cells("alpha100").items() for f in [r["floor"]["noise_share_hc2_p50"]]]
    ceil, seen = zip(*pairs)
    return (f"ceiling {rng(ceil)}; observed {rng(seen)}; observed below the ceiling in "
            f"{sum(o < c for c, o in pairs)} of {len(pairs)} cells, by a median {num(np.median(np.subtract(ceil, seen)))}; "
            f"Spearman {num(spearmanr(ceil, seen)[0])}")


def _label_tables():
    """The galaxy label tables the encoder records were run on (their label_table_sha256), as 12-character prefixes."""
    envs = [next(r for r in jsonl(RECORDS / f"09_physics_normal_scaling_{stem}_d16.jsonl") if r.get("row") == "environment")
            for _, stem in ENCODERS]
    return sorted({e["label_table_sha256"][:12] for e in envs})


def values():
    xfit = jsonl(RECORDS / "09_physics_probe_facing_split_xfit.jsonl")
    rho = {d: [r["rho_hess_norm_A_B"] for r in xfit if r.get("row") == "xfit" and r["d"] == d] for d in (16, 20)}
    cs = [c for c in cells() if c["run"].endswith("d=16")]
    return [
        ("lim.split_half_rho", rng(rho[16] + rho[20])),
        ("lim.split_half_rho.cells", f"{len(rho[16])} labels at d = 16, {len(rho[20])} at d = 20"),
        ("lim.split_cos", rng(split_cos().values())),
        ("lim.floor_ceiling", floor_ceiling()),
        ("lim.surrogate.100", rng(c["surr_100"]["median_abs_diff"] for c in cs)),
        ("lim.surrogate.star", rng(c["surr_star"]["median_abs_diff"] for c in cs)),
        ("lim.nlgain_rho", "; ".join(f"{lab} {num(_nlgain(lab))}" for lab in ("mag_r", "photo_z"))),
        ("lim.scope", f"{len(_label_tables())} galaxy sample (label table sha256 {', '.join(_label_tables())}), "
                      f"{len(LABELS)} targets"),
    ]
