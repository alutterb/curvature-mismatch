"""Print the camera-ready's numbers that are typed into the text from record fields, from the committed records.

Section 2: the instrument check on the sphere fixture. Section 5 and the response page: the intervention (how often
keeping the probe's bending, t = 1, beats removing it, t = 0, for the decoder's bending and for a random direction of
the same amplitude; removal wins; the median t*), and the geometry controls (an anchor's own bending against a distant
anchor's; the decoder's quadratic scored against the probe's own prediction). Limitations: the split-half Spearman of
the label-Hessian norm. Each line names the record field it reads; ranges are over encoders, runs and labels.

    python paper/generate/paper_numbers.py     # about 2 s
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ALPHA_STAR, LABELS, PAPER, RECORDS, rows  # noqa: E402

GEOM = PAPER.parent / "curvature-experiment" / "results" / "geom-control" / "records"
RUNS = ("vit_base_d16", "vit_base_d20", "dinov3_vitb16_d16", "clip_base_d16", "convnext_base_d16", "vit_large_d16")
ENCS = ("vit_base", "dinov3_vitb16", "clip_base", "convnext_base", "vit_large")


def rng(values, f="%.3f"):
    return (f + " to " + f) % (min(values), max(values))


def shares(npz):
    """Per label: the share of anchors where t = 1 beats t = 0 (decoder bending and random direction) and the median
    t* = <r0, q> / |q|^2, from the per-anchor arrays (as curvyprobes.reports.extract.cf_summary)."""
    z = np.load(npz)
    out = []
    for lab in LABELS:
        eq, qq = z[f"{lab}:S_model:eq"], z[f"{lab}:S_model:qq"]
        m = np.isfinite(eq)
        help_ = {}
        for var in ("S_model", "random_qmatched"):
            cv = z[f"{lab}:{var}:r2_curve"][np.isfinite(z[f"{lab}:{var}:eq"])]
            help_[var] = float(np.mean(cv[:, 4] - cv[:, 2] > 0))
        out.append((help_["S_model"], help_["random_qmatched"], float(np.median(eq[m] / np.maximum(qq[m], 1e-300)))))
    return out


def main():
    print("Section 2, sphere fixture without noise (09_instrument_adjudication.jsonl, instrument ours_H_tan, scores):")
    r = next(r for r in rows(RECORDS / "09_instrument_adjudication.jsonl")
             if r.get("instrument") == "ours_H_tan" and r.get("noise") == "0")
    s = r["scores"]
    print(f"  direction median cosine {s['direction_median_cosine']:.4f}, magnitude median ratio "
          f"{s['magnitude_median_ratio']:.4f}, rank Spearman {s['rank_spearman_rho']:.4f}")

    print("\nSection 5, the intervention, six runs x four labels (09_physics_normal_scaling_*.npz):")
    for name, path_of in (("alpha = 100", lambda run: RECORDS / f"09_physics_normal_scaling_{run}.npz"),
                          ("alpha*", lambda run: ALPHA_STAR / f"09_physics_normal_scaling_alpha_star_{run}.npz")):
        cells = [c for run in RUNS for c in shares(path_of(run))]
        h, rq, ts = zip(*cells)
        print(f"  {name:11s} t = 1 beats t = 0: decoder bending {rng(h)}, random direction {rng(rq)}; "
              f"removal wins {rng([1 - x for x in h])}; median t* {rng(ts)}  ({len(cells)} cells)")

    print("\nSection 5 and the response page, geometry controls at d = 16, five encoders x four labels "
          "(geom-control control rows):")
    for pen, name in (("alpha100", "alpha = 100"), ("alphastar", "alpha*")):
        beats, placebo = [], []
        for enc in ENCS:
            for c in rows(GEOM / f"09_physics_normal_scaling_controls_{pen}_{enc}_d16.jsonl"):
                if c.get("row") == "control":
                    beats.append(c["variants"]["shuffle"]["real_beats"])
                    placebo.append(c["variants"]["placebo:S_model"]["help"])
        print(f"  {name:11s} own bending beats a distant anchor's (variants.shuffle.real_beats) {rng(beats)}; "
              f"decoder quadratic helps against the probe's own prediction (variants['placebo:S_model'].help) "
              f"{rng(placebo)}  ({len(beats)} cells)")

    print("\nLimitations, split-half Spearman of the label-Hessian norm, ViT-B "
          "(09_physics_probe_facing_split_xfit.jsonl, rho_hess_norm_A_B):")
    for d in (16, 20):
        v = [r["rho_hess_norm_A_B"] for r in rows(RECORDS / "09_physics_probe_facing_split_xfit.jsonl")
             if r.get("row") == "xfit" and r["d"] == d]
        print(f"  d = {d}: {rng(v, '%.4f')}  ({len(v)} labels)")


if __name__ == "__main__":
    main()
