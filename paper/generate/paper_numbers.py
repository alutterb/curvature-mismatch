"""Print the camera-ready's numbers that are typed into the text from record fields, from the committed records.

Section 2: the instrument check on the sphere fixture. Section 5: how often keeping the probe's bending (t = 1) beats
removing it (t = 0), and how often an anchor's own bending beats a distant anchor's of the same size. Each line names
the record field it reads; ranges are over encoders, runs and labels. paper/LEDGER.md ties every other number of the
paper to its command.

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

    print("\nSection 5, t = 1 beats t = 0 for the decoder's bending, six runs x four labels "
          "(09_physics_normal_scaling_*.npz):")
    for name, path_of in (("alpha = 100", lambda run: RECORDS / f"09_physics_normal_scaling_{run}.npz"),
                          ("alpha*", lambda run: ALPHA_STAR / f"09_physics_normal_scaling_alpha_star_{run}.npz")):
        h = [c[0] for run in RUNS for c in shares(path_of(run))]
        print(f"  {name:11s} {rng(h)}  ({len(h)} cells)")

    print("\nSection 5, own bending beats a distant anchor's of the same size, d = 16, five encoders x four labels x two "
          "probes (geom-control control rows, variants.shuffle.real_beats):")
    beats = [c["variants"]["shuffle"]["real_beats"] for pen in ("alpha100", "alphastar") for enc in ENCS
             for c in rows(GEOM / f"09_physics_normal_scaling_controls_{pen}_{enc}_d16.jsonl") if c.get("row") == "control"]
    print(f"  {rng(beats)}  ({len(beats)} cells)")

if __name__ == "__main__":
    main()
