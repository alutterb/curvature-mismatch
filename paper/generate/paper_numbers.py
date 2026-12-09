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
from common import ALPHA_STAR, ENCODERS, LABELS, PAPER, RECORDS, rows  # noqa: E402


RUNS = ("vit_base_d16", "vit_base_d20", "dinov3_vitb16_d16", "clip_base_d16", "convnext_base_d16", "vit_large_d16")
GEOM = PAPER.parent / "curvature-experiment" / "results" / "geom-control" / "records"


def shares(npz):
    """Per label, (share of anchors where t = 1 beats t = 0 for the decoder's bending,) over the anchors with a finite
    fit (as curvyprobes.reports.extract.cf_summary). Column 4 of r2_curve is t = +1, column 2 is t = 0."""
    z = np.load(npz)
    out = {}
    for lab in LABELS:
        finite = np.isfinite(z[f"{lab}:S_model:eq"])
        cv = z[f"{lab}:S_model:r2_curve"][finite]
        out[lab] = (float(np.mean(cv[:, 4] - cv[:, 2] > 0)),)
    return out


def keep_shares(star):
    """The S_model share of every run and label, at alpha = 100 or at alpha*."""
    out = []
    for run in RUNS:
        npz = ALPHA_STAR / f"09_physics_normal_scaling_alpha_star_{run}.npz" if star else RECORDS / f"09_physics_normal_scaling_{run}.npz"
        out += [s[0] for s in shares(npz).values()]
    return out


def distant_shares():
    """variants.shuffle.real_beats of every geometry-control row, both probes, five encoders at d = 16."""
    return [r["variants"]["shuffle"]["real_beats"]
            for pen in ("alpha100", "alphastar") for _, enc in ENCODERS
            for r in rows(GEOM / f"09_physics_normal_scaling_controls_{pen}_{enc}_d16.jsonl") if r.get("row") == "control"]


def main():
    ours = next(r for r in rows(RECORDS / "09_instrument_adjudication.jsonl")
                if r.get("instrument") == "ours_H_tan" and r.get("noise") == "0")
    s = ours["scores"]
    print("Section 2, sphere fixture without noise (09_instrument_adjudication.jsonl, instrument ours_H_tan, scores):")
    print(f"  direction median cosine {s['direction_median_cosine']:.4f}, magnitude median ratio "
          f"{s['magnitude_median_ratio']:.4f}, rank Spearman {s['rank_spearman_rho']:.4f}")
    print()
    print("Section 5, t = 1 beats t = 0 for the decoder's bending, six runs x four labels "
          "(09_physics_normal_scaling_*.npz):")
    for name, star in (("alpha = 100", False), ("alpha*", True)):
        v = keep_shares(star)
        print(f"  {name:11s} {min(v):.3f} to {max(v):.3f}  ({len(v)} cells)")
    print()
    print("Section 5, own bending beats a distant anchor's of the same size, d = 16, five encoders x four labels x two "
          "probes (geom-control control rows, variants.shuffle.real_beats):")
    v = distant_shares()
    print(f"  {min(v):.3f} to {max(v):.3f}  ({len(v)} cells)")


if __name__ == "__main__":
    main()
