"""The probe's local R² in the brightest and the faintest third of the 512 ViT-B anchors (d = 16), alpha = 100.

The thirds are those of `neighbourhood_thirds.py`, cut by the neighbourhood's mean magnitude (the faint third is the
top third). Each value is the median local R² over the third's anchors, the full-sample row of the same
`Boot.median` whose difference `neighbourhood_thirds.py` reports as Appendix B's drop, so faint minus bright
reproduces that drop exactly; the script asserts it. For the poster's section 5 chart.

Run from anywhere: `python curvature-experiment/results/review-checks/neighbourhood_thirds_levels.py`.
Its output is `neighbourhood_thirds_levels.txt` beside this file.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neighbourhood_thirds import boot, compute, cr, nb, thirds  # noqa: E402  (same records, cut and weighting)

LABELS = ("mag_r", "photo_z", "smooth_fraction")


def main():
    bright, faint, t1, t2 = thirds(nb[0])  # by mean magnitude: bottom third bright, top third faint
    drops = compute()["contrasts"]
    print(f"local R2 at alpha=100, median over anchors, by the neighbourhood's mean magnitude (cuts {t1:.3f}, {t2:.3f})")
    for lab in LABELS:
        v = cr[f"{lab}_local_r2"][0, 0]
        b, f = (float(boot.median(v, (v == v) & m)[0]) for m in (bright, faint))
        assert abs((f - b) - drops[("mag_r", lab)]["alpha=100"]["value"]) < 1e-3
        print(f"  {lab:16s} bright third {b:.3f}  faint third {f:.3f}  faint minus bright {f - b:+.3f}")


if __name__ == "__main__":
    main()
