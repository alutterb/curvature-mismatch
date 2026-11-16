"""Where the probe fits worst: top third minus bottom third of the 512 ViT-B anchors (d = 16), cut by the
neighbourhood's mean magnitude, redshift or smooth fraction, from records committed in this repository.

For each cut and each label: the difference in the probe's local R² at alpha = 100 and at the tuned alpha*, and in the
share of the patch variance the label's own local quadratic leaves unexplained (sigma_q^2 / lv, 1/n normalisation).
Then the rank correlation of the decoder's bending strength ||II^S|| with each neighbourhood mean. Medians are
weighted by the 32-block bootstrap counts of the review-checks record; intervals are its 2.5 and 97.5 percentiles
(`curvyprobes.experiments.review_checks_summary.{Boot, summary}`).

Run from anywhere: `python curvature-experiment/results/review-checks/neighbourhood_thirds.py`. About 5 s on a CPU.
Its output is `neighbourhood_thirds.txt` beside this file.
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
from curvyprobes.experiments.review_checks_summary import Boot, summary  # noqa: E402  (the committed bootstrap helpers)

CE = REPO / "curvature-experiment" / "results"
LABELS = ("mag_r", "photo_z", "smooth_fraction", "stellar_mass")
NB = ("mag_r", "photo_z", "smooth_fraction")
P = 153  # coefficients of a quadratic in 16 coordinates

rc = np.load(CE / "review-checks/records/review_checks_vit_base_d16.npz")  # neighbourhood means, strengths, bootstrap
cr = np.load(CE / "capture-r2/records/real_r1_vit_base_d16.npz")  # per-anchor local R² at both penalties
lc = np.load(CE / "hess-denoise/localchart/vitb_localchart_arrays.npz")  # per-anchor label residual variance
assert np.array_equal(rc["anchor_idx"], cr["anchor_idx"])
boot, nb = Boot(rc["boot_counts"]), rc["neighbourhood"]


def thirds(x):
    t1, t2 = np.quantile(x[np.isfinite(x)], [1 / 3, 2 / 3])
    return np.isfinite(x) & (x <= t1), np.isfinite(x) & (x >= t2), t1, t2


def contrast(v, bot, top):
    m = np.isfinite(v)
    return summary(boot.median(v, m & top) - boot.median(v, m & bot), 3)


def f(s):
    return f"{s['value']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


print("top third minus bottom third of anchors by the neighbourhood's mean (weighted median, 32-block bootstrap)")
for j, var in enumerate(NB):
    bot, top, t1, t2 = thirds(nb[j])
    print(f"  by mean {var} (cuts {t1:.3f}, {t2:.3f})")
    for lab in LABELS:
        rel = np.load(REPO / f"results/reliability/reliability_{lab}_arrays.npz")
        assert np.array_equal(rel["anchor_idx"], rc["anchor_idx"])
        assert np.nanmax(np.abs(lc[f"{lab}:r2"] - rel["full_r2"])) < 1e-12
        n = lc[f"{lab}:n"]
        share = lc[f"{lab}:s2q"] * (n - P) / n / lc[f"{lab}:lv"]  # sigma_q^2 / lv with the 1/n normalisation
        a = [contrast(cr[f"{lab}_local_r2"][p, 0], bot, top) for p in (0, 1)]
        print(f"    {lab:16s} local R2: alpha=100 {f(a[0])}  alpha* {f(a[1])}   residual share {f(contrast(share, bot, top))}")
s = rc["strengths"].astype(float)
ii = np.sqrt((s**2).sum(1))
for j, var in enumerate(NB):
    r = boot.spearman(nb[j], ii)
    lo, hi = np.nanpercentile(r[1:], [2.5, 97.5])
    print(f"  bending strength ||II^S|| against mean {var}: Spearman {r[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
