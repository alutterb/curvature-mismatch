"""experiments/nonlinear_gain.py: the permutation within radius bins, the contrasts, the reading rules."""
import numpy as np

from curvyprobes.experiments import nonlinear_gain as ng


def test_the_permutation_keeps_each_radius_bins_values():
    rng = np.random.default_rng(0)
    r = rng.standard_normal(300)
    valid = rng.random(300) > 0.1
    bins = ng.radius_bins(r, valid, 8)
    x = rng.standard_normal(300)
    xp = ng.permute_within_bins(x, bins, valid, np.random.default_rng(1))
    assert np.array_equal(xp[~valid], x[~valid]) and not np.array_equal(xp, x)
    for k in range(8):
        sel = valid & (bins == k)
        assert sel.sum() > 20 and np.array_equal(np.sort(xp[sel]), np.sort(x[sel]))


def _synthetic(signal):
    rng = np.random.default_rng(2)
    b = 160
    feats = rng.standard_normal((2, b, 8))
    blocks = np.arange(b) % 16
    halvings = np.stack([rng.permutation(16) % 2 for _ in range(4)])
    valid = np.ones(b, bool)
    target = {(e, j): signal * feats[e, :, ng.CURV] + feats[e, :, 6] + 0.5 * rng.standard_normal(b)
              for e, j in ng.directions()}
    vd = {d: valid for d in ng.directions()}
    return ng.ranked_features(feats, vd), target, vd, blocks, halvings


def test_the_contrast_finds_a_planted_feature_and_not_an_absent_one():
    for signal, positive in ((1.0, True), (0.0, False)):
        ranked, target, vd, blocks, halvings = _synthetic(signal)
        s = ng.contrast_scores(ranked, target, vd, blocks, halvings, np.ones(blocks.size), 1.0)
        assert s.shape == (4 * 4 * 2, 4)
        dA, dB = ng.deltas(s)
        assert (dA > 0.1) if positive else (abs(dA) < 0.05), (signal, dA)


def test_reading_rules():
    ok = {"feature": {"ok": True, "cause": "f"}, "target": {"ok": True, "cause": "t"}, "headroom": {"ok": True, "cause": "h"}}
    assert ng.reading(ok, 0.05, 0.01, 0.1).startswith("the residual's curvature adds held-out diagnostic value")
    assert ng.reading(ok, 0.0, -0.02, 0.015) == "no added value beyond residual size"
    assert ng.reading(ok, 0.01, -0.02, 0.04) == "inconclusive (Δρ_A +0.010, interval -0.020 to +0.040)"
    bad = {**ok, "headroom": {"ok": False, "cause": "no nonlinear headroom"}}
    assert ng.reading(bad, 0.05, 0.01, 0.1) == "not interpretable: no nonlinear headroom"
