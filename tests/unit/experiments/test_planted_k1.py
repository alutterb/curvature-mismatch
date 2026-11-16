"""K1 of the planted-label test (experiments/planted_k1.py) on synthetic sheets with known answers.

On a sheet that bends in one pattern Q, with an isotropic Gaussian chart centred on the anchor, a linear probe near
least squares reads the label (1/2) u^T H u with gain cos^2 of the Frobenius angle between H and Q, whatever the sign
of H: the synthetic study's result, which must come back through the code that runs on the galaxies."""

import numpy as np
import pytest
from _planted_sheet import at_angle, flat, orthonormal_patterns, patch, unit_sym

from curvyprobes.experiments import planted_k1 as k1
from curvyprobes.experiments import planted_labels as shared


TOY = k1.K1Config(alphas=(1e-8, 1.0), strong=(0, 3), weak=(3, 6), bands=((0, 3), (3, 6)), n_tenth=1)


def test_one_pattern_sheet_returns_the_cos_squared_law_and_ignores_the_sign():
    rng = np.random.default_rng(100)
    Q = unit_sym(rng, 3)
    X, T, _ = patch([Q], n=16000, seed=0)
    angles = (0.0, np.pi / 4, np.pi / 3, np.pi / 2)
    H = [at_angle(Q, t, rng) for t in angles]
    V = np.stack([flat(h) for h in H] + [-flat(H[1]), -flat(H[2])], axis=1)
    gain = k1.k1_at_anchor(X, T, V, np.ones(6), 0, TOY)["gain"][0]
    assert gain[0] == pytest.approx(1.0, abs=1e-6)
    assert gain[1] == pytest.approx(0.5, abs=0.06)  # seed-to-seed sd 0.035 at 4,000 points
    assert gain[2] == pytest.approx(0.25, abs=0.04)
    assert abs(gain[3]) < 0.02
    assert gain[4] == pytest.approx(gain[1], abs=1e-12) and gain[5] == pytest.approx(gain[2], abs=1e-12)


def _three_pattern_anchor(seed=0):
    rng = np.random.default_rng(200 + seed)
    patterns, V = orthonormal_patterns(rng, 3, 3)
    X, T, _ = patch(patterns, n=4000, seed=seed)
    s = np.array([3.0, 2.0, 1.0, 1e-3, 1e-3, 1e-3])
    return X, T, V, s


def test_a_sheet_reads_the_patterns_it_bends_in_and_none_of_the_others():
    X, T, V, s = _three_pattern_anchor()
    out = k1.k1_at_anchor(X, T, V, s, 0, TOY)
    assert np.allclose(out["gain"][0][:3], 1.0, atol=1e-6)
    assert np.all(np.abs(out["gain"][0][3:]) < 0.03)
    assert np.all(np.abs(out["r2_flat"]) < 0.03)  # a centred quadratic has no slope for the flat readout
    assert np.allclose(out["sigma_ratio"], s / 3.0)


def test_the_best_read_direction_lies_in_the_bending_patterns_and_the_worst_read_outside():
    out = k1.k1_at_anchor(*_three_pattern_anchor(1), 1, TOY)
    assert out["best"][0] > 0.99 and abs(out["worst"][0]) < 0.03
    assert out["share_best"][0] > 0.98 and out["share_worst"][0] < 0.05
    # a unit Hessian's height has variance s^4 / 2 on an isotropic Gaussian chart
    assert out["height_best"][0] == pytest.approx(1.0, abs=0.15) and out["height_worst"][0] == pytest.approx(1.0, abs=0.15)


def test_gains_from_the_error_gram_matrices_equal_gains_from_fitting_each_pattern_label():
    X, T, V, s = _three_pattern_anchor(2)
    cfg = k1.K1Config(alphas=(0.01, 1.0), strong=(0, 3), weak=(3, 6), bands=((0, 3), (3, 6)), n_tenth=1)
    out = k1.k1_at_anchor(X, T, V, s, 5, cfg)
    u = X @ T
    Y = shared.heights(u) @ V
    folds = shared.fold_ids(len(u), cfg.fold_seed, 5)
    flat_sse = ((Y - shared.affine_oof(u, Y, folds)) ** 2).sum(0)
    probe = shared.ridge_oof(X, Y, folds, cfg.alphas)
    ev = ~np.isin(folds, cfg.select_folds)
    for a in range(2):
        assert np.allclose(out["gain"][a], 1 - ((Y - probe[a]) ** 2).sum(0) / flat_sse, atol=1e-9)
        direct = 1 - ((Y - probe[a])[ev] ** 2).sum(0) / ((Y - shared.affine_oof(u, Y, folds))[ev] ** 2).sum(0)
        assert np.allclose(out["gain_eval"][a], direct, atol=1e-9)


def _fabricated(b=16, m=136, strong=(0.53, 0.37), weak=(0.38, 0.18), best=0.72, worst=-0.01, spread=0.01, seed=0):
    rng = np.random.default_rng(seed)
    gain = np.empty((b, 2, m))
    for a in range(2):
        gain[:, a] = weak[a] + spread * rng.standard_normal((b, m))
        gain[:, a, :16] += strong[a] - weak[a]
    one = lambda v: np.broadcast_to(v, (2,)) + spread * rng.standard_normal((b, 2))  # a value, or one per penalty
    per = {"gain": gain, "gain_eval": gain.copy(), "best": one(best), "worst": one(worst), "share_best": one(0.3),
           "share_worst": one(0.17), "height_best": one(1.0), "height_worst": one(0.2),
           "r2_flat": np.full((b, m), 0.4), "sigma_ratio": np.tile(np.linspace(1, 0.02, m), (b, 1))}  # fmt: skip
    W = np.random.default_rng(1).integers(0, 3, size=(200, b)).astype(float)
    return per, W


def _results(marks):
    return {m["id"]: m["result"] for m in marks}


def test_summary_marks_the_pilot_values_held_and_the_falsifier_not_met():
    per, W = _fabricated()
    row, marks = k1.k1_summary(per, W, np.arange(16), k1.K1Config())
    assert _results(marks) == {"K1-P1": "held", "K1-P2": "held", "K1-P3": "held", "K1-P4": "held", "K1-P5": "held",
                               "K1-P6": "held", "F1": "not met"}  # fmt: skip
    p = row["penalties"]
    assert p[0]["strong"]["median"] == pytest.approx(0.53, abs=0.01) and p[1]["weak"]["median"] == pytest.approx(0.18, abs=0.01)
    assert p[1]["contrast"]["value"] == pytest.approx(0.19, abs=0.01)
    lo, hi = p[1]["contrast"]["interval"]
    assert lo <= p[1]["contrast"]["value"] <= hi and lo > 0
    assert p[1]["contrast"]["share_anchors_strong_above_weak"] == 1.0
    assert len(p[0]["bands"]) == 8 and row["n_anchors"] == 16 and row["n_outside_pilot"] == 12
    assert row["chance_share"] == pytest.approx(16 / 136)


def test_summary_marks_failures_plainly():
    per, W = _fabricated(strong=(0.60, 0.20), weak=(0.38, 0.20), best=0.55, worst=0.10, spread=0.05)
    _, marks = k1.k1_summary(per, W, np.arange(16), k1.K1Config())
    got = _results(marks)
    assert got["K1-P1"] == "failed" and got["K1-P2"] == "held" and got["K1-P3"] == "failed"
    assert got["K1-P5"] == "failed" and got["K1-P6"] == "failed"
    assert got["F1"] == "met"  # the strong and weak bands read the same at the second penalty


def test_the_tenth_marks_read_the_first_penalty_and_the_falsifier_the_second():
    per, W = _fabricated(best=(0.72, 0.55), worst=(-0.01, 0.10))
    got = _results(k1.k1_summary(per, W, np.arange(16), k1.K1Config())[1])
    assert got["K1-P5"] == "held" and got["K1-P6"] == "held"
    per, W = _fabricated(best=(0.55, 0.72), worst=(0.10, -0.01))
    got = _results(k1.k1_summary(per, W, np.arange(16), k1.K1Config())[1])
    assert got["K1-P5"] == "failed" and got["K1-P6"] == "failed"
    # the bands separate at the first penalty only: the strength falsifier reads the second
    per, W = _fabricated(strong=(0.53, 0.18), weak=(0.38, 0.18), spread=0.05)
    assert _results(k1.k1_summary(per, W, np.arange(16), k1.K1Config())[1])["F1"] == "met"
    per, W = _fabricated(strong=(0.38, 0.37), weak=(0.38, 0.18), spread=0.05)
    assert _results(k1.k1_summary(per, W, np.arange(16), k1.K1Config())[1])["F1"] == "not met"


def test_constants_are_the_pre_registered_ones():
    cfg = k1.K1Config()
    assert cfg.alphas == (0.01, 10.0**-0.5) and cfg.fold_seed == 20261121 and cfg.n_folds == 5
    assert cfg.select_folds == (0, 1, 2) and cfg.strong == (0, 16) and cfg.weak == (100, 136) and cfg.n_tenth == 14
    assert cfg.bands == ((0, 1), (1, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 100), (100, 136))
    assert (shared.N_BLOCKS, shared.N_BOOT, shared.BOOT_SEED, shared.PILOT_STRIDE) == (32, 2000, 20261125, 4)
    assert k1.BAND_RANGES == {"K1-P1": ("strong", 0, 0.48, 0.58), "K1-P2": ("weak", 0, 0.33, 0.43),
                              "K1-P3": ("strong", 1, 0.32, 0.42), "K1-P4": ("weak", 1, 0.13, 0.23)}  # fmt: skip
    assert (k1.BEST_ABOVE, k1.WORST_BELOW) == (0.6, 0.05)
