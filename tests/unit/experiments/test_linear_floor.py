"""experiments/linear_floor.py, the global split: the decomposition on a model with known m, R_Bayes and G, a
weakened flexible readout bounds G from below, out-of-fold predictions ignore their own fold's labels, the
learning-curve subsamples are nested and seeded, the curve fit, and the whitening invariance of near-OLS and G^."""

import numpy as np
import pytest

from curvyprobes.experiments import linear_floor as lf


SMALL = dict(n_boot=200, n_landmarks=300, gamma_c=(0.5, 1.0, 2.0), lam_k=(-4, -3, -2), n_pairs=500)


def _model(n=4000, p=5, gam=0.5, sig=0.3, seed=0):
    """y = beta.x + gam (x_1^2 - 1) + sig N(0, 1), x ~ N(0, I_p): m is linear plus a quadratic uncorrelated with every
    affine function, so G = gam^2 Var(x_1^2) = 2 gam^2 and R_Bayes = sig^2."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    y = X @ rng.standard_normal(p) + gam * (X[:, 0] ** 2 - 1) + sig * rng.standard_normal(n)
    return X, y, 2 * gam**2, sig**2


def test_the_split_recovers_known_terms():
    X, y, G, rb = _model()
    rec, sq = lf.global_split(X, y, 0.1, lf.Config(sizes=(800, 1600), n_seeds=2, **SMALL), 1)
    s = rec["split"]
    assert s["best_flex"] == "ols_krr"
    assert abs(s["R_lin"] - (rb + G)) < 0.05 * (rb + G) and abs(s["R_flex"] - rb) < 0.15 * rb, s
    assert abs(s["G_hat"] - G) < 0.06 * G
    for p in lf.PROBES:
        assert np.isclose(s[p]["excess"] + s[p]["floor"] + s[p]["noise_bound"], 1.0)
        assert abs(s[p]["excess"]) < 0.01
    iv = rec["interval"]
    assert iv["G_hat"][0] < G < iv["G_hat"][1] and iv["R_flex"][0] < s["R_flex"] < iv["R_flex"][1]
    assert set(s["G_hat_by_readout"]) == set(lf.FLEX + lf.PURE)
    c = rec["curve"]
    assert c["n"] == [800, 1600, 3200] and len(c["R_lin"]) == 3 and c["last_step"]["readout"] == "ols_krr"
    assert c["krr_half"]["n"] == 1600 and set(rec["by_fold"]) == set(sq)
    f0 = rec["fold0"]  # plan review F1: fold 0 alone, beside the pooled split
    # fold 0 alone has 800 rows, and its estimate moves with the BLAS thread count (0.4226 on one or three cores,
    # 0.4260 on two or four; review C), so 0.2 G leaves room (0.4226 is 0.155 G from G = 0.5)
    assert f0["n_rows"] == 800 and abs(f0["split"]["G_hat"] - G) < 0.2 * G
    assert np.isclose(sum(f0["split"]["alpha100"][k] for k in ("excess", "floor", "noise_bound")), 1.0)
    assert f0["interval"]["G_hat"][0] < f0["split"]["G_hat"] < f0["interval"]["G_hat"][1]


def test_a_weakened_flexible_readout_bounds_the_floor_from_below():
    X, y, G, _ = _model()
    weak = lf.Config(kernel=False, pure=False, knn_ks=(2000,), **SMALL)
    rec, _ = lf.global_split(X, y, 0.1, weak, 1, curve=False)
    assert rec["split"]["G_hat"] < 0.5 * G and "ols_krr" not in rec["split"]["mse"]


def test_out_of_fold_predictions_never_use_their_own_fold():
    X, y, _, _ = _model(n=2000)
    cfg = lf.Config(**SMALL)
    folds = lf.row_folds(np.isfinite(y), 5, 3)
    a = lf.out_of_fold(X, y, folds, 0.1, cfg, 1)
    y2 = y.copy()
    y2[folds == 0] = np.random.default_rng(9).standard_normal((folds == 0).sum())
    b = lf.out_of_fold(X, y2, folds, 0.1, cfg, 1)
    for name in a["pred"]:
        assert np.array_equal(a["pred"][name][folds == 0], b["pred"][name][folds == 0]), name
        assert not np.array_equal(a["pred"][name][folds == 1], b["pred"][name][folds == 1]), name


def test_first_fold_choices_are_reused():
    """cfg.choose "first_fold": the kernel ridge's (c, k) and the kNN k come from fold 0's inner CVs and are refitted
    at those choices in the other folds; pure_cv False: the pure kernel ridge uses the residual model's (c, k)."""
    X, y, _, _ = _model(n=2000)
    cfg = lf.Config(choose="first_fold", pure_cv=False, **SMALL)
    o = lf.out_of_fold(X, y, lf.row_folds(np.isfinite(y), 5, 3), 0.1, cfg, 1)
    c0 = o["choices"][0]
    assert all(c == c0 for c in o["choices"][1:]) and c0["krr_pure"] == c0["krr"]
    assert "cv_lu_fallbacks" in o["records"][0]["krr"] and "cv_lu_fallbacks" not in o["records"][1]["krr"]


def test_folds_and_subsamples():
    rows = np.ones(1003, dtype=bool)
    rows[::7] = False
    f = lf.row_folds(rows, 5, 0)
    assert (f[~rows] == -1).all() and np.bincount(f[rows]).tolist() == [172, 172, 172, 172, 171]
    assert np.array_equal(f, lf.row_folds(rows, 5, 0)) and not np.array_equal(f, lf.row_folds(rows, 5, 1))
    tr = np.flatnonzero(rows)
    sub = lf.subsamples(tr, (100, 300, 2000), 4)
    assert sorted(sub["sizes"]) == [100, 300] and sub["half"].size == tr.size // 2
    assert set(sub["sizes"][100]) <= set(sub["sizes"][300]) <= set(sub["half"]) <= set(tr)
    again = lf.subsamples(tr, (100, 300, 2000), 4)
    assert all(np.array_equal(sub["sizes"][n], again["sizes"][n]) for n in (100, 300))


def test_the_curve_fit():
    ns = np.array([10_000, 20_000, 40_000, 69_000])
    a, b = lf.curve_fit(ns, 2.0 + 300.0 / (ns - 769), 768)
    assert np.isclose(a, 2.0) and np.isclose(b, 300.0)


@pytest.mark.parametrize("label", ["mag_r", "photo_z"])
def test_primary_labels_are_two_of_four(label):
    assert label in lf.ALPHA_STAR and set(lf.ALPHA_STAR) == {"mag_r", "photo_z", "smooth_fraction", "stellar_mass"}
