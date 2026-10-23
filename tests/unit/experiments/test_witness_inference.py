"""experiments/witness_inference.py: the held-out affine witness test (handoff eqs 8-10), the variance-fraction bound,
binomial flags, weighted local outcomes, the test-B bootstrap, VIFs and the decision rows (handoff section 8)."""

import numpy as np
import scipy.sparse as sp

from curvyprobes.experiments import witness_inference as wi


def data(seed: int, n: int = 300, D: int = 10, signal: float = 0.0, hetero: bool = True):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, D))
    f = X[:, 0] ** 2 + 0.5 * rng.standard_normal(n)
    scale = 1.0 + (np.abs(X[:, 1]) if hetero else 0.0)
    y = 0.2 + X @ rng.standard_normal(D) + signal * f + scale * rng.standard_normal(n)
    return X, f, y


def test_hc3_matches_the_explicit_sandwich():
    X, f, y = data(0, signal=0.3)
    Xa = np.column_stack([np.ones(len(y)), X, f])
    G = np.linalg.inv(Xa.T @ Xa)
    beta = G @ Xa.T @ y
    e = y - Xa @ beta
    lev = np.einsum("ij,jk,ik->i", Xa, G, Xa)
    V = G @ Xa.T @ np.diag((e / (1 - lev)) ** 2) @ Xa @ G
    t = wi.witness_test(wi.affine_space(X), f, y, 0.05, 0.05)
    assert np.isclose(t["se_hc3"], np.sqrt(V[-1, -1]), rtol=1e-10)
    assert np.isclose(t["alpha"], beta[-1], rtol=1e-10)


def test_alpha_is_the_augmented_lstsq_coefficient():
    X, f, y = data(1, signal=0.3)
    t = wi.witness_test(wi.affine_space(X), f, y, 0.05, 0.05)
    assert t["alpha_lstsq_diff"] < 1e-12 and t["orth_max"] < 1e-10


def test_witness_test_survives_duplicate_columns():
    X, f, y = data(2, signal=0.3)
    X[:, 4] = X[:, 3]
    aff = wi.affine_space(X)
    assert aff.rank == X.shape[1]  # intercept + D - 1 independent columns
    assert np.isclose(aff.lev.sum(), aff.rank, atol=1e-8)
    t = wi.witness_test(aff, f, y, 0.05, 0.05)
    assert t["orth_max"] < 1e-10 and t["alpha_lstsq_diff"] < 1e-10
    assert np.isclose(t["lev_aug_sum"], aff.rank + 1, atol=1e-8)


def test_bound_is_zero_when_the_interval_covers_zero_and_never_exceeds_the_plugin():
    X, f, _ = data(3)
    y0 = np.random.default_rng(30).standard_normal(len(f))
    t0 = wi.witness_test(wi.affine_space(X), f, y0, 0.05, 0.05)
    assert t0["ci"][0] <= 0 <= t0["ci"][1] and t0["L_lo"] == 0.0
    X, f, y = data(4, n=2000, signal=2.0)
    t = wi.witness_test(wi.affine_space(X), f, y, 0.05, 0.05)
    assert 0 < t["L_lo"] <= t["L_hat"] and t["sign"] == 1


def test_noiseless_bound_never_exceeds_the_oracle_floor():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((800, 6))
    m = X[:, 0] ** 2 + np.sin(X[:, 1])
    m = m - m.mean()
    Phi = np.column_stack([np.ones(len(m)), X])
    oracle = np.mean((m - Phi @ np.linalg.lstsq(Phi, m, rcond=None)[0]) ** 2)
    aff = wi.affine_space(X)
    for f in (X[:, 0] ** 2, X[:, 2] * X[:, 3], rng.standard_normal(len(m)), m):
        t = wi.witness_test(aff, f, m, 0.05, 0.05)
        assert t["L_hat"] <= oracle + 1e-12
    assert np.isclose(wi.witness_test(aff, m, m, 0.05, 0.05)["L_hat"], oracle, rtol=1e-10)


def test_fraction_bound_is_below_the_point_and_zero_at_alpha_zero():
    X, f, y = data(6, n=2000, signal=2.0)
    t = wi.witness_test(wi.affine_space(X), f, y, 0.00625, 0.00625)
    fb = wi.fraction_bound(t, 0.00625, 0.003125, 0.003125)
    assert 0 < fb["frac_lo"] <= fb["frac_hat"] and fb["varY_hi"] > np.var(y)
    X, f, _ = data(7)
    t0 = wi.witness_test(wi.affine_space(X), f, np.random.default_rng(70).standard_normal(len(f)), 0.00625, 0.00625)
    assert wi.fraction_bound(t0, 0.00625, 0.003125, 0.003125)["frac_lo"] == 0.0
    w = wi.witness_tests(wi.affine_space(X), f, np.random.default_rng(71).standard_normal(len(f)))
    assert set(w) == {"primary", "fraction", "descriptive95"}


def test_hc3_null_size_is_near_nominal():
    rng = np.random.default_rng(8)
    n, D = 2000, 20
    X = rng.standard_normal((n, D))
    f = X[:, 0] ** 2 + X[:, 1] * X[:, 2]
    aff = wi.affine_space(X)
    for hetero in (False, True):
        scale = 1.0 + (np.abs(X[:, 3]) if hetero else 0.0)
        rej = 0
        for _ in range(2000):
            y = X[:, 5] + scale * rng.standard_normal(n)
            t = wi.witness_test(aff, f, y, 0.05, 0.05, check_lstsq=False)
            rej += int(not (t["ci"][0] <= 0 <= t["ci"][1]))
        assert 0.035 <= rej / 2000 <= 0.065


def test_binomial_flag():
    assert not wi.binomial_flag(5, 100, 0.05)["flag"]
    assert wi.binomial_flag(13, 100, 0.05)["flag"]
    r = wi.binomial_flag(5, 100, 0.05)
    assert r["cp_lo"] < 0.05 < r["cp_hi"] and r["rate"] == 0.05


def test_weighted_outcomes_match_a_loop():
    rng = np.random.default_rng(9)
    S = sp.csr_matrix((rng.random((8, 500)) < 0.3).astype(float))
    e, y = rng.standard_normal(500), rng.standard_normal(500)
    w = rng.integers(0, 3, 500).astype(float)
    got = wi.local_outcomes(S, e, y, w)
    for a in range(8):
        idx = np.repeat(np.flatnonzero(S[a].toarray()[0]), w[S[a].toarray()[0] > 0].astype(int))
        assert np.isclose(got["mse"][a], np.mean(e[idx] ** 2))
        assert np.isclose(got["var"][a], np.var(y[idx]))
        assert np.isclose(got["r2"][a], 1 - np.mean(e[idx] ** 2) / np.var(y[idx]))
    assert np.array_equal(got["count"], np.asarray(S.sum(1)).ravel())


def test_bootstrap_association_is_conditional_on_fixed_x_and_reproducible():
    rng = np.random.default_rng(10)
    b, n = 40, 3000
    S = sp.csr_matrix((rng.random((b, n)) < 0.1).astype(float))
    e, y = rng.standard_normal(n), rng.standard_normal(n)
    x, Z = rng.standard_normal(b), rng.standard_normal((b, 2))
    keep = np.ones(b, bool)
    keep[0] = False
    x0, Z0 = x.copy(), Z.copy()
    r1 = wi.bootstrap_association(S, e, y, x, Z, keep, 50, 7, 0.0125)
    r2 = wi.bootstrap_association(S, e, y, x, Z, keep, 50, 7, 0.0125)
    assert np.array_equal(r1["draws"], r2["draws"]) and np.array_equal(x, x0) and np.array_equal(Z, Z0)
    out = wi.local_outcomes(S, e, y, None)
    assert np.isclose(r1["rho"], wi.partial_rho(x[keep], out["r2"][keep], Z[keep]))
    assert r1["lower"] <= r1["upper"]


def test_partial_rho_masks_non_finite_and_returns_nan_on_failure():
    rng = np.random.default_rng(11)
    x, r2, Z = rng.standard_normal(30), rng.standard_normal(30), rng.standard_normal((30, 2))
    r2[3] = np.nan
    assert np.isfinite(wi.partial_rho(x, r2, Z))
    assert np.isnan(wi.partial_rho(x, r2, x[:, None]))


def test_vif_flags_collinear_columns():
    rng = np.random.default_rng(12)
    a = rng.standard_normal(200)
    Z = np.column_stack([a, a + 1e-3 * rng.standard_normal(200), rng.standard_normal(200)])
    v = wi.vif(Z)
    assert v[0] > 30 and v[2] < 2


def test_decision_rows_cover_the_table():
    assert wi.decision_rows({"floor_pos": True, "assoc_neg": True, "controls_ok": True}) == [1]
    assert wi.decision_rows({"floor_pos": True}) == [2]
    assert wi.decision_rows({"assoc_neg": True}) == [3]
    assert wi.decision_rows({"train_norm_large": True}) == [4]
    assert wi.decision_rows({"assoc_gone_after_common": True}) == [5]
    assert wi.decision_rows({"restricted_only": True}) == [6]
    assert 7 in wi.decision_rows({"floor_pos": True, "alpha_negative": True})
    assert 8 in wi.decision_rows({"null_inflated": True})
    assert wi.decision_rows({"power_poor": True}) == [9]
    assert wi.decision_rows({"other_label_differs": True}) == [10]
