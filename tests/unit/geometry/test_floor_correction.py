"""The analytic noise-floor correction (theory reports A and B, P1/P3; report B's synth_estimators design): on a
known-quadratic label plus homoscedastic noise, in an anisotropic chart with a non-identity metric at the paper's
p/n (d = 16, n = 2,048), the homoscedastic and HC2 corrected squared norms are unbiased for ||h||_W^2, HC3
over-corrects, and the corrected norm's variance is below the single-split cross-fit product's; and the SSE
decomposition is exact."""

import numpy as np
import pytest

from curvyprobes.geometry.algebra import (
    floor_correction,
    g_inner,
    gnorm_gram,
    local_floors,
    local_quadratics,
    metric_norms,
    quad_design,
    sse_blocks,
    sse_blocks_from_residuals,
    sym_basis,
    unpack_sym,
)
from curvyprobes.probes.panels import knn_panel


D, N, R = 16, 2048, 240
COND, NOISE_TO_QUAD_VAR = 20.0, 7.0


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    scales = np.geomspace(1.0, 1.0 / COND, D)
    U = rng.standard_normal((N, D)) * scales * 0.1
    Q = rng.standard_normal((D, D))
    ginv = Q @ Q.T / D + np.eye(D)
    H = rng.standard_normal((D, D))
    H = 0.5 * (H + H.T) * 4.0
    grad = rng.standard_normal(D)
    m = 0.3 + U @ grad + 0.5 * np.einsum("ni,ij,nj->n", U, H, U)
    sigma = np.sqrt(np.var(0.5 * np.einsum("ni,ij,nj->n", U, H, U)) * NOISE_TO_QUAD_VAR)
    return rng, U, ginv, H, m, sigma


def test_gram_matches_metric_norms_and_inner():
    rng, U, ginv, H, m, sigma = _scene(1)
    W = gnorm_gram(ginv, sym_basis(D))
    iu, ju = np.triu_indices(D)
    h = H[iu, ju]
    assert np.allclose(h @ W @ h, metric_norms(H[None], ginv[None])["fro"][0] ** 2)
    K = rng.standard_normal((D, D))
    K = K + K.T
    assert np.allclose(h @ W @ K[iu, ju], g_inner(H[None], K[None], ginv[None])[0])
    assert np.allclose(unpack_sym(h, D), H)


def _hc3_floor(A, W, y, coef):
    CAt = np.linalg.inv(A.T @ A) @ A.T
    M = CAt[1 + D :]
    one_minus = 1.0 - np.einsum("ij,ji->i", A, CAt)
    r = y - A @ coef
    return float((r**2 / one_minus**2 * np.einsum("qn,qn->n", M, W @ M)).sum())


def test_corrected_norms_unbiased_hc3_over_corrects_variance_below_single_split_crossfit():
    rng, U, ginv, H, m, sigma = _scene(2)
    A = quad_design(U)
    W = gnorm_gram(ginv, sym_basis(D))
    truth = float(metric_norms(H[None], ginv[None])["fro"][0] ** 2)
    perm = rng.permutation(N)
    iA, iB = perm[: N // 2], perm[N // 2 :]
    est = {k: [] for k in ("plain", "hom", "hc2", "hc3", "xfit")}
    for _ in range(R):
        y = m + sigma * rng.standard_normal(N)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        fc = floor_correction(A, y, coef, W, D)
        est["plain"].append(fc["hess_sq"])
        est["hom"].append(fc["hess_sq"] - fc["floor_hom"])
        est["hc2"].append(fc["hess_sq"] - fc["floor_hc2"])
        est["hc3"].append(fc["hess_sq"] - _hc3_floor(A, W, y, coef))
        hA = np.linalg.lstsq(A[iA], y[iA], rcond=None)[0][1 + D :]
        hB = np.linalg.lstsq(A[iB], y[iB], rcond=None)[0][1 + D :]
        est["xfit"].append(float(hA @ W @ hB))
    e = {k: np.array(v) for k, v in est.items()}
    floor = e["plain"].mean() - truth
    assert floor > 0.5 * truth
    se = e["hom"].std() / np.sqrt(R)
    assert abs(e["hom"].mean() - truth) < 3 * se + 0.02 * truth
    assert abs(e["hc2"].mean() - truth) < 3 * se + 0.02 * truth
    assert e["hc3"].mean() < truth - 0.05 * floor
    assert abs(e["xfit"].mean() - truth) < 3 * e["xfit"].std() / np.sqrt(R) + 0.02 * truth
    assert e["hom"].var() < 0.8 * e["xfit"].var() and e["hc2"].var() < 0.8 * e["xfit"].var()


def _rss(B, t):
    c = np.linalg.lstsq(B, t, rcond=None)[0]
    return float(((t - B @ c) ** 2).sum())


def test_sse_blocks_match_independent_references_and_quadratic_probe_has_no_off_quadratic_part():
    rng, U, ginv, H, m, sigma = _scene(3)
    A = quad_design(U)
    y = m + sigma * rng.standard_normal(N)
    K = rng.standard_normal((D, D))
    yhat_quadratic = 0.1 + U @ rng.standard_normal(D) + 0.5 * np.einsum("ni,ij,nj->n", U, K + K.T, U)
    yhat = yhat_quadratic + 0.3 * np.sin(U[:, 0] / 0.02)
    sb = sse_blocks(A, D, y, yhat)
    v = y - yhat
    sse = float(v @ v)
    rss_y, rss_h, rss_v = _rss(A, y), _rss(A, yhat), _rss(A, v)
    rss_lin, rss_const = _rss(A[:, : 1 + D], v), float(((v - v.mean()) ** 2).sum())
    expect = {
        "sse": sse,
        "label_resid": rss_y / sse,
        "probe_offquad": rss_h / sse,
        "cross": (rss_v - rss_y - rss_h) / sse,
        "const": (sse - rss_const) / sse,
        "lin": (rss_const - rss_lin) / sse,
        "quad": (rss_lin - rss_v) / sse,
        "label_resid_over_sst": rss_y / float(((y - y.mean()) ** 2).sum()),
    }
    for k, val in expect.items():
        assert sb[k] == pytest.approx(val, rel=1e-9, abs=1e-12), k
    assert sb["probe_offquad"] > 0.01 and sb["quad"] > 0 and sb["lin"] > 0
    r_y = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    r_h = yhat - A @ np.linalg.lstsq(A, yhat, rcond=None)[0]
    for k, val in sse_blocks_from_residuals(A, D, y, yhat, r_y, r_h).items():
        assert sb[k] == pytest.approx(val, rel=1e-9, abs=1e-12), k
    sq = sse_blocks(A, D, y, yhat_quadratic)
    assert (
        abs(sq["probe_offquad"]) < 1e-9 and 0 < sq["label_resid_over_sst"] <= 1.0 and sq["label_resid"] <= 1.0 + 1e-12
    )


def test_local_floors_reproduces_local_quadratics_fit_and_mask_per_anchor():
    rng = np.random.default_rng(7)
    n, b, k, d = 6000, 24, 400, 3
    X = rng.uniform(-1.0, 1.0, (n, d))
    y = 0.2 + X @ rng.standard_normal(d) + (X**2).sum(axis=1) + 0.1 * rng.standard_normal(n)
    y[rng.choice(n, n // 5, replace=False)] = np.nan  # a label with NaN rows, as photo_z and stellar_mass
    yhat = np.where(
        np.isfinite(y), y + 0.3 * rng.standard_normal(n), np.nan
    )  # out-of-fold shape: NaN exactly where y is
    a = np.sort(rng.choice(n, b, replace=False))
    neigh = knn_panel(X, a, k)["indices"]
    Q = rng.standard_normal((d, d))
    G = np.broadcast_to(Q @ Q.T / d + np.eye(d), (b, d, d)).copy()
    geo = {"J": np.broadcast_to(np.eye(d), (b, d, d)).copy(), "ginv": G, "g": np.linalg.inv(G)}
    min_finite = (
        320  # about the mean finite count per anchor (400 neighbours, a fifth NaN), so some anchors are skipped
    )
    lq = local_quadratics(X, a, neigh, geo, {"y": y}, min_finite)
    lf = local_floors(X, a, neigh, geo, {"y": (y, yhat)}, min_finite)["y"]
    plain_sq = metric_norms(lq["hess"]["y"], G)["fro"] ** 2
    skipped = ~np.isfinite(lq["hess"]["y"][:, 0, 0])
    assert 0 < skipped.sum() < b
    np.testing.assert_array_equal(np.isnan(lf["hess_sq"]), skipped)
    np.testing.assert_allclose(lf["hess_sq"][~skipped], plain_sq[~skipped], rtol=1e-10)
    assert np.all(lf["floor_hc2"][~skipped] > 0) and np.all(lf["sse"][~skipped] > 0)
