"""geometry/local_fit.py (curvature split): the per-anchor half fits, their linearity in the target, the decoder
basis and the local-PCA frames."""
import numpy as np

from curvyprobes.geometry.ii_spectrum import sym_flatten
from curvyprobes.geometry.local_fit import (
    analytic_hessians,
    anchor_fits,
    decoder_basis,
    ii_frames,
    local_fit,
    local_pca_frames,
)


def _cloud(seed=0, n=3000, D=12, d=3):
    rng = np.random.default_rng(seed)
    Z = rng.uniform(-1.0, 1.0, (n, d))
    M = rng.standard_normal((d + d * d, D))
    X = np.concatenate([Z, np.einsum("ni,nj->nij", Z, Z).reshape(n, -1)], axis=1) @ M
    X += 0.01 * rng.standard_normal(X.shape)
    Q = np.linalg.qr(rng.standard_normal((D, d)))[0]
    return rng, X, Q


def test_anchor_fits_equal_local_fit_with_padding_and_a_mask():
    rng, X, Q = _cloud()
    y = np.sin(X[:, 0]) + X[:, 1] * X[:, 2]
    ok = rng.random(X.shape[0]) > 0.2
    halves = np.stack([rng.choice(X.shape[0], 300, replace=False) for _ in range(4)])
    padded = np.concatenate([halves, -np.ones((4, 20), np.int64)], axis=1)
    T = np.stack([y, X[:, 3]], axis=1)
    got = anchor_fits(X, T, ok, 7, Q, padded, min_rows=20)
    Tm = np.where(ok[:, None], T, np.nan)
    for j in range(4):
        want = local_fit(X, np.array([7]), halves[j][None], Q[None], Tm, min_rows=20)["hess"][0]
        assert np.allclose(got[j], want, rtol=0, atol=1e-10 * np.abs(want).max())


def test_the_fit_is_linear_in_the_target():
    """B v = F(v.x) and F(y - c.x) = F(y) - B c to 1e-8 (relative): the identity the split rests on."""
    rng, X, Q = _cloud(1)
    y = np.cos(2 * X[:, 0]) * X[:, 4]
    ok = np.isfinite(y)
    halves = np.stack([rng.choice(X.shape[0], 400, replace=False) for _ in range(2)])
    B = anchor_fits(X, X, ok, 3, Q, halves, 20)  # (2, D, m)
    c = rng.standard_normal(X.shape[1])
    Fc = anchor_fits(X, (X @ c)[:, None], ok, 3, Q, halves, 20)[:, 0]
    Bc = np.einsum("hdm,d->hm", B, c)
    assert np.abs(Fc - Bc).max() / np.abs(Bc).max() < 1e-8
    Fy = anchor_fits(X, y[:, None], ok, 3, Q, halves, 20)[:, 0]
    Fr = anchor_fits(X, (y - X @ c)[:, None], ok, 3, Q, halves, 20)[:, 0]
    assert np.abs(Fr - (Fy - Bc)).max() / np.abs(Fy - Bc).max() < 1e-8


def test_a_thin_half_is_nan():
    rng, X, Q = _cloud(2)
    ok = np.zeros(X.shape[0], bool)
    ok[:12] = True  # 12 finite rows < max(20, 10 + 8)
    out = anchor_fits(X, X[:, :2], ok, 0, Q, np.arange(400)[None], 20)
    assert np.isnan(out).all()


def test_decoder_basis_is_analytic_hessians_at_the_identity():
    rng = np.random.default_rng(3)
    J = rng.standard_normal((5, 9, 3))
    H = rng.standard_normal((5, 9, 3, 3))
    H = 0.5 * (H + np.swapaxes(H, 2, 3))
    want = np.swapaxes(analytic_hessians(J, H, np.eye(9)), 0, 1)
    assert np.allclose(decoder_basis(J, H), want, atol=1e-12)
    assert np.allclose(ii_frames(J, H, rng.standard_normal((5, 9)))["Q"][0].T @ np.linalg.qr(J[0])[0], np.eye(3))


def test_local_pca_frames_span_the_plane_of_a_flat_patch():
    rng = np.random.default_rng(4)
    basis = np.linalg.qr(rng.standard_normal((10, 2)))[0]
    X = rng.standard_normal((500, 2)) @ basis.T + 1e-6 * rng.standard_normal((500, 10))
    Q = local_pca_frames(X, np.arange(500)[None], 2)[0]
    assert np.allclose(Q.T @ Q, np.eye(2), atol=1e-12)
    assert np.allclose(Q @ Q.T @ basis, basis, atol=1e-5)
    assert sym_flatten(np.eye(2)).shape == (3,)
