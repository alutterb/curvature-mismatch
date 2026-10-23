"""data/surrogates.py (Test 1): the near-OLS split, the kNN graph, heat diffusion, the surrogate fields."""
import numpy as np

from curvyprobes.data.surrogates import heat_diffuse, knn_graph, knn_indices, near_ols, surrogate_fields


def _cloud(seed=0, n=400, D=6):
    rng = np.random.default_rng(seed)
    return rng, rng.standard_normal((n, D))


def test_near_ols_recovers_beta_and_leaves_an_orthogonal_residual():
    rng, X = _cloud()
    b = rng.standard_normal(6)
    y = 2.0 + X @ b + 0.1 * np.sin(3 * X[:, 0])
    rows = rng.random(400) > 0.2
    out = near_ols(X, y[:, None], rows)
    assert np.allclose(out["beta"][:, 0], b, atol=0.05)
    r = out["resid"][:, 0]
    assert np.isnan(r[~rows]).all() and np.isfinite(r[rows]).all()
    design = np.column_stack([np.ones(rows.sum()), X[rows]])
    assert np.abs(design.T @ r[rows]).max() / rows.sum() < 1e-6  # the ridge leaves lam * beta ~ 1e-7


def test_knn_graph_is_symmetric_without_self_loops():
    _, X = _cloud()
    knn = knn_indices(X, 5)
    assert knn.shape == (400, 5) and (knn != np.arange(400)[:, None]).all()
    W = knn_graph(knn)
    assert (W != W.T).nnz == 0
    assert W.diagonal().sum() == 0
    assert (np.asarray(W.sum(axis=1)).ravel() >= 5).all()


def test_heat_diffusion_keeps_constants_and_smooths():
    rng, X = _cloud()
    W = knn_graph(knn_indices(X, 5))
    xi = rng.standard_normal((400, 3))
    assert np.allclose(heat_diffuse(W, xi, 0.0), xi)
    assert np.allclose(heat_diffuse(W, np.ones((400, 1)), 5.0), 1.0)

    def roughness(f):
        i, j = W.nonzero()
        return ((f[i] - f[j]) ** 2).sum(axis=0) / (f**2).sum(axis=0)

    assert (roughness(heat_diffuse(W, xi, 2.0)) < 0.5 * roughness(xi)).all()


def test_surrogate_fields_copy_the_mask_drop_the_linear_part_and_are_seeded():
    rng, X = _cloud()
    W = knn_graph(knn_indices(X, 5))
    rows = rng.random(400) > 0.3
    F = surrogate_fields(X, W, rows, 1.0, 4, seed=7)
    assert F.shape == (400, 4)
    assert np.isnan(F[~rows]).all() and np.isfinite(F[rows]).all()
    assert np.abs(near_ols(X, np.nan_to_num(F), rows)["beta"]).max() < 1e-6
    assert np.array_equal(F, surrogate_fields(X, W, rows, 1.0, 4, seed=7), equal_nan=True)
    assert not np.allclose(F, surrogate_fields(X, W, rows, 1.0, 4, seed=8))


def test_readout_link_recovers_a_curved_link_and_keeps_a_straight_one():
    from curvyprobes.data.surrogates import readout_link

    rng = np.random.default_rng(9)
    K = rng.standard_normal(5000)
    rows = rng.random(5000) > 0.1
    g = readout_link(K, K + 0.5 * K**2 + 0.3 * rng.standard_normal(5000), rows)
    assert np.isnan(g[~rows]).all()
    inside = rows & (np.abs(K) < 2)
    assert np.abs(g[inside] - (K + 0.5 * K**2)[inside]).max() < 0.1
    straight = readout_link(K, 2.0 * K + 1.0, rows)
    assert np.allclose(straight[rows], 2.0 * K[rows] + 1.0, atol=1e-10)
