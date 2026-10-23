"""probes/knn_regress.py: the neighbour means equal a direct computation, k is chosen by the inner CV, a fixed k skips
it, and the columns share one neighbour search."""

import numpy as np

from curvyprobes.probes import knn_regress as kn


def test_knn_means_match_a_direct_computation():
    rng = np.random.default_rng(0)
    Xr, Xq, r = rng.standard_normal((300, 4)), rng.standard_normal((20, 4)), rng.standard_normal((300, 2))
    got = kn.knn_means(Xr, r, Xq, (1, 5, 30), "euclidean")
    d = ((Xq[:, None] - Xr[None]) ** 2).sum(axis=2)
    order = np.argsort(d, axis=1)
    for j, k in enumerate((1, 5, 30)):
        assert np.allclose(got[:, :, j], r[order[:, :k]].mean(axis=1))
    cos = 1 - (Xq / np.linalg.norm(Xq, axis=1, keepdims=True)) @ (Xr / np.linalg.norm(Xr, axis=1, keepdims=True)).T
    oc = np.argsort(cos, axis=1)
    assert np.allclose(kn.knn_means(Xr, r, Xq, (7,), "cosine")[:, :, 0], r[oc[:, :7]].mean(axis=1))


def test_k_is_chosen_by_cv_and_a_fixed_k_skips_it():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (3000, 2))
    smooth = np.sin(3 * X[:, 0]) + 0.5 * rng.standard_normal(3000)  # noisy: a large k wins
    sharp = np.sin(25 * X[:, 0]) + 0.01 * rng.standard_normal(3000)  # sharp: a small k wins
    out = kn.fit_predict(X[:2500], np.stack([smooth, sharp], axis=1)[:2500], X[2500:], "euclidean", 5, 0)
    assert out["k"][0] >= 50 and out["k"][1] <= 10, out["k"]
    assert len(out["cv_mse"]) == 2 and len(out["cv_mse"][0]) == len(kn.KS)
    fixed = kn.fit_predict(
        X[:2500], np.stack([smooth, sharp], axis=1)[:2500], X[2500:], "euclidean", 5, 0, k_fixed=out["k"]
    )
    assert fixed["cv_mse"] is None and np.array_equal(fixed["pred"], out["pred"])
    single = kn.fit_predict(X[:2500], sharp[:2500], X[2500:], "euclidean", 5, 0)
    assert single["k"] == [out["k"][1]] and np.allclose(single["pred"][:, 0], out["pred"][:, 1])
