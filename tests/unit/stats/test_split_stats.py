"""stats.py, curvature split: balanced block halvings, the lambda rule of the best-matching map, the split identity."""
import numpy as np
import pytest

from curvyprobes.stats import balanced_halvings, curv_fit, lambda_grid, split_energies


def test_halvings_balance_anchor_counts_and_are_seeded():
    rng = np.random.default_rng(0)
    sizes = np.concatenate([[54, 40, 33], rng.integers(1, 25, 29)])
    blocks = np.repeat(np.arange(32), sizes)
    H = balanced_halvings(blocks, 10, 0.10, seed=5)
    assert H.shape == (10, 32) and set(np.unique(H)) == {0, 1}
    for side in H:
        n0 = sizes[side == 0].sum()
        assert abs(n0 - blocks.size / 2) <= 0.10 * blocks.size / 2
    assert np.array_equal(H, balanced_halvings(blocks, 10, 0.10, seed=5))
    assert len({tuple(s ^ s[0]) for s in H}) == 10  # distinct, a halving and its mirror counted once
    with pytest.raises(ValueError, match="distinct balanced halvings"):
        balanced_halvings(np.repeat([0, 1], [90, 10]), 1, 0.10, seed=0)


def _sums(rng, nb=12, D=6, m=10, noise=0.0):
    """Per-block sums of a field H_a = B_a c + U_a over 4 anchors per block, B and H with independent half noise."""
    c = rng.standard_normal(D)
    Gb, rb, sb = np.zeros((nb, D, D)), np.zeros((1, nb, D)), np.zeros((1, nb))
    for j in range(nb):
        for _ in range(4):
            B = rng.standard_normal((m, D))
            H = B @ c + 0.3 * rng.standard_normal(m)
            BA, BB = B + noise * rng.standard_normal((2, m, D))
            HA, HB = H + noise * rng.standard_normal((2, m))
            Gb[j] += 0.5 * (BA.T @ BB + BB.T @ BA)
            rb[0, j] += 0.5 * (BA.T @ HB + BB.T @ HA)
            sb[0, j] += HA @ HB
    return c, Gb, rb, sb


def test_curv_fit_recovers_the_reachable_map_and_picks_lambda_by_held_out_loss():
    rng = np.random.default_rng(1)
    c, Gb, rb, sb = _sums(rng, noise=0.3)
    train = np.arange(12)
    fit = curv_fit(Gb, rb, sb, train, train % 4, list(range(-8, 3)))
    assert fit["v"].shape == (1, 6) and np.isfinite(fit["loss"][0, fit["k"][0]])
    assert np.allclose(fit["grid"], lambda_grid(Gb.sum(0), list(range(-8, 3))))
    assert np.abs(fit["v"][0] - c).max() < 0.15
    G = Gb.sum(0)
    assert np.allclose((G + fit["lam"][0] * np.eye(6)) @ fit["v"][0], rb[0].sum(0))


def test_curv_fit_refuses_lambdas_that_leave_g_indefinite():
    rng = np.random.default_rng(2)
    c, Gb, rb, sb = _sums(rng)
    u = np.ones(6) / np.sqrt(6)
    Gb[0] -= 2000.0 * np.outer(u, u)  # one block makes the cross-fitted Gram indefinite; its trace stays positive
    fit = curv_fit(Gb, rb, sb, np.arange(12), np.arange(12) % 4, list(range(-8, 3)))
    e = np.linalg.eigvalsh(Gb.sum(0))
    assert e[0] < 0 and np.trace(Gb.sum(0)) > 0 and e[0] + fit["lam"][0] > 0
    assert np.isinf(fit["loss"][0, fit["grid"] + e[0] <= 0]).all() and fit["k"][0] == 10  # the grid's top edge


def test_the_split_is_exact_under_the_symmetric_cross_fit():
    """U + L + X = 1 to 1e-10, for any w, wc and noisy halves."""
    rng = np.random.default_rng(3)
    _, Gb, rb, sb = _sums(rng, noise=1.0)
    G, r, s = Gb.sum(0), rb[0].sum(0), sb[0].sum()
    w = rng.standard_normal((5, 6))
    wc = rng.standard_normal((3, 1, 6))
    en = split_energies(G, r, s, w, wc)
    assert en["E"].shape == (3, 5)
    assert np.abs((en["U"] + en["L"] + en["X"]) / en["E"] - 1.0).max() < 1e-10
    one = split_energies(G, r, s, w[0], w[0])
    assert np.isclose(one["U"], one["E"]) and one["L"] == 0.0 and one["X"] == 0.0
