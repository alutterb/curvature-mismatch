"""stats.py, Test 1: the G identities, the ratio of sums, the block bootstrap weights, E, the overlap_blocks copy."""
import numpy as np

from curvyprobes.geometry.ii_spectrum import sym_flatten
from curvyprobes.geometry.local_fit import ii_frames, traceless_projector
from curvyprobes.stats import alignment_terms, block_weights, excess, overlap_blocks, overlap_matrix, ratio_of_sums


def _frames(rng, b=3, D=30, d=4):
    J = rng.standard_normal((b, D, d))
    H = rng.standard_normal((b, D, d, d))
    H = 0.5 * (H + np.swapaxes(H, 2, 3))
    return ii_frames(J, H, rng.standard_normal((b, D)))["V"]


def _traceless_basis(d):
    P0 = traceless_projector(d)
    w, U = np.linalg.eigh(P0)
    return U[:, w > 0.5]  # (m, m0)


def test_g_over_a_basis_of_traceless_matrices_is_k_over_m0():
    rng = np.random.default_rng(0)
    V = _frames(rng)
    B = _traceless_basis(4)  # m0 = 9
    h = np.broadcast_to(B.T, (1, 3, 9, 10)).copy()
    t = alignment_terms(h, h, V, [2, 5, 9])
    for k in (2, 5, 9):
        pooled = t["num"][k].sum() / t["den"].sum()
        assert np.isclose(pooled, k / 9, atol=1e-12)


def test_g_is_one_inside_v_k_and_zero_outside_and_ignores_the_trace():
    rng = np.random.default_rng(1)
    V = _frames(rng)
    k = 3
    inside = V[:, :, 1]  # (b, m): a direction of V_3
    outside = V[:, :, 7]
    eye = sym_flatten(np.eye(4))
    h = np.stack([inside + 5.0 * eye, outside - 2.0 * eye], axis=1)[None]  # (1, b, 2, m)
    t = alignment_terms(h, h, V, [k])
    assert np.allclose(ratio_of_sums(t["num"][k], t["den"]), [1.0, 0.0], atol=1e-12)


def test_split_halves_enter_as_cross_products():
    rng = np.random.default_rng(2)
    V = _frames(rng)
    hA = rng.standard_normal((2, 3, 1, 10))
    t = alignment_terms(hA, -hA, V, [9])
    assert (t["den"] <= 0).all()


def test_ratio_of_sums_drops_nan_anchors_and_takes_weights():
    num = np.array([[1.0, 2.0], [np.nan, 1.0], [3.0, 1.0]])
    den = np.array([[2.0, 4.0], [1.0, 1.0], [2.0, 2.0]])
    assert np.allclose(ratio_of_sums(num, den), [4.0 / 4.0, 4.0 / 7.0])
    w = np.array([[1.0, 1.0, 1.0], [2.0, 0.0, 0.0]])
    assert np.allclose(ratio_of_sums(num, den, w), [[1.0, 4.0 / 7.0], [0.5, 0.5]])


def test_block_weights_resample_whole_blocks():
    blocks = np.array([0, 0, 1, 2, 2, 2])
    W = block_weights(blocks, 50, seed=3)
    assert W.shape == (50, 6)
    assert (W[:, 0] == W[:, 1]).all() and (W[:, 3] == W[:, 5]).all()
    assert np.allclose(W[:, [0, 2, 3]].sum(axis=1), 3)
    assert np.array_equal(W, block_weights(blocks, 50, seed=3))


def test_excess():
    assert np.isclose(excess(np.array(1.5), np.array([0.5, 1.0, 2.0])), 0.5)
    assert np.allclose(excess(np.array([1.0, 2.0]), np.array([[1.0, 1.0], [2.0, 4.0]])), [0.0, -1.0 / 3.0])


def test_overlap_blocks_equals_the_review_robustness_original():
    from curvyprobes.experiments.review_robustness import overlap_blocks as original  # imports torch

    rng = np.random.default_rng(4)
    neigh = np.stack([rng.choice(200, 40, replace=False) for _ in range(60)])
    ov = overlap_matrix(neigh)
    assert np.array_equal(overlap_blocks(ov, 8), original(ov, 8))


def test_haar_rotation_keeps_the_traceless_energy_and_averages_g_to_n0():
    from curvyprobes.geometry.local_fit import haar_matrices, haar_rotate

    rng = np.random.default_rng(5)
    V = _frames(rng)
    h = rng.standard_normal((1, 3, 1, 10))
    base = alignment_terms(h, h, V, [3])
    nums = []
    for _ in range(2000):
        hr = haar_rotate(h, haar_matrices(rng, 3, 4))
        t = alignment_terms(hr, hr, V, [3])
        assert np.allclose(t["den"], base["den"])
        nums.append(t["num"][3])
    assert np.allclose(np.mean(nums, axis=0) / base["den"], 3 / 9, atol=0.03)  # Sym2_0 is irreducible under O(d)
