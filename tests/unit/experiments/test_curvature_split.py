"""experiments/curvature_split.py: the frozen partition and halves, the cross-fitted norm against the naive one, and
the spec's synthetic-sheet checks (a planted field outside the span reads its share; a linear label reads L near 1
under a heavily shrunk probe and leaves no energy at near-OLS)."""
import numpy as np
import pytest
from _split_sheet import CFG, K_PANEL, Sheet, stack

from curvyprobes.experiments import curvature_split as ks
from curvyprobes.stats import block_weights, split_energies


@pytest.fixture(scope="module")
def sheet():
    return Sheet()


def test_the_partition_and_the_halves(sheet):
    fz, idx = sheet.frozen, sheet.panel["indices"]
    part = fz["part"]
    assert abs(int(part.sum()) - part.size // 2) <= 1
    S, b = CFG.n_splits, idx.shape[0]
    assert fz["halves"].shape[:4] == (2, S, b, 2)
    for p in (0, 1):
        for a in (0, 17, b - 1):
            mine = idx[a][part[idx[a]] == p]
            for s in range(S):
                A, B = (fz["halves"][p, s, a, j] for j in (0, 1))
                A, B = A[A >= 0], B[B >= 0]
                assert A.size == B.size == mine.size // 2 and not set(A) & set(B)
                assert set(A) | set(B) <= set(mine)
    assert fz["rings"].shape == (b, CFG.k_ring - K_PANEL) and int(fz["ring_panel_mismatch"]) == 0
    assert not set(fz["rings"][3]) & set(idx[3])
    assert np.unique(fz["blocks"]).size == CFG.n_blocks and fz["halvings"].shape == (CFG.n_halvings, CFG.n_blocks)
    ov = ks.eval_overlap(fz, np.ones(b, bool), sheet.X.shape[0], CFG)
    assert ov["cross_part"] == 0.0 and ov["same_part"] > 0.05  # what the partition removes


def _paired(diff, nb):
    W = block_weights(np.arange(nb), 1000, seed=3)
    return np.percentile(W @ diff, [1.25, 98.75])


def test_the_cross_fitted_norm_is_unbiased_where_the_naive_one_is_not(sheet):
    """Noise of sd 0.005 on the label, then on the targets of the B fits: the paired block-bootstrap interval of
    xf - (noise-free) holds 0, the naive norm's lies above it. (Planning scan: 10 of 10 noise seeds, at sd 0.003,
    0.005 and 0.01.)"""
    rng = np.random.default_rng(100)
    y0 = sheet.label(sigma=0.0)
    clean, _, _ = sheet.sums(y0)
    noisy, _, _ = sheet.sums(y0 + 0.005 * rng.standard_normal(y0.size))
    ref = stack(clean, 0, "sn").sum(axis=0)
    lo, hi = _paired(stack(noisy, 0, "s").sum(axis=0) - ref, CFG.n_blocks)
    assert lo < 0 < hi
    assert _paired(stack(noisy, 0, "sn").sum(axis=0) - ref, CFG.n_blocks)[0] > 0
    T = sheet.X + 0.005 * rng.standard_normal(sheet.X.shape)
    noisy_B, _, _ = sheet.sums(y0, T=T)

    def q(z, key):
        return np.einsum("d,pbde,e->b", sheet.c, stack(z, 0, key), sheet.c)

    lo, hi = _paired(q(noisy_B, "G") - q(clean, "Gn"), CFG.n_blocks)
    assert lo < 0 < hi
    assert _paired(q(noisy_B, "Gn") - q(clean, "Gn"), CFG.n_blocks)[0] > 0


def test_a_planted_field_outside_the_span_reads_its_share(sheet):
    """y = c.x + kappa g, g's Hessian orthogonal to every column of B_a: U is g's share of the probe residual's
    noise-free energy (w_curv = c exactly), within 0.05, full and traceless."""
    y = sheet.label()
    z, _, _ = sheet.sums(y)
    clean, _, _ = sheet.sums(sheet.label(sigma=0.0))
    W = sheet.probes(y, 100.0)
    for v in (0, 1):
        U = ks.shares(sheet.split(z, W, v))["U"][0, 0]
        num = den = 0.0
        for hv, e, half in ks.combos(CFG):
            test = np.flatnonzero(sheet.frozen["halvings"][hv] != half)
            en = split_energies(clean[1 - e]["G"][v][test].sum(0), clean[1 - e]["r"][v][test].sum(0),
                                clean[1 - e]["s"][v][test].sum(), W[e, 0], sheet.c)
            num, den = num + en["U"], den + en["E"]
        assert 0.3 < num / den < 0.7 and abs(U - num / den) < 0.05, (v, U, num / den)


def test_a_linear_label_reads_l_near_one_under_a_shrunk_probe_and_nothing_at_near_ols(sheet):
    """y = c.x + noise of sd 0.001 (planning scan: L in 0.96-1.03, |U| and the near-OLS energies below 0.012 for 10 of
    10 noise seeds)."""
    y = sheet.X @ sheet.c + 0.001 * np.random.default_rng(200).standard_normal(sheet.X.shape[0])
    z, _, _ = sheet.sums(y)
    for v in (0, 1):
        shrunk = ks.shares(sheet.split(z, sheet.probes(y, 1e9), v))
        assert abs(shrunk["L"][0, 0] - 1.0) < 0.05 and abs(shrunk["U"][0, 0]) < 0.05
        ols = sheet.split(z, sheet.probes(y, None), v)
        E_label = shrunk["E"][0, 0]  # a probe near 0 leaves the label's whole curvature
        for k in ("E", "U", "L"):
            assert abs(ols[k].sum()) / E_label < 0.02, (v, k)
