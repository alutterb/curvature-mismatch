"""Unit tests for ``pu_manifold.physics_curvature_probe``, the Phase 9 statistics module: the controlled partial, the Freedman-Lane null and the p-value floor. Split from curvature-experiment/tests/test_physics_curvature_probe.py (P3 step 14)."""
from _helpers.paths import CE  # noqa: E402  (P3 step 14)
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(CE))
from pu_manifold import physics_curvature_probe as pcp  # noqa: E402
from pu_manifold import linear_probe  # noqa: E402
from curvyprobes import stats


ATOL_PARITY = 1e-3


def test_controlled_partial_reproduces_colleague_numbers():
    """Builds a 512-row synthetic table via a Gaussian copula whose correlation matrix was
    solved (offline, via scipy.optimize, against ``cross_split_curvature.partial_spearman``'s
    OWN formula, not a hand-derived approximation) to reproduce
    ``09-COLLEAGUE-REANALYSIS.md``'s published raw ``-0.4124`` and 3-control-controlled
    ``-0.2405`` values at d=16. The Cholesky factor below is that solved construction's fixed
    literal; this test itself performs no optimization; it is a golden-array replay."""
    n = 512
    seed = 20260902
    # Cholesky factor of the (nearest-PSD) 5x5 correlation matrix over
    # (K_H_cross, r2_G, log_knn_radius, local_label_variance, local_evaluation_count), solved so
    # that raw spearman(K_H_cross, r2_G) and cross_split_curvature.partial_spearman(K_H_cross,
    # r2_G, controls=[log_knn_radius, local_label_variance, local_evaluation_count]) land within
    # 1e-6 of the colleague's published -0.4124 / -0.2405 (09-COLLEAGUE-REANALYSIS.md).
    L = np.array(
        [
            [1.00000050e00, 0.00000000e00, 0.00000000e00, 0.00000000e00, 0.00000000e00],
            [-3.88734074e-01, 9.21350541e-01, 0.00000000e00, 0.00000000e00, 0.00000000e00],
            [7.99124856e-01, -3.40573434e-02, 6.00200434e-01, 0.00000000e00, 0.00000000e00],
            [-1.29725927e-04, -2.45341635e-05, 7.00928353e-04, 1.00000025e00, 0.00000000e00],
            [1.60176282e-04, 2.64183789e-04, -3.03714663e-04, 1.02129617e-04, 1.00000040e00],
        ]
    )
    rng = np.random.default_rng(seed)
    Zn = rng.normal(size=(n, 5)) @ L.T
    k_h_cross, r2_g, log_knn_radius, local_label_variance, local_evaluation_count = Zn.T

    from scipy.stats import spearmanr

    raw = float(spearmanr(k_h_cross, r2_g).statistic)
    controlled = stats.controlled_partial(
        k_h_cross, r2_g,
        np.column_stack([log_knn_radius, local_label_variance, local_evaluation_count]),
    )

    assert abs(raw - (-0.4124)) < ATOL_PARITY, f"raw={raw}"
    assert abs(controlled - (-0.2405)) < ATOL_PARITY, f"controlled={controlled}"


def test_freedman_lane_preserves_control_fit():
    """The FITTED component (the projection of ranked y onto the ranked-controls design) is
    unaffected by which permutation is drawn, proved two ways: (1) an RNG whose
    ``.permutation`` is the identity exactly reproduces rankdata(y) on the finite mask (fit +
    unpermuted residual = the original ranks, by construction); (2) a golden re-derivation of
    the colleague's own formula (PATTERNS.md's transcribed excerpt), run with an
    identically-seeded RNG, is bit-identical to physics_curvature_probe's own output."""
    from scipy.stats import rankdata

    rng_data = np.random.default_rng(10)
    n = 150
    y = rng_data.normal(size=n)
    Z = rng_data.normal(size=(n, 2))

    class _IdentityPermutationRNG:
        def permutation(self, arr):
            return np.asarray(arr)

    y2_identity = stats.freedman_lane_y(y, Z, _IdentityPermutationRNG())
    np.testing.assert_allclose(y2_identity, rankdata(y), rtol=0, atol=1e-10)

    def _golden(y, Z, rng):
        m = np.isfinite(y) & np.all(np.isfinite(Z), axis=1)
        yr = rankdata(y[m])
        Zr = np.column_stack([rankdata(Z[m, j]) for j in range(Z.shape[1])])
        A = np.column_stack([np.ones(int(m.sum())), Zr])
        fit = A @ np.linalg.lstsq(A, yr, rcond=None)[0]
        resid = yr - fit
        y2 = y.copy()
        y2[m] = fit + rng.permutation(resid)
        return y2

    seed = 20260902
    golden = _golden(y, Z, np.random.default_rng(seed))
    from_module = stats.freedman_lane_y(y, Z, np.random.default_rng(seed))
    np.testing.assert_allclose(golden, from_module, rtol=0, atol=1e-12)


def test_p_value_never_zero():
    null_draws = np.zeros(199)
    pv = stats.p_value_from_null(5.0, null_draws)
    assert pv["floor_reached"] is True
    assert pv["p_display"].startswith("< ")
    assert pv["p"] > 0.0

    null_draws2 = np.concatenate([np.full(50, 10.0), np.zeros(149)])
    pv2 = stats.p_value_from_null(5.0, null_draws2)
    assert pv2["floor_reached"] is False
    assert not pv2["p_display"].startswith("< ")
