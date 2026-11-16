"""The review checks' statistics (experiments/review_checks_summary.py) on inputs with known answers: the quintile
contrast, the weighted median and Spearman of the block bootstrap, and the full-sample row of every statistic."""

import numpy as np
from scipy.stats import spearmanr

from curvyprobes.experiments import review_checks_summary as rs


def _boot(n, n_boot=50, seed=0):
    rng = np.random.default_rng(seed)
    blocks = np.arange(n) % 5
    draws = rng.integers(0, 5, size=(n_boot, 5))
    return rs.Boot(np.stack([np.bincount(r, minlength=5) for r in draws])[:, blocks])


def test_contrast_counts_wins_in_the_misaligned_and_aligned_quintiles():
    sel = np.arange(100, dtype=float)
    outcome = np.where(sel < 20, -1.0, 1.0)  # t = 0 wins exactly in the bottom quintile
    outcome[95] = -1.0  # and once in the top quintile
    c = rs.contrast(_boot(100), sel, outcome)
    assert np.isclose(c["misaligned"][0], 1.0) and np.isclose(c["aligned"][0], 0.05)
    assert np.isclose(c["boot"][0], 0.95) and np.isclose(c["base"][0], 0.21)
    flipped = rs.contrast(_boot(100), -sel, outcome, high_is_misaligned=True)
    assert np.isclose(flipped["boot"][0], 0.95)


def test_weighted_median_and_spearman_reduce_to_the_plain_ones_at_unit_weights():
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal((2, 101))
    boot = _boot(101)
    m = np.ones(101, dtype=bool)
    assert np.isclose(boot.median(a, m)[0], np.median(a))
    even = np.ones(100, dtype=bool)
    assert np.isclose(_boot(100).median(a[:100], even)[0], np.median(a[:100]))  # the two middle values averaged
    assert np.isclose(boot.spearman(a, a + b)[0], spearmanr(a, a + b)[0])
    assert np.all(np.isfinite(boot.spearman(a, a + b)))


def test_summary_reads_the_full_sample_from_row_zero():
    v = np.concatenate([[0.5], np.linspace(0.0, 1.0, 201)])
    s = rs.summary(v)
    assert s["value"] == 0.5 and np.isclose(s["lo"], 0.025) and np.isclose(s["hi"], 0.975)
