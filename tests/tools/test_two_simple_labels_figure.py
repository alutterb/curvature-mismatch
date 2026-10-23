"""tools/animation/two_simple_labels_figure.py: a label linear along M keeps a curvature mismatch under OLS.

A label linear in the embedding has zero mismatch with infinite data; a label linear along M (zero Hessian along M)
keeps the mismatch -<beta_N, II>, beta the population OLS weight. No nonzero w is curvature-free on the ellipse arc,
and no linear readout fits the second label's values and curvature together.
"""
import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "animation"))
import probe_normal_split_animation as pns  # noqa: E402
import two_simple_labels_figure as tsl  # noqa: E402


def test_label_b_has_zero_hessian_along_m():
    # second differences in arc length of a function linear in s vanish
    s = np.linspace(0.5, pns.S_TOTAL - 0.5, 9)
    h = 1e-3
    fd = (tsl.label_b(s + h) - 2 * tsl.label_b(s) + tsl.label_b(s - h)) / h**2
    assert np.allclose(fd, 0.0, atol=1e-6) and np.allclose(tsl.hess_b(s), 0.0)


def test_label_a_mismatch_vanishes_with_infinite_data_label_b_does_not():
    wa, _ = tsl.population_ols("A")
    wb, _ = tsl.population_ols("B")
    assert np.allclose(wa, tsl.BETA_A, atol=1e-9)
    assert tsl.mismatch_rms(wa, "A") < 1e-8
    assert tsl.mismatch_rms(wb, "B") > 0.1


def test_more_data_shrinks_a_but_not_b():
    q = {k: tsl.sample_size_sweep(k, np.random.default_rng(3)) for k in "AB"}
    assert q["A"][-1, 1] < 0.1 * q["A"][0, 1]                    # A: estimation error, falls with N
    plateau = tsl.mismatch_rms(tsl.population_ols("B")[0], "B")
    assert abs(q["B"][-1, 1] - plateau) < 0.05 * plateau          # B: settles at the infinite-data value


def test_no_nonzero_w_is_curvature_free_on_m():
    assert tsl.smallest_curvature_gain() > 0.1


def test_no_linear_readout_fits_label_b_values_and_curvature_together():
    fa, fb = tsl.frontier("A"), tsl.frontier("B")
    assert np.hypot(fa[:, 0], fa[:, 1]).min() < 1e-6              # A: some w fits both exactly
    assert np.hypot(fb[:, 0], fb[:, 1]).min() > 0.05              # B: every w misses one or the other
