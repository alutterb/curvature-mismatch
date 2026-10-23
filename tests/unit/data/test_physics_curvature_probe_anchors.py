"""Unit tests for ``pu_manifold.physics_curvature_probe``, the Phase 9 statistics module: the anchor draw. Split from curvature-experiment/tests/test_physics_curvature_probe.py (P3 step 14)."""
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
from curvyprobes.data import sampling


def test_anchor_indices_disjoint_and_sorted():
    idx = sampling.anchor_indices(
        n_rows=1000, split_seed=1, holdout_fraction=0.2, n_anchors=64, anchor_seed=2
    )
    assert np.intersect1d(idx["anchor_idx"], idx["train_idx"]).size == 0
    assert np.all(idx["anchor_idx"][:-1] < idx["anchor_idx"][1:])
    assert np.array_equal(idx["anchor_idx"], np.unique(idx["anchor_idx"]))
    assert np.all(np.isin(idx["anchor_idx"], idx["holdout_idx"]))


def test_anchor_indices_stable_across_d():
    """anchor_indices depends on no fitted model; calling it twice with the same
    split/anchor parameters (as would happen once per d in a d-sweep) is bit-for-bit
    identical."""
    kwargs = dict(n_rows=1000, split_seed=1, holdout_fraction=0.2, n_anchors=64, anchor_seed=2)
    idx_d16 = sampling.anchor_indices(**kwargs)
    idx_d20 = sampling.anchor_indices(**kwargs)
    assert np.array_equal(idx_d16["anchor_idx"], idx_d20["anchor_idx"])
    assert np.array_equal(idx_d16["train_idx"], idx_d20["train_idx"])
    assert np.array_equal(idx_d16["holdout_idx"], idx_d20["holdout_idx"])


def test_anchor_indices_boundary_pool_sizes():
    # n_rows=100, holdout_fraction=0.1 -> round(100*0.1) = 10 holdout rows.
    idx_equal = sampling.anchor_indices(
        n_rows=100, split_seed=1, holdout_fraction=0.1, n_anchors=10, anchor_seed=2
    )
    assert idx_equal["anchor_idx"].shape[0] == 10
    assert np.array_equal(idx_equal["anchor_idx"], idx_equal["holdout_idx"])

    with pytest.raises(ValueError, match="anchor_indices"):
        sampling.anchor_indices(n_rows=100, split_seed=1, holdout_fraction=0.1, n_anchors=11, anchor_seed=2)
