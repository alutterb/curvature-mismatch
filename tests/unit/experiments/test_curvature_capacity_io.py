"""experiments/curvature_capacity.py (Test 1): the input sha refusal, the frozen panel, the command line."""
import argparse

import numpy as np
import pytest

from curvyprobes.experiments import curvature_capacity as cc


def test_load_inputs_refuses_a_file_with_another_sha(tmp_path):
    bad = tmp_path / "x.parquet"
    bad.write_bytes(b"not the embeddings")
    a = argparse.Namespace(parquet_path=str(bad), label_table=str(bad), geometry=str(bad))
    with pytest.raises(SystemExit, match="sha256 .* != expected 398f2b31"):
        cc.load_inputs(a)


def test_the_panel_is_frozen_once_and_then_only_read(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 5))
    inp = cc.Inputs(X, X[:, 0], np.arange(0, 300, 30), np.zeros((10, 5, 2)), np.zeros((10, 5, 2, 2)), X[:10])
    cfg = cc.Config(k_panel=40, n_splits=2, graph_k=4)
    path = tmp_path / "frozen_panel.npz"
    p1, sha1 = cc.load_or_freeze_panel(path, inp, cfg)
    assert p1["splits"].shape == (2, 10, 2, 20) and p1["knn"].shape == (300, 4)
    for s in range(2):  # the halves partition the panel
        both = np.sort(np.concatenate([p1["splits"][s, :, 0], p1["splits"][s, :, 1]], axis=1), axis=1)
        assert np.array_equal(both, np.sort(p1["indices"], axis=1))
    p2, sha2 = cc.load_or_freeze_panel(path, inp, cfg)
    assert sha1 == sha2 and all(np.array_equal(p1[k], p2[k]) for k in p1)
    assert not (tmp_path / "frozen_panel.tmp.npz").exists()
    other = cc.Inputs(X + 1e-9, X[:, 0], inp.anchor_idx, inp.J, inp.Hess, inp.image)
    with pytest.raises(SystemExit, match="another X"):
        cc.load_or_freeze_panel(path, other, cfg)
    moved = cc.Inputs(X, X[:, 0], inp.anchor_idx + 1, inp.J, inp.Hess, inp.image)
    with pytest.raises(SystemExit, match="other anchors"):
        cc.load_or_freeze_panel(path, moved, cfg)


def test_the_command_rejects_another_label():
    with pytest.raises(SystemExit):
        cc.main(["--label", "smooth_fraction", "--out", "unused"])
