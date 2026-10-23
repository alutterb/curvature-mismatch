"""experiments/curvature_split.py: Test 1's panel read only, the new frozen split, the command line."""
import numpy as np
import pytest

from curvyprobes.experiments import curvature_split as ks
from curvyprobes.experiments.curvature_capacity import Inputs, sha256_bytes
from curvyprobes.probes.panels import knn_panel
from curvyprobes.storage.records import sha256_file

CFG = ks.Config(n_halvings=2, n_blocks=4, k_ring=60, balance=0.5)


def _small(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 3))
    a = np.arange(0, 300, 30)
    inp = Inputs(X, X[:, 0], a, np.zeros((10, 3, 2)), np.zeros((10, 3, 2, 2)), X[a])
    pan = knn_panel(X, a, 40)
    panel = {"indices": pan["indices"], "distances": pan["distances"], "anchor_idx": a,
             "x_sha256": np.array(sha256_bytes(X)), "k_panel": np.array(2048)}
    path = tmp_path / "frozen_panel.npz"
    np.savez(path, **panel)
    return inp, panel, path


def test_test1_panel_is_read_only_and_checked(tmp_path):
    inp, panel, path = _small(tmp_path)
    with pytest.raises(SystemExit, match="sha256 .* != expected 4426c659"):
        ks.load_test1_panel(path, inp)
    got, sha = ks.load_test1_panel(path, inp, want_sha=sha256_file(str(path)))
    assert sha == sha256_file(str(path)) and np.array_equal(got["indices"], panel["indices"])
    other = Inputs(inp.X + 1e-9, inp.y, inp.anchor_idx, inp.J, inp.Hess, inp.image)
    with pytest.raises(SystemExit, match="other anchors or another X"):
        ks.load_test1_panel(path, other, want_sha=sha)


def test_the_split_is_frozen_once_and_then_only_read(tmp_path):
    inp, panel, _ = _small(tmp_path)
    path = tmp_path / "frozen_split.npz"
    f1, sha1 = ks.load_or_freeze_split(path, inp, panel, "p" * 64, CFG)
    assert f1["halves"].shape[:4] == (2, CFG.n_splits, 10, 2) and f1["rings"].shape == (10, 20)
    assert not (tmp_path / "frozen_split.tmp.npz").exists()
    f2, sha2 = ks.load_or_freeze_split(path, inp, panel, "p" * 64, CFG)
    assert sha1 == sha2 and all(np.array_equal(f1[k], f2[k]) for k in f1)
    with pytest.raises(SystemExit, match="another X"):
        ks.load_or_freeze_split(path, Inputs(inp.X + 1e-9, inp.y, inp.anchor_idx, inp.J, inp.Hess, inp.image),
                                panel, "p" * 64, CFG)
    with pytest.raises(SystemExit, match="other anchors"):
        ks.load_or_freeze_split(path, Inputs(inp.X, inp.y, inp.anchor_idx + 1, inp.J, inp.Hess, inp.image),
                                panel, "p" * 64, CFG)
    with pytest.raises(SystemExit, match="another Test 1 panel"):
        ks.load_or_freeze_split(path, inp, panel, "q" * 64, CFG)


def test_the_command_rejects_another_label():
    with pytest.raises(SystemExit):
        ks.main(["--label", "smooth_fraction", "--out", "unused"])
