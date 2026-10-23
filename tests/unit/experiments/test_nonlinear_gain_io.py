"""experiments/nonlinear_gain.py: ksplit's frozen split read only, the frozen a/b sub-split, the command line."""
import numpy as np
import pytest

from curvyprobes.experiments import nonlinear_gain as ng
from curvyprobes.experiments.curvature_capacity import Inputs, sha256_bytes
from curvyprobes.storage.records import sha256_file


def _small(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 3))
    a = np.arange(0, 300, 30)
    inp = Inputs(X, X[:, 0], a, np.zeros((10, 3, 2)), np.zeros((10, 3, 2, 2)), X[a])
    part = np.zeros(300, dtype=np.int64)
    part[rng.permutation(300)[150:]] = 1
    frozen = {"part": part, "anchor_idx": a, "x_sha256": np.array(sha256_bytes(X)), "panel_sha256": np.array("p" * 64)}
    path = tmp_path / "frozen_split.npz"
    np.savez(path, **frozen)
    return inp, frozen, path


def test_ksplit_split_is_read_only_and_checked(tmp_path):
    inp, frozen, path = _small(tmp_path)
    with pytest.raises(SystemExit, match="sha256 .* != expected 9b2d4df2"):
        ng.load_ksplit_split(path, inp, "p" * 64)
    sha = sha256_file(str(path))
    got, s = ng.load_ksplit_split(path, inp, "p" * 64, want_sha=sha)
    assert s == sha and np.array_equal(got["part"], frozen["part"])
    with pytest.raises(SystemExit, match="another Test 1 panel"):
        ng.load_ksplit_split(path, inp, "q" * 64, want_sha=sha)
    other = Inputs(inp.X + 1e-9, inp.y, inp.anchor_idx, inp.J, inp.Hess, inp.image)
    with pytest.raises(SystemExit, match="other anchors or another X"):
        ng.load_ksplit_split(path, other, "p" * 64, want_sha=sha)


def test_the_sub_split_is_frozen_once_and_then_only_read(tmp_path):
    inp, frozen, _ = _small(tmp_path)
    path, cfg = tmp_path / "frozen_subsplit.npz", ng.Config()
    s1, sha1 = ng.load_or_freeze_subsplit(path, inp, frozen, "k" * 64, cfg)
    s2, sha2 = ng.load_or_freeze_subsplit(path, inp, frozen, "k" * 64, cfg)
    assert sha1 == sha2 and np.array_equal(s1, s2) and not (tmp_path / "frozen_subsplit.tmp.npz").exists()
    with pytest.raises(SystemExit, match="another ksplit split"):
        ng.load_or_freeze_subsplit(path, inp, frozen, "j" * 64, cfg)
    with pytest.raises(SystemExit, match="another X"):
        ng.load_or_freeze_subsplit(path, Inputs(inp.X + 1e-9, inp.y, inp.anchor_idx, inp.J, inp.Hess, inp.image),
                                   frozen, "k" * 64, cfg)
    with pytest.raises(SystemExit, match="other anchors"):
        ng.load_or_freeze_subsplit(path, Inputs(inp.X, inp.y, inp.anchor_idx + 1, inp.J, inp.Hess, inp.image),
                                   frozen, "k" * 64, cfg)


def test_the_command_rejects_another_label():
    with pytest.raises(SystemExit):
        ng.main(["--label", "smooth_fraction", "--out", "unused"])
