"""experiments/nonlinear_gain.py: the a/b sub-split, three disjoint label sets per direction, features that only read
the feature part's labels, the feature gate on a pure-noise feature."""
import numpy as np
import pytest
from _gain_sheet import CFG, GainSheet

from curvyprobes.experiments import curvature_split as cs
from curvyprobes.experiments import nonlinear_gain as ng


@pytest.fixture(scope="module")
def sheet():
    return GainSheet(1)


def _features(sh, y):
    inp = sh.inputs(y)
    W, b0 = cs.fit_probes(inp, sh.frozen["part"], 0.1)
    Q = np.linalg.qr(sh.J)[0]
    return ng.feature_pass(inp, Q, sh.frozen, sh.panel, sh.panel["knn"], W[:, 0], b0[:, 0], CFG, W[:, 1], b0[:, 1])


def test_the_sub_split_and_the_three_label_sets_are_disjoint(sheet):
    part, sub = sheet.frozen["part"], sheet.sub
    for p in (0, 1):
        n_p = (part == p).sum()
        assert abs(int(((part == p) & (sub == 1)).sum()) - n_p // 2) <= 1
    assert np.array_equal(sub, ng.freeze_subsplit(part, CFG))
    rows = np.ones(part.size, bool)
    for e, j in ng.directions():
        s = ng.label_sets(part, sub, rows, e, j)
        assert not (s["feature"] & s["readout"]).any() and not (s["feature"] & s["target"]).any()
        assert not (s["readout"] & s["target"]).any() and (s["feature"] | s["readout"] | s["target"]).all()
    assert len(ng.directions()) == 4


def test_features_read_only_the_feature_part(sheet):
    """Changing every label outside P_0 (the readout and target sets of directions (0, j)) leaves P_0's features."""
    y = sheet.planted_label()
    f = _features(sheet, y)
    y2 = y.copy()
    other = sheet.frozen["part"] == 1
    y2[other] = np.random.default_rng(5).standard_normal(other.sum())
    f2 = _features(sheet, y2)
    v = f["valid"] & f2["valid"]
    assert v.sum() > 50 and np.array_equal(f["feats"][0, v], f2["feats"][0, v])
    assert not np.allclose(f["feats"][1, v], f2["feats"][1, v])


def test_the_feature_gate(sheet):
    """The planted label's curvature feature is reliable across parts; a linear label plus noise has a pure-noise
    curvature feature and fails the gate."""
    g = ng.feature_gate(_features(sheet, sheet.planted_label()))
    assert g["ok"] and g["rho_P0_P1"] > 0.8 and set(g["reliability"]) == set(ng.FEATURES)
    noise = ng.feature_gate(_features(sheet, sheet.linear_label()))
    assert not noise["ok"] and abs(noise["rho_P0_P1"]) < 0.3
    assert set(noise["clipped"]) == {"curv_resid", "curv_resid_traceless"} and len(noise["ties"]["count"]) == 2
