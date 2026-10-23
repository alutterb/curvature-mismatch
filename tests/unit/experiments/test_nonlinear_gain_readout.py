"""experiments/nonlinear_gain.py: the readouts of a direction, the per-anchor gain, the target gate."""
import numpy as np
import pytest
from _gain_sheet import CFG, GainSheet

from curvyprobes.experiments import nonlinear_gain as ng


@pytest.fixture(scope="module")
def direction():
    sh = GainSheet(1)
    y = sh.planted_label()
    rows = np.isfinite(y)
    sets = ng.label_sets(sh.frozen["part"], sh.sub, rows, 0, 0)
    ro = ng.readouts(sh.inputs(y), sets, 0.1, CFG, CFG.seed + 100)
    return sh, y, sets, ro


def test_the_kernel_gains_where_the_curvature_was_planted(direction):
    sh, y, sets, ro = direction
    rec = ro["record"]
    assert rec["r2_target"]["kr"] > rec["r2_target"]["star"] + 0.01  # headroom over the alpha* probe
    assert rec["n_readout"] + rec["n_target"] == int((sh.frozen["part"] == 1).sum())
    V = np.full(sh.a.size, 1.0)
    t = ng.anchor_targets(y, ro["pred"], sets["target"], sh.panel["indices"], V, float(np.var(y)), CFG.min_target)
    ok = np.isfinite(t["dmse"])
    assert ok.sum() > 50 and (t["n"][ok] >= CFG.min_target).all()
    assert np.mean(t["dmse"][ok & sh.planted]) > 3 * abs(np.mean(t["dmse"][ok & ~sh.planted]))
    assert np.allclose(t["dr2"][ok], t["dmse"][ok]) and np.allclose(t["dr2_global"][ok], t["dmse"][ok] / np.var(y))


def test_readouts_read_only_the_readout_rows(direction):
    """Changing the feature part's and the target set's labels leaves the readouts' predictions unchanged."""
    sh, y, sets, ro = direction
    y2 = y.copy()
    y2[~sets["readout"]] += 1.0
    ro2 = ng.readouts(sh.inputs(y2), sets, 0.1, CFG, CFG.seed + 100)
    for k in ro["pred"]:
        assert np.allclose(ro["pred"][k], ro2["pred"][k], equal_nan=True)


def test_the_target_gate():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200)
    good = {(e, j): x + 0.1 * rng.standard_normal(200) for e in (0, 1) for j in (0, 1)}
    noise = {(e, j): rng.standard_normal(200) for e in (0, 1) for j in (0, 1)}
    assert ng.target_gate(good)["ok"] and not ng.target_gate(noise)["ok"]
    assert len(ng.target_gate(good)["rho_by_feature_part"]) == 2
