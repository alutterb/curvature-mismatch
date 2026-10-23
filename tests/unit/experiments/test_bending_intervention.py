"""experiments/bending_intervention.py: the solvers, the freeze (development rows only), the calibration, the on-data
controls (and their stop), the known-target floor, the paired contrasts and bootstrap, the readings, and the run end
to end on a synthetic cloud."""

import json

import numpy as np
import pytest

from curvyprobes.experiments import bending_intervention as bi
from curvyprobes.geometry import bending as bd
from curvyprobes.geometry.decoder import geometry_from_arrays


def synth(n=3000, D=12, d=2, b=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, D)) * np.linspace(1.0, 0.2, D)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    y1 = X @ rng.standard_normal(D) + 0.05 * rng.standard_normal(n)
    y2 = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + 0.05 * rng.standard_normal(n)
    y2[rng.choice(n, 200, replace=False)] = np.nan
    J = rng.standard_normal((b, D, d))
    H = rng.standard_normal((b, D, d, d))
    H = H + H.transpose(0, 1, 3, 2)
    return X, {"mag_r": y1, "photo_z": y2}, geometry_from_arrays(J, H, X[:b]), np.arange(b)


ST = bi.Settings(n_boot=400, boot_chunk=100, lc_draws=2, fwl_rows=1000)


def test_ols_handles_the_zero_column_and_matches_fwl():
    X, Y, _, _ = synth()
    fz = bi.freeze(X, Y, ST)
    dev, test = fz["dev"], fz["test"]
    y = Y["mag_r"][dev]
    f0 = bi.ols_fit(bi.design(X[dev], fz, 0, 0.0), y)
    assert f0["n_dropped"] == 1 and f0["rank"] == X.shape[1] + 1
    direct = bi.ols_fit(X[dev], y)
    assert np.abs(bi.ols_predict(direct, X[test]) - bi.ols_predict(f0, bi.design(X[test], fz, 0, 0.0))).max() < 1e-10
    for beta in (0.0, 1.0):
        k = bi.kappa_of(fz, 1, beta)
        f = bi.ols_fit(bi.design(X[dev], fz, 1, beta), y)
        got = bi.fwl_predict(X[dev] - fz["mu"], y, X[test] - fz["mu"], fz["V"][1], k)
        assert np.abs(got - bi.ols_predict(f, bi.design(X[test], fz, 1, beta))).max() < 1e-10


def test_the_freeze_reads_development_rows_only():
    X, Y, _, _ = synth()
    fz = bi.freeze(X, Y, ST)
    assert fz["n_cohort"] == 2800 and fz["dev"].size == 2240 and np.intersect1d(fz["dev"], fz["test"]).size == 0
    assert np.isfinite(Y["photo_z"][fz["test"]]).all()
    for j in range(bi.N_DIR):
        assert fz["V"][j, np.argmax(np.abs(fz["V"][j]))] > 0 and np.isclose(np.linalg.norm(fz["V"][j]), 1.0)
    X2, Y2 = X.copy(), {k: v.copy() for k, v in Y.items()}
    X2[fz["test"]] = np.roll(X2[fz["test"]], 1, axis=1)
    Y2["mag_r"][fz["test"]] = 1e6
    fz2 = bi.freeze(X2, Y2, ST)
    for key in ("mu", "V", "sigma"):
        assert np.array_equal(fz[key], fz2[key])
    assert fz["practical"] == fz2["practical"] and bi.frozen_sha(fz) == bi.frozen_sha(fz2)


def test_the_calibration_reproduces_the_handoff():
    cal = bi.calibration()
    assert cal["ok"]
    for r in cal["arc"]:
        assert abs(r["G"] - r["want"]) < 1e-12 and abs(r["eq12"] - r["G"]) < 1e-12
    assert all(r["floor_u"] < 1e-20 and r["floor_t"] > 0 for r in cal["null"])


def test_the_on_data_controls_pass_and_stop_a_wrong_inverse(tmp_path, monkeypatch):
    X, Y, geo, anchors = synth()
    fz = bi.freeze(X, Y, ST)
    ctl = bi.controls(X, Y, fz, geo, ST)
    assert ctl["ok"] and all(r["ok"] for r in ctl["zero_dose_known_target"])
    monkeypatch.setattr(bd, "unbend", lambda Z, mu, v, k: mu + Z[:, :-1])  # forgets the arc
    assert not bi.controls(X, Y, fz, geo, ST)["ok"]
    with pytest.raises(SystemExit, match="section 8 control"):
        bi.run(X, Y, geo, anchors, tmp_path, ST)
    assert (tmp_path / "controls.json").exists() and not (tmp_path / "real_label_effects.csv").exists()


def test_the_known_target_floor():
    X, Y, _, _ = synth()
    fz = bi.freeze(X, Y, ST)
    kt = bi.known_targets(X, fz, ST)
    assert len(kt) == bi.N_DIR * len(bi.BETAS)
    for r in kt:
        assert r["null_floor"] < 1e-20 and r["rescue_mse"] < 1e-20
        if r["beta"] == 0.0:
            assert r["pool_floor"] < 1e-20 and not r["positive"]
        else:
            assert r["positive"] and r["pool_floor"] > 1e-6
    f = [r["pool_floor"] for r in kt if r["direction"] == 1]
    assert f[1] < f[2] < f[3]


def test_the_bootstrap_resamples_all_conditions_together():
    rng = np.random.default_rng(3)
    a = rng.standard_normal(500)
    draws = bi.bootstrap({"x": a, "y": a.copy(), "z": 2 * a}, bi.Settings(n_boot=300, boot_chunk=70))
    assert np.array_equal(draws["x"], draws["y"]) and np.allclose(draws["z"], 2 * draws["x"])


def test_the_readings():
    p = 0.01
    assert bi.contrast_reading(-1.0, -0.1, -0.5, 1.0, [1.0, 1.0], p) == "improves"
    assert bi.contrast_reading(0.1, 1.0, 0.5, 0.4, [0.5, 0.5], p) == "harm survives"
    assert bi.contrast_reading(0.1, 1.0, 0.5, 0.4, [0.3, 0.4], p) == "harm survives"  # grows with n
    assert bi.contrast_reading(0.001, 1.0, 0.005, 0.4, [0.5, 0.5], p) == "small (detectable)"
    assert bi.contrast_reading(0.1, 1.0, 0.5, 0.001, [0.5, 0.5], p) == "harm disappears with tuning or sample size"
    assert bi.contrast_reading(0.1, 1.0, 0.5, 0.4, [1.2, 0.8], p) == "harm disappears with tuning or sample size"
    assert bi.contrast_reading(0.1, 1.0, 0.5, 0.4, [0.6, 0.55], p) == "harm survives"  # shrinks less than SHRINK
    assert bi.contrast_reading(-0.1, 1.0, 0.5, 0.4, [0.5, 0.5], p) == "small or uncertain"
    pos = {1: True, 2: True, 3: False}
    assert bi.overall_rows(pos, {(1, "a"): "harm survives", (2, "a"): "improves"}) == [1, 3, 5]
    assert bi.overall_rows(pos, {(3, "a"): "harm survives", (2, "a"): "small or uncertain"}) == [5]  # unpaired harm
    assert bi.overall_rows({1: True}, {(1, "a"): "small (detectable)", (1, "b"): "small or uncertain"}) == [2]


def test_the_run_end_to_end(tmp_path):
    X, Y, geo, anchors = synth()
    rec = bi.run(X, Y, geo, anchors, tmp_path, ST, provenance={"x": 1})
    for f in (
        "frozen_config.json",
        "frozen_config.npz",
        "controls.json",
        "known_target_floor.csv",
        "real_label_effects.csv",
        "learning_curves.csv",
        "geometry_checks.csv",
        "bending.json",
    ):
        assert (tmp_path / f).exists(), f
    assert rec["controls_ok"] and rec["provenance"] == {"x": 1} and len(rec["readings"]) == bi.FAMILY
    assert json.loads((tmp_path / "frozen_config.json").read_text())["frozen_sha256"] == rec["frozen_sha256"]
    lines = (tmp_path / "real_label_effects.csv").read_text().splitlines()
    assert len(lines) == 1 + 2 * bi.N_DIR * 3 * 2  # readouts x directions x positive doses x labels
    geo_lines = (tmp_path / "geometry_checks.csv").read_text().splitlines()
    assert len(geo_lines) == 1 + len(anchors) * bi.N_DIR * len(bi.BETAS)


def test_the_command_is_registered():
    from curvyprobes import cli

    assert cli.COMMANDS["bending"][0] == "curvyprobes.experiments.bending_intervention"
    with pytest.raises(SystemExit) as e:
        bi.main(["--help"])
    assert e.value.code == 0
