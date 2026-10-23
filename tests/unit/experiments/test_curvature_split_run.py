"""experiments/curvature_split.py: the readings, the secondary metric, the cost of matching and the end-to-end run on
the synthetic sheet (missing labels, both variants, the decoder link and the local-PCA sensitivity)."""
import numpy as np
import pytest
from dataclasses import replace

from _split_sheet import CFG, Sheet

from curvyprobes.experiments import curvature_split as ks

REVISED = replace(CFG, calibration_rule="revised")


def _variant(lo, hi, U=0.5, haar=(0.6, 0.8, 0.95), ok=True, r2=(0.5, 0.52)):
    return {"gate": {"ok": ok, "causes": [] if ok else ["calibration bias 0.20 > 0.1"]}, "R_interval": [lo, hi],
            "U": U, "haar": {"U_p1.25_p50_p98.75": list(haar)}, "cost": {"r2_curv": r2[0], "r2_probe": r2[1]}}


def test_reading_rules():
    assert ks.variant_reading(_variant(0.2, 0.9, ok=False)) == "not interpretable: calibration bias 0.20 > 0.1"
    assert ks.variant_reading(_variant(0.6, 0.9, U=0.3)) == (
        "mostly reachable: the mismatch is mostly curvature that least-squares weights leave; preferentially reachable")
    assert ks.variant_reading(_variant(0.6, 0.9, U=0.7)).endswith("not preferentially reachable (U not below the Haar band)")
    assert ks.variant_reading(_variant(0.1, 0.4, U=0.7)) == "mostly unreachable; specific to the label"
    assert ks.variant_reading(_variant(0.1, 0.4, U=0.9)) == "mostly unreachable; generic for a curved field of this size"
    assert ks.variant_reading(_variant(0.0, 0.03, U=0.99)).endswith("less reachable than an unaligned field of this size")
    assert ks.variant_reading(_variant(0.3, 0.6)) == "mixed"
    beyond = _variant(0.3, 0.6, ok=False)
    beyond["gate"]["corrected_beyond_gate"] = True
    assert ks.variant_reading(beyond) == "mixed; corrected beyond the gate (calibration bias 0.20 > 0.1)"
    assert ks.variant_reading(_variant(0.3, 0.6, r2=(0.2, 0.5))) == (
        "mixed; w_curv predicts much worse than the probe (R2 0.20 against 0.50): least squares had a reason to leave "
        "that curvature")


def test_rank_ridge_score():
    rng = np.random.default_rng(0)
    F = rng.random((200, 3))
    y = np.exp(3 * F[:, 0])
    assert ks.rank_ridge_score(F[:100], y[:100], F[100:], y[100:], 1.0) > 0.95
    assert abs(ks.rank_ridge_score(F[:100], rng.random(100), F[100:], rng.random(100), 1.0)) < 0.3


@pytest.fixture(scope="module")
def ran():
    sh = Sheet()
    y = sh.label()
    y[sh.rng.random(y.size) < 0.05] = np.nan
    y[sh.a[:3]] = np.nan  # anchors with a missing label are dropped
    partials = []
    row, arrays = ks.run(sh.inputs(y), REVISED, "sheet", sh.panel, sh.frozen, 0.1, partials.append)
    return sh, y, row, arrays, partials


def test_run_end_to_end_on_the_sheet(ran):
    sh, y, row, arrays, partials = ran
    assert row["n_blocks_found"] == CFG.n_blocks
    assert row["n_anchors_used"] == row["n_anchors_finite"] == np.isfinite(y[sh.a]).sum() <= 93
    assert row["partition"]["cross_part"] == 0.0 and row["ring_panel_mismatch"] == 0
    for name in ks.VARIANTS:
        v = row[name]
        assert v["identity_max_abs"] < 1e-10
        assert v["gate"]["ok"] and v["calibration"]["max_abs_bias"] < 0.05 and v["calibration"]["monotone"]
        cal = v["calibration"]
        assert cal["rule"] == "revised" and len(cal["E_pl_over_E_real"]) == 4 and 0 < cal["t_scale"] < 2
        assert max(cal["reachable_fraction_per_part"]) < 0.02 and v["boot_indefinite"] >= 0
        sp = v["split"]
        assert set(sp) == set(ks.PROBES) and abs(sp["alpha100"]["U"] + sp["alpha100"]["L"] + sp["alpha100"]["X"] - 1) < 1e-10
        lo, hi = v["R_interval"]
        assert lo <= hi and np.isfinite([v["R"], lo, hi]).all()
        assert v["haar"]["U_p1.25_p50_p98.75"][0] > v["U"]  # the planted field is aligned with no rotation of it
        assert abs(v["decoder"]["U"] - v["U"]) < 0.02  # the sheet's decoder geometry is exact
        assert abs(v["local_pca"]["alpha100"]["U"] - v["U"]) < 0.02
        assert v["lambda"]["at_grid_edge"] >= 0 and len(v["lambda"]["k_per_cross_fit"]) == 4 * CFG.n_halvings
        assert 0 <= v["noise_share"] < 1 and v["span"]["participation_ratio"] >= 1
        assert v["reading"] == row["reading"][name] and isinstance(v["reading"], str)
        assert arrays[f"{name}_haar_U"].shape == (CFG.n_haar,) and arrays[f"{name}_boot_U"].shape == (CFG.n_boot,)
    assert [list(p) for p in partials][0][-3:] == ["full", "partial", "timings_s"] and len(partials) == 2
    assert partials[1]["traceless"]["reading"] == row["reading"]["traceless"]
    sec = row["secondary"]
    assert set(sec["rho_mean"]) == set(ks.SEC_MODELS) and len(sec["diff_interval"]) == 2
    assert arrays["sec_features"].shape == (2, sh.a.size, len(ks.SEC_FEATURES))
    assert np.array_equal(np.isfinite(arrays["sec_target"]).all(axis=0), arrays["valid"])
    assert not arrays["valid"][:3].any()


def test_a_noise_dominated_label_is_not_interpretable(ran):
    """Label noise 15 times the planted curvature's scale: the calibration misses U_true by more than 0.10 (or the
    split's cross term exceeds 0.15) and both variants read "not interpretable", not a share."""
    sh, _, _, _, _ = ran
    y = sh.label(sigma=0.03)
    row, _ = ks.run(sh.inputs(y), CFG, "noisy", sh.panel, sh.frozen, 0.1)
    for name in ks.VARIANTS:
        assert not row[name]["gate"]["ok"] and row[name]["reading"].startswith("not interpretable: ")


def test_the_calibration_rule_is_checked(ran):
    sh, y, _, _, _ = ran
    with pytest.raises(ValueError, match="neither 'spec' nor 'revised'"):
        ks.run(sh.inputs(y), replace(CFG, calibration_rule="loose"), "sheet", sh.panel, sh.frozen, 0.1)


def test_the_run_stops_when_the_blocks_are_not_all_found(ran):
    sh, y, _, _, _ = ran
    frozen = {**sh.frozen, "blocks": sh.frozen["blocks"] % 8}
    with pytest.raises(SystemExit, match="found 8 blocks, not 16"):
        ks.run(sh.inputs(y), CFG, "sheet", sh.panel, frozen, 0.1)


def test_a_failing_secondary_is_recorded_not_fatal(ran, monkeypatch):
    sh, y, _, _, _ = ran

    def broken(*args, **kwargs):
        raise RuntimeError("ring scoring broke")

    monkeypatch.setattr(ks, "secondary", broken)
    row, _ = ks.run(sh.inputs(y), CFG, "sheet", sh.panel, sh.frozen, 0.1)
    assert row["secondary"] == {"error": "RuntimeError: ring scoring broke"} and row["full"]["reading"]
