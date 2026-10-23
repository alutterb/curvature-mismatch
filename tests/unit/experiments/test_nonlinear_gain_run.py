"""experiments/nonlinear_gain.py: the end-to-end run on the sheet. A planted local curvature component (with residual
size elsewhere that no readout can learn) gives a positive Δρ_A and the positive reading; a uniform curvature gives
Δρ_A near 0; a pure-noise curvature feature stops the run after the pre-pass, before any kernel ridge.

Planning scan (sheet seeds 0-3, CFG, the normal linear part, KAPPA = 60): planted Δρ_A +0.041 / +0.361 / +0.118 /
+0.256 (seeds 1 and 3 read positive, seed 2 passes every gate and reads inconclusive, interval -0.024 to +0.275, seed 0
fails the headroom gate, one direction's global gain 0.0000); uniform Δρ_A -0.010 / -0.013 / -0.005 / -0.038. At
KAPPA = 5 every seed failed the headroom gate (Δρ_A +0.196 / +0.447 / +0.137 / +0.522), at KAPPA = 30 three of four.
The tests use seed 1, the first that reads positive."""
import numpy as np
import pytest
from _gain_sheet import CFG, GainSheet

from curvyprobes.experiments import nonlinear_gain as ng


@pytest.fixture(scope="module")
def sheet():
    return GainSheet(1)


@pytest.fixture(scope="module")
def planted(sheet):
    stages = []
    row, arrays = ng.run(sheet.inputs(sheet.planted_label()), CFG, "planted", sheet.panel, sheet.frozen, sheet.sub,
                         0.1, lambda stage, rec: stages.append((stage, sorted(rec))))
    return row, arrays, stages


def test_a_planted_local_curvature_reads_positive(sheet, planted):
    row, arrays, stages = planted
    assert all(g["ok"] for g in row["gates"].values()), row["gates"]
    assert row["contrast_A"]["delta_rho"] > 0.1 and row["contrast_A"]["interval"][0] > 0
    assert row["reading"].startswith("the residual's curvature adds held-out diagnostic value")
    for key in ("panel_dmse_e0a", "panel_dmse_e1b"):
        d, v = arrays[key], arrays["valid"] & np.isfinite(arrays[key])
        assert np.mean(d[v & sheet.planted]) > 3 * abs(np.mean(d[v & ~sheet.planted])), key
    assert [s for s, _ in stages] == ["prepass"] + ["direction"] * 4 and "directions" in stages[-1][1]
    assert set(row["directions"]) == {"e0a", "e0b", "e1a", "e1b"}
    d = row["directions"]["e0a"]
    assert {"c", "k", "bandwidth", "median_patch_radius", "extended", "on_edge", "fit_s", "r2_target"} <= set(d)
    assert set(row["sensitivity_delta_rho_A"]) == {"panel_dmse", "panel_dr2_global", "panel_dr2_100", "ring_dr2",
                                                   "traceless_feature", "alpha_star_feature"}
    assert len(row["permutation_delta_rho_A"]) == 3 and arrays["perm_delta_rho_A"].shape == (CFG.n_perm,)
    assert set(row["associations"]) == set(ng.FEATURES) | set(ng.DESCRIPTIVE)
    assert np.isfinite(arrays["desc"][:, arrays["valid"], 2]).all()  # the w_curv parts were computed
    chk = row["alpha_star_residual_check"]  # plan re-review F1, descriptive
    assert len(chk["spearman_resid_var_alpha100_vs_alpha_star"]) == 2
    assert np.isfinite(chk["spearman_resid_var_alpha100_vs_alpha_star"]).all()
    assert np.isfinite(chk["delta_rho_A_alpha_star_resid_var_in_baseline"])
    assert np.isfinite(arrays["desc"][:, arrays["valid"], ng.DESCRIPTIVE.index("resid_var_star")]).all()


def test_a_uniform_curvature_reads_near_zero(sheet):
    row, _ = ng.run(sheet.inputs(sheet.uniform_label()), CFG, "uniform", sheet.panel, sheet.frozen, sheet.sub, 0.1)
    assert abs(row["contrast_A"]["delta_rho"]) < 0.05


def test_a_noise_feature_stops_the_run_before_any_kernel_ridge(sheet, monkeypatch):
    def no_kernel(*args, **kwargs):
        raise AssertionError("kernel ridge was fitted after a failed feature gate")

    monkeypatch.setattr(ng, "readouts", no_kernel)
    row, arrays = ng.run(sheet.inputs(sheet.linear_label()), CFG, "noise", sheet.panel, sheet.frozen, sheet.sub, 0.1)
    assert row["stopped_after_prepass"] and not row["feature_gate"]["ok"]
    assert row["reading"] == "not interpretable: the residual curvature is not reliably measured per anchor"
    assert "directions" not in row and "desc" not in arrays


def test_the_run_stops_when_the_blocks_are_not_all_found(sheet):
    frozen = {**sheet.frozen, "blocks": sheet.frozen["blocks"] % 8}
    with pytest.raises(SystemExit, match="found 8 blocks, not 16"):
        ng.run(sheet.inputs(sheet.planted_label()), CFG, "p", sheet.panel, frozen, sheet.sub, 0.1)
