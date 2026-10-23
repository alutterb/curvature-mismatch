"""During P3 the pu_manifold modules hand out the package's own objects (identity re-exports, spec 4.3 steps 2-9), so a
notebook, a runner and the package all run the same function. Each step adds its table."""
import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "curvature-experiment"))

STEP2 = {
    "pu_manifold.subsample": ("curvyprobes.data.sampling", ["EXPECTED_N_TOTAL", "MAX_N_ROWS", "draw_row_indices", "l2_normalize"]),
    "pu_manifold.crossmodal_curvature": ("curvyprobes.data.sampling", ["split_indices"]),
    "pu_manifold.cross_split_curvature": ("curvyprobes.stats", ["EPS", "partial_spearman"]),
    "pu_manifold.linear_probe": ("curvyprobes.probes.ridge", ["fit_probe", "predict_probe"]),
    "pu_manifold.curvature_probe": ("curvyprobes.geometry.point_cloud", [
        "swiss_roll_analytic_H", "swiss_roll_analytic_H_scaled", "make_swiss_roll_fixture", "local_tangent_basis",
        "local_density_weights", "centroid_mean_curvature", "mean_curvature_norm", "spearman_gate_statistic",
        "median_relative_error"]),
}

STEP3 = {
    "pu_manifold.cae": ("curvyprobes.models.autoencoder", ["activation_module", "mlp_stack", "reconstruction_stats",
                                                            "PlainAutoEncoder", "_train_decoder_protocol", "train_plain_ae"]),
    "pu_manifold.chart_curvature": ("curvyprobes.geometry.decoder", ["assert_c2_activation", "_assert_float64", "_pad_to_chunk"]),
    "pu_manifold.decoder_curvature": ("curvyprobes.geometry.decoder", ["assert_c2_decoder", "plain_decoder_map",
                                                                      "plain_decoder_curvature", "VMAP_CHUNK"]),
}
STEP3_RENAMED = [("pu_manifold.chart_curvature", "CURVATURE_CONVENTION", "curvyprobes.geometry.conventions", "CHART_CURVATURE_CONVENTION"),
                 ("pu_manifold.curvature_probe", "CURVATURE_CONVENTION", "curvyprobes.geometry.conventions", "CURVATURE_PROBE_CONVENTION"),
                 ("pu_manifold.decoder_curvature", "CURVATURE_CONVENTION", "curvyprobes.geometry.conventions", "CURVATURE_CONVENTION"),
                 ("pu_manifold.chart_curvature", "ZERO_SECOND_DERIVATIVE_ACTIVATIONS", "curvyprobes.geometry.conventions", "ZERO_SECOND_DERIVATIVE_ACTIVATIONS"),
                 ("pu_manifold.chart_curvature", "curvature_fidelity_report", "curvyprobes.geometry.fidelity", "curvature_fidelity_report"),
                 ("pu_manifold.decoder_curvature", "swiss_roll_analytic_H_vector", "curvyprobes.geometry.point_cloud", "swiss_roll_analytic_H_vector")]

STEP5 = {
    "pu_manifold.physics_curvature_probe": ("curvyprobes.stats", ["controlled_partial", "freedman_lane_y",
                                                                  "p_value_from_null", "permutation_fwer"]),
}
STEP5_MORE = [("oof_ridge_predictions", "curvyprobes.probes.ridge"), ("anchor_indices", "curvyprobes.data.sampling"),
              ("knn_panel", "curvyprobes.probes.panels"), ("local_r2_panel", "curvyprobes.probes.panels"),
              ("decompose_radial_tangential", "curvyprobes.geometry.algebra")]


def _check(table):
    for old, (new, names) in table.items():
        o, n = importlib.import_module(old), importlib.import_module(new)
        for name in names:
            assert getattr(o, name) is getattr(n, name), f"{old}.{name}"


@pytest.mark.parametrize("table", [STEP2, STEP3, STEP5] + [{"pu_manifold.physics_curvature_probe": (m, [n])} for n, m in STEP5_MORE],
                         ids=["step2", "step3", "step5"] + [f"step5-{n}" for n, _ in STEP5_MORE])
def test_pu_manifold_names_are_the_package_objects(table):
    _check(table)


def test_step3_names_under_their_old_module_names():
    for old, name, new, new_name in STEP3_RENAMED:
        assert getattr(importlib.import_module(old), name) is getattr(importlib.import_module(new), new_name), f"{old}.{name}"
