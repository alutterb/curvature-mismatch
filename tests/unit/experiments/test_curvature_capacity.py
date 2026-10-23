"""experiments/curvature_capacity.py (Test 1): the surrogate match, the reading rules, and end-to-end smoke runs on a
synthetic manifold (a planted aligned residual reads geometric excess; a linear label plus noise reads no excess)."""
import numpy as np

from curvyprobes.data.surrogates import knn_graph, surrogate_fields
from curvyprobes.experiments.curvature_capacity import (
    STAT_NAMES,
    Config,
    Inputs,
    combined_reading,
    freeze_panel,
    match,
    match_table,
    run,
    split_fits,
    summaries,
    version_reading,
)
from curvyprobes.geometry.local_fit import ii_frames

SMALL = Config(k_panel=200, n_splits=3, ks=(2, 4), k_primary=4, n_surrogates=20, n_haar=20, n_boot=200,
               n_blocks=4, graph_k=10, n_match=6, tau_grid=(0.3, 1.0, 3.0, 10.0, 30.0), n_leak=3, min_rows=20)


def synthetic(seed=0, n=6000, d=3, p=5, b=24):
    """A graph manifold x(z) = (z, z^T A_j z / 2) with its exact J and Hess, and a label with NaNs whose residual
    sin(2 q_1(z)) has the Hessian 2 cos(2 q_1) A_1 + ..., planted along the manifold's bending."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, d, d))
    A = 0.5 * (A + np.swapaxes(A, 1, 2))
    Z = rng.uniform(-1.0, 1.0, (n, d))
    X = np.concatenate([Z, 0.5 * np.einsum("ni,jik,nk->nj", Z, A, Z)], axis=1)
    a = np.sort(rng.choice(n, b, replace=False))
    J = np.concatenate([np.broadcast_to(np.eye(d), (b, d, d)), np.einsum("jik,nk->nji", A, Z[a])], axis=1)
    H = np.concatenate([np.zeros((b, d, d, d)), np.broadcast_to(A, (b, p, d, d))], axis=1)
    y = 0.7 * X[:, 0] + np.sin(2.0 * X[:, d]) + 0.05 * rng.standard_normal(n)
    y[rng.random(n) < 0.1] = np.nan
    return Inputs(X, y, a, J, H, X[a], radial=False)


def test_match_recovers_a_planted_tau_and_amplitude():
    inp = synthetic()
    panel = freeze_panel(inp.X, inp.anchor_idx, SMALL)
    Q = ii_frames(inp.J, inp.Hess, inp.image, radial=False)["Q"]
    W = knn_graph(panel["knn"])
    rows = np.isfinite(inp.y)
    F = 3.0 * surrogate_fields(inp.X, W, rows, 1.0, 6, seed=99)
    target = np.median(summaries(split_fits(inp, Q, panel["splits"], F, 20), F, panel["indices"]), axis=0)
    m = match(match_table(inp, Q, panel, W, rows, SMALL), target, SMALL)
    assert m["tau"] == 1.0 and m["dropped"] == []
    assert abs(m["A"] / 3.0 - 1.0) < 0.15


def test_match_leaves_out_a_non_positive_statistic():
    table = np.array([[1.0, 1.0, 1.0, 1.0, 1.0], [2.0, 4.0, 4.0, 2.0, 4.0]])
    cfg = Config(tau_grid=(1.0, 2.0))
    target = np.array([8.0, -1.0, 8.0, np.sqrt(8.0), -3.0])  # the three positive ones are tau 1 with A^2 = 8
    m = match(table, target, cfg)
    assert m["dropped"] == ["hess_median", "hess_pooled"]
    assert m["tau"] == 1.0 and np.isclose(m["A"], np.sqrt(8.0)) and m["loss"] < 1e-20


def test_reading_rules():
    good = {"excess": True, "haar": {"erases": True}}
    assert version_reading(good, True, 1.0, True) == "geometric excess"
    assert version_reading(good, False, 1.0, True) == "not interpretable: surrogate match failed"
    assert version_reading(good, True, 1.0, False) == "not interpretable: estimator leak"
    assert version_reading({"excess": True, "haar": {"erases": False}}, True, 1.0, True) == (
        "not interpretable: excess survives Haar"
    )
    assert version_reading(good, True, -0.5, True) == "no excess"  # r has no detectable curvature
    assert version_reading({"excess": False, "haar": {"erases": True}}, True, 1.0, True) == "no excess"
    assert combined_reading("geometric excess", "geometric excess") == "geometric excess"
    assert combined_reading("geometric excess", "no excess") == "explained by a nonlinear link of the readout"
    assert combined_reading("no excess", "no excess") == "no excess"
    assert combined_reading("no excess", "geometric excess").startswith("not interpretable (linear: no excess;")


def test_run_end_to_end_finds_the_planted_alignment():
    inp = synthetic()
    row, arrays = run(inp, SMALL, "synthetic", freeze_panel(inp.X, inp.anchor_idx, SMALL))
    for name in ("linear", "link"):
        v = row[name]
        pk = v["per_k"]["4"]
        assert np.isfinite([pk["G_y"], pk["E"], pk["E_lower_98.75"]]).all() and pk["N0"] == 4 / 5
        assert set(v["match"]["target"]) == set(v["match"]["percentile_in_band"]) == set(STAT_NAMES)
        assert v["excess"] and v["haar"]["erases"] and v["match"]["ok"]  # found, removed by rotation, matched
        assert v["reading"] == "geometric excess"
        assert arrays[f"{name}_num_band"].shape == (24, 20) and arrays[f"{name}_num_haar"].shape == (24, 20)
    assert row["leak"]["clean"] and set(row["leak"]) >= {"rho_tangent", "rho_beta", "rho_random", "rho_all"}
    assert row["reading"] == "geometric excess"


def test_run_end_to_end_on_a_linear_label_plus_noise_reads_no_excess():
    inp = synthetic()
    rng = np.random.default_rng(1)
    y = 0.7 * inp.X[:, 0] + 0.3 * rng.standard_normal(inp.X.shape[0])
    y[np.isnan(inp.y)] = np.nan
    inp.y = y
    row, _ = run(inp, SMALL, "noise", freeze_panel(inp.X, inp.anchor_idx, SMALL))
    assert row["linear"]["reading"] == row["link"]["reading"] == row["reading"] == "no excess"
