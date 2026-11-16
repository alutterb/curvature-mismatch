"""Review robustness: concerns 2-5 on stored geometry: the experiment's helpers. Split from curvature-experiment/tests/test_review_robustness.py (P3 step 14)."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from curvyprobes.sweep import aggregate
from curvyprobes.experiments import normal_scaling
from curvyprobes.config import prereg_stats
from curvyprobes.experiments import review_robustness
from curvyprobes.probes import ridge
from curvyprobes import stats


def _ridge_data(n=600, D=12, noise=0.5, seed=0, nan_frac=0.0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, D)); beta = rng.standard_normal(D)
    y = X @ beta + noise * rng.standard_normal(n)
    if nan_frac:
        y[rng.random(n) < nan_frac] = np.nan
    return X, y


def test_oof_fixed_alpha_matches_published_helper():
    X, y = _ridge_data(nan_frac=0.1)
    got, alphas = ridge.oof_predictions_grid(X, y, (100.0, 100.0))
    want = ridge.oof_predictions_finite(X, y, 100.0, prereg_stats.N_OOF_FOLDS, prereg_stats.OOF_FOLD_SEED)
    assert np.array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_array_equal(got[np.isfinite(got)], want[np.isfinite(want)])
    assert alphas == [100.0] * prereg_stats.N_OOF_FOLDS


def test_tuned_oof_never_uses_held_out_rows():
    """Scrambling the labels of fold 0's held-out rows must not change the alpha chosen for fold 0."""
    from sklearn.model_selection import KFold
    X, y = _ridge_data()
    _, a_ref = ridge.oof_predictions_grid(X, y, ridge.ALPHA_GRID)
    test0 = next(iter(KFold(prereg_stats.N_OOF_FOLDS, shuffle=True, random_state=prereg_stats.OOF_FOLD_SEED).split(X)))[1]
    y2 = y.copy(); y2[test0] = np.random.default_rng(9).standard_normal(len(test0)) * 100
    _, a_new = ridge.oof_predictions_grid(X, y2, ridge.ALPHA_GRID)
    assert a_new[0] == a_ref[0]


def test_select_alpha_small_for_strong_signal():
    X, y = _ridge_data(noise=0.01)
    assert ridge.select_alpha(X, y) <= 1.0
    assert review_robustness.PUBLISHED_ALPHA in ridge.ALPHA_GRID and 1.0 in [round(a, 12) for a in ridge.ALPHA_GRID]


def test_global_probe_matches_ridge():
    from sklearn.linear_model import Ridge
    X, y = _ridge_data(nan_frac=0.1)
    w, b0 = ridge.global_probe(X, y, 100.0)
    fin = np.isfinite(y)
    ref = Ridge(alpha=100.0).fit(X[fin], y[fin])
    np.testing.assert_array_equal(w, ref.coef_); assert b0 == float(ref.intercept_)


def test_overlap_blocks_count():
    rng = np.random.default_rng(0)
    neigh = np.array([rng.choice(500, 40, replace=False) for _ in range(120)])
    ov = stats.overlap_matrix(neigh)
    b = review_robustness.overlap_blocks(ov, 16)
    assert b.shape == (120,) and len(np.unique(b)) == 16


def _synthetic_partial(n, rng):
    Z = rng.standard_normal((n, 2)); x = rng.standard_normal(n)
    r2 = 0.4 * x + Z @ np.array([0.5, -0.3]) + rng.standard_normal(n)
    return x, r2, Z


def test_cluster_bootstrap_covers_truth():
    rng = np.random.default_rng(1)
    truth = stats.controlled_partial(*_synthetic_partial(200000, rng))
    cover = 0
    for rep in range(200):
        x, r2, Z = _synthetic_partial(256, rng)
        blocks = rng.integers(0, 32, 256)
        ci = review_robustness.cluster_bootstrap(x, r2, Z, blocks, 200, rep)
        cover += ci["lo"] <= truth <= ci["hi"]
    assert 0.90 <= cover / 200 <= 0.99


def test_bootstrap_skips_degenerate_replicates():
    x = np.full(40, np.nan); x[:3] = [1.0, 2.0, 3.0]
    r2 = np.arange(40.0); Z = np.ones((40, 1)); blocks = np.arange(40) % 8
    ci = review_robustness.cluster_bootstrap(x, r2, Z, blocks, 50, 0)
    assert ci["n_ok"] + ci["n_skipped"] == 50 and ci["n_skipped"] > 0


def test_thinned_partial_uses_independent_anchors():
    rng = np.random.default_rng(2)
    neigh = np.array([rng.choice(2000, 30, replace=False) for _ in range(100)])
    ov = stats.overlap_matrix(neigh)
    x, r2, Z = _synthetic_partial(100, rng)
    t = review_robustness.thinned_partial(x, r2, Z, ov, 0.10, 50)
    assert t["n_kept"] == int(stats.min_degree_independent(ov, 0.10).sum()) and "partial" in t


def test_heldout_positive_with_signal_zero_with_noise():
    rng = np.random.default_rng(3)
    n = 512
    Zb = rng.standard_normal((n, 3)); g = rng.standard_normal((n, 2)); blocks = np.arange(n) % 32
    r2_sig = Zb @ np.array([0.3, 0.2, 0.1]) + g @ np.array([0.8, -0.5]) + 0.5 * rng.standard_normal(n)
    r2_noise = Zb @ np.array([0.3, 0.2, 0.1]) + 0.5 * rng.standard_normal(n)
    sig = review_robustness.heldout_delta_r2(r2_sig, Zb, g, blocks, 20, 0)
    noi = review_robustness.heldout_delta_r2(r2_noise, Zb, g, blocks, 20, 0)
    assert sig["median"] > 0.05 and sig["frac_pos"] == 1.0
    assert abs(noi["median"]) < 0.02 and sig["n_splits"] == 20


def _arrays(n=64, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for v in normal_scaling.VARIANTS:
        cv = rng.standard_normal((n, len(normal_scaling.T_GRID)))
        out.update({f"{v}:r2_curve": cv, f"{v}:eq": rng.standard_normal(n), f"{v}:qq": rng.random(n) + 0.1,
                    f"{v}:t_star": rng.standard_normal(n), f"{v}:dR2": rng.standard_normal(n)})
    return out


def test_surrogate_fidelity_identical_curves():
    arr = _arrays(); arr["S:r2_curve"] = arr["S_model:r2_curve"].copy()
    s = review_robustness.surrogate_fidelity(arr)
    assert s["spearman"] == pytest.approx(1.0) and s["median_abs_diff"] == 0.0 and s["n"] == 64


def test_cf_tables_use_published_readers(tmp_path):
    rng = np.random.default_rng(4)
    neigh = np.array([rng.choice(3000, 40, replace=False) for _ in range(64)])
    ov = stats.overlap_matrix(neigh)
    by_label = {"mag_r": _arrays(seed=1)}
    t = review_robustness.cf_tables(by_label, ov, tmp_path)
    cv = by_label["mag_r"]["S_model:r2_curve"]; m = np.isfinite(by_label["mag_r"]["S_model:eq"])
    assert t["summary"]["mag_r"]["S_model"]["help"] == pytest.approx(float(np.mean(cv[m, 4] - cv[m, 2] > 0)))
    ov32 = ov.astype(np.float32).astype(float)       # the published thin npz stores the overlap as float32
    assert t["sign"]["mag_r"]["n"] == int((stats.min_degree_independent(ov32, review_robustness.SIGN_THR) & np.isfinite(cv[:, 0])).sum())


def _write_published(tmp_path, partial=0.3):
    rows = [{"row": "environment"}]
    for d in (16, 20):
        rows.append({"row": "result", "d": d, "label": "mag_r",
                     "columns": {aggregate.MISMATCH: {"multiscale": {"partial": partial if d == 16 else 0.9, "p": 0.01}},
                                 review_robustness.MISMATCH_DEC: {"multiscale": {"partial": -0.25, "p": 0.01}},
                                 aggregate.ALIGN: {"multiscale": {"partial": 0.1, "p": 0.2}}}})
    p = tmp_path / "split.jsonl"; p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    arr = {f"mag_r:{k}": v for k, v in _arrays(seed=5).items()}
    c = tmp_path / "cf.npz"; np.savez(c, **arr)
    return p, c


def test_reference_uses_d16_rows_only(tmp_path):
    p, c = _write_published(tmp_path)
    ref = review_robustness.published_reference(p, c)
    assert ref["split"][("mag_r", aggregate.MISMATCH)]["partial"] == 0.3


def test_guard_stops_on_perturbed_reference(tmp_path):
    p, c = _write_published(tmp_path)
    ref = review_robustness.published_reference(p, c)
    ours = {"split": {k: dict(v) for k, v in ref["split"].items()}, "cf": json.loads(json.dumps(ref["cf"]))}
    assert review_robustness.reproduction_diffs(ours, ref, "exact") == []
    ours["split"][("mag_r", aggregate.MISMATCH)]["partial"] += 0.01
    assert review_robustness.reproduction_diffs(ours, ref, "refit") == []                      # within 0.02
    with pytest.raises(SystemExit, match=f"mag_r.*{aggregate.MISMATCH}"):
        review_robustness.enforce_reproduction(ours, ref, "exact", labels=("mag_r",))
    ours["cf"]["mag_r"]["S_model"]["help"] += 1e-3
    assert any("help" in d for d in review_robustness.reproduction_diffs(ours, ref, "refit"))


def test_guard_refuses_missing_or_incomplete_reference(tmp_path):
    p, c = _write_published(tmp_path)
    with pytest.raises(SystemExit, match="published reference missing"):
        review_robustness.published_reference(tmp_path / "nope.jsonl", c)
    ref = review_robustness.published_reference(p, c)
    ours = {"split": {k: dict(v) for k, v in ref["split"].items()}, "cf": json.loads(json.dumps(ref["cf"]))}
    with pytest.raises(SystemExit, match="photo_z"):          # the reference holds mag_r only
        review_robustness.enforce_reproduction(ours, ref, "exact")


def test_guard_summary_counts_and_max_diff(tmp_path):
    p, c = _write_published(tmp_path)
    ref = review_robustness.published_reference(p, c)
    ours = {"split": {k: dict(v) for k, v in ref["split"].items()}, "cf": json.loads(json.dumps(ref["cf"]))}
    ours["split"][("mag_r", aggregate.MISMATCH)]["partial"] += 0.005
    s = review_robustness.enforce_reproduction(ours, ref, "refit", labels=("mag_r",))
    assert s["n_split"] == 3 and s["n_cf"] > 0  # emp mismatch, dec mismatch, alignment
    assert s["max_abs_diff_split"] == pytest.approx(0.005) and s["max_abs_diff_cf"] == 0.0


def test_threads_of_reads_environment_row(tmp_path):
    p = tmp_path / "c.jsonl"; p.write_text(json.dumps({"row": "environment", "threads": 3}) + "\n" + json.dumps({"row": "result"}) + "\n")
    assert review_robustness.threads_of(p) == 3


def _write_published_mol(tmp_path):
    rows = [{"row": "environment"}]
    for d in (16, 20):
        for lab in ("gap", "mu"):
            rows.append({"row": "result", "d": d, "label": lab,
                         "columns": {aggregate.MISMATCH: {"multiscale": {"partial": -0.2 if d == 20 else 0.5, "p": 0.01}},
                                     review_robustness.MISMATCH_DEC: {"multiscale": {"partial": -0.3, "p": 0.01}},
                                     aggregate.ALIGN: {"multiscale": {"partial": 0.1, "p": 0.2}}}})
    p = tmp_path / "split_mol.jsonl"; p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    arr = {f"{lab}:{k}": v for lab in ("gap", "mu") for k, v in _arrays(seed=6).items()}
    c = tmp_path / "cf_mol.npz"; np.savez(c, **arr)
    return p, c


def test_reference_at_d_run_with_molecule_labels(tmp_path):
    p, c = _write_published_mol(tmp_path)
    ref = review_robustness.published_reference(p, c, d=20, labels=("gap", "mu"))
    assert ref["split"][("gap", aggregate.MISMATCH)]["partial"] == -0.2
    assert set(ref["cf"]) == {"gap", "mu"} and review_robustness.reference_gaps(ref, ("gap", "mu")) == []
    assert review_robustness.published_reference(p, c)["cf"] == {}            # the galaxy default reads no molecule key


def test_cf_tables_with_molecule_labels(tmp_path):
    rng = np.random.default_rng(4)
    neigh = np.array([rng.choice(3000, 40, replace=False) for _ in range(64)])
    ov = stats.overlap_matrix(neigh)
    t = review_robustness.cf_tables({"gap": _arrays(seed=1)}, ov, tmp_path, labels=("gap",))
    assert set(t["summary"]) == {"gap"} and set(t["sign"]) == {"gap"}
