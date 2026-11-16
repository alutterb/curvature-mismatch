"""The alpha* rule (probes/alpha_star.py) and its selection-only runner."""

import argparse
import json

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from curvyprobes import runtime
from curvyprobes.config import prereg_stats
from curvyprobes.experiments import alpha_select
from curvyprobes.fixtures import load_smoke
from curvyprobes.probes import alpha_star
from curvyprobes.probes.ridge import oof_predictions_finite


def _data(n=600, D=12, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, D))
    y = X @ rng.standard_normal(D) + noise * rng.standard_normal(n)
    return X, y


def test_grid_is_the_committed_one():
    assert alpha_star.GRID == tuple(float(a) for a in np.logspace(-6, 4, 21))
    assert alpha_star.GRID[0] == 1e-6 and alpha_star.GRID[-1] == 1e4 and 100.0 in alpha_star.GRID


def test_one_se_rule_takes_the_largest_alpha_within_one_se_of_the_best():
    grid = (0.1, 1.0, 10.0, 100.0, 1000.0)
    mean = np.array([0.70, 0.72, 0.71, 0.69, 0.50])
    se = np.array([0.01, 0.02, 0.01, 0.01, 0.01])
    assert alpha_star.one_se_alpha(mean, se, grid) == 10.0  # 0.71 >= 0.72 - 0.02, 0.69 is not
    assert alpha_star.one_se_alpha(mean, np.full(5, 0.03), grid) == 100.0
    assert alpha_star.one_se_alpha(mean, np.zeros(5), grid) == 1.0  # zero SE: the best itself
    tie = np.array([0.7, 0.7, 0.6, 0.6, 0.6])
    assert alpha_star.one_se_alpha(tie, np.zeros(5), grid) == 1.0  # the best is the smallest tied alpha; rule widens


def test_path_predictions_match_one_ridge_per_alpha():
    X, y = _data()
    grid = (1e-6, 0.1, 100.0, 1e4)
    P = alpha_star.path_predictions(X[:400], y[:400], X[400:], grid)
    for j, a in enumerate(grid):
        np.testing.assert_allclose(P[:, j], Ridge(alpha=a).fit(X[:400], y[:400]).predict(X[400:]), atol=1e-9)


def test_inner_curve_is_the_fold_mean_and_its_standard_error():
    X, y = _data()
    grid = (0.1, 100.0)
    mean, se = alpha_star.inner_curve(X, y, grid, 5, 7)
    scores = []
    for tr, te in KFold(5, shuffle=True, random_state=7).split(X):
        scores.append(
            [
                1
                - np.sum((y[te] - Ridge(alpha=a).fit(X[tr], y[tr]).predict(X[te])) ** 2)
                / np.sum((y[te] - y[te].mean()) ** 2)
                for a in grid
            ]
        )
    scores = np.array(scores)
    np.testing.assert_allclose(mean, scores.mean(0), atol=1e-12)
    np.testing.assert_allclose(se, scores.std(0, ddof=1) / np.sqrt(5), atol=1e-12)


def test_nested_select_on_a_label_with_missing_rows():
    X, y = _data()
    y[::17] = np.nan
    sel = alpha_star.nested_select(X, y)
    assert len(sel["fold_alphas"]) == 5 and set(sel["fold_alphas"]) <= set(alpha_star.GRID)
    assert sel["alpha_star"] == float(np.median(sel["fold_alphas"]))
    assert np.all(np.isnan(sel["y_hat"][::17])) and np.all(np.isfinite(np.delete(sel["y_hat"], np.s_[::17])))
    assert sel["n_finite"] == int(np.isfinite(y).sum()) and len(sel["inner_curves"]) == 5
    assert 0.8 < sel["oof_r2"] < 1.0 and sel["oof_r2_at_100"] < sel["oof_r2"]  # 600 rows, 12 features: 100 shrinks
    assert sel["oof_r2_by_alpha"][alpha_star.GRID.index(100.0)] == sel["oof_r2_at_100"]
    assert not sel["at_grid_edge"]


def test_a_fold_alpha_never_sees_that_fold_s_held_out_rows():
    X, y = _data(noise=2.0)
    sel = alpha_star.nested_select(X, y)
    _, te0 = next(KFold(5, shuffle=True, random_state=prereg_stats.OOF_FOLD_SEED).split(X))
    y2 = y.copy()
    y2[te0] = 50.0 * np.random.default_rng(1).standard_normal(te0.size)  # wreck fold 0's held-out labels
    sel2 = alpha_star.nested_select(X, y2)
    assert sel2["fold_alphas"][0] == sel["fold_alphas"][0]
    np.testing.assert_array_equal(sel2["y_hat"][te0], sel["y_hat"][te0])


def test_flat_pure_noise_curve_is_flagged_at_the_grid_edge():
    rng = np.random.default_rng(3)
    sel = alpha_star.nested_select(rng.standard_normal((300, 5)), rng.standard_normal(300))
    assert sel["at_grid_edge"] and alpha_star.GRID[-1] in sel["fold_alphas"]  # no signal: maximal shrinkage


def test_oof_fold_alphas_at_100_reproduces_the_published_oof_path():
    X, y = _data()
    y[::23] = np.nan
    a = prereg_stats.ALPHA_RIDGE
    np.testing.assert_array_equal(
        alpha_star.oof_fold_alphas(X, y, [a] * 5),
        oof_predictions_finite(X, y, a, prereg_stats.N_OOF_FOLDS, prereg_stats.OOF_FOLD_SEED),
    )
    with pytest.raises(ValueError, match="4 fold alphas"):
        alpha_star.oof_fold_alphas(X, y, [a] * 4)


def test_oof_fold_alphas_uses_each_fold_s_own_alpha():
    X, y = _data()
    alphas = [1e-3, 1.0, 10.0, 100.0, 1e3]
    out = alpha_star.oof_fold_alphas(X, y, alphas)
    for a, (tr, te) in zip(alphas, KFold(5, shuffle=True, random_state=prereg_stats.OOF_FOLD_SEED).split(X)):
        np.testing.assert_allclose(out[te], Ridge(alpha=a).fit(X[tr], y[tr]).predict(X[te]), atol=1e-8)


@pytest.fixture
def smoke_record(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_applied", 8)
    path = tmp_path / "alpha.jsonl"
    alpha_select.main(["--smoke", "--encoder", "smoke", "--record-path", str(path), "--threads", "8"])
    return path


def test_selection_runner_writes_alpha_and_r2_only(smoke_record):
    rows = [json.loads(line) for line in smoke_record.read_text().splitlines()]
    env, res = rows[0], rows[1:]
    assert env["row"] == "environment" and env["grid"] == list(alpha_star.GRID) and env["n_folds"] == 5
    assert [r["label"] for r in res] == ["lin", "nonlin_with_nan"]
    for r in res:
        assert {"fold_alphas", "alpha_star", "oof_r2", "oof_r2_at_100", "at_grid_edge"} <= set(r)
        assert not any(k in r for k in ("columns", "partials", "y_hat"))  # no geometry, no mismatch, no arrays
    with pytest.raises(SystemExit, match="existing record"):
        alpha_select.main(["--smoke", "--record-path", str(smoke_record), "--threads", "8"])


def _write(path, rows, mutate=lambda rr: None):
    rr = json.loads(json.dumps(rows))
    mutate(rr)
    path.write_text("".join(json.dumps(r) + "\n" for r in rr))
    return path


def test_load_table_reads_alpha_star_and_refuses_what_the_rule_forbids(smoke_record, tmp_path):
    rows = [json.loads(line) for line in smoke_record.read_text().splitlines()]
    X = load_smoke(argparse.Namespace(seed=20260905))["X"]
    tab = alpha_star.load_table(smoke_record, ["lin"], X, None, "smoke")
    assert tab["lin"]["alpha"] == rows[1]["alpha_star"] and tab["lin"]["fold_alphas"] == rows[1]["fold_alphas"]
    assert len(tab["_sha256"]) == 64
    assert alpha_star.load_table(smoke_record, ["lin"], X, None)["lin"] == tab["lin"]  # no encoder named: not checked
    with pytest.raises(SystemExit, match="no alpha"):
        alpha_star.load_table(smoke_record, ["lin", "mag_r"], X, None)
    with pytest.raises(SystemExit, match="grid edge"):
        alpha_star.load_table(
            _write(tmp_path / "edge.jsonl", rows, lambda rr: rr[1].update(at_grid_edge=True)), ["lin"], X, None
        )
    with pytest.raises(SystemExit, match="committed rule"):
        alpha_star.load_table(
            _write(tmp_path / "grid.jsonl", rows, lambda rr: rr[0].update(grid=[1.0, 100.0])), ["lin"], X, None
        )


def test_load_table_accepts_the_grid_written_by_another_machine_s_logspace(smoke_record, tmp_path):
    """The pod's numpy wrote 9.999999999999999e-06 and 316.2277660168379 into the committed records; this
    workstation's logspace gives 1e-05 and 316.22776601683796. One ULP apart is the same committed grid."""
    rows = [json.loads(line) for line in smoke_record.read_text().splitlines()]
    X = load_smoke(argparse.Namespace(seed=20260905))["X"]
    pod_grid = [np.nextafter(a, 0.0) if i in (2, 17) else a for i, a in enumerate(alpha_star.GRID)]
    assert pod_grid != list(alpha_star.GRID)
    pod = _write(tmp_path / "pod.jsonl", rows, lambda rr: rr[0].update(grid=pod_grid))
    assert alpha_star.load_table(pod, ["lin"], X, None)["lin"]["alpha"] == rows[1]["alpha_star"]
    with pytest.raises(SystemExit, match="committed rule"):  # a genuinely different grid is still refused
        alpha_star.load_table(
            _write(tmp_path / "shifted.jsonl", rows, lambda rr: rr[0].update(grid=[a * 1.01 for a in alpha_star.GRID])),
            ["lin"],
            X,
            None,
        )


def test_load_table_refuses_a_record_selected_on_other_embeddings(smoke_record, tmp_path):
    """A ViT-B alpha-select record on DINOv3 embeddings: same n and in_dim, so nothing downstream would fail."""
    rows = [json.loads(line) for line in smoke_record.read_text().splitlines()]
    X = load_smoke(argparse.Namespace(seed=20260905))["X"]
    vit = _write(
        tmp_path / "12_alpha_select_vit_base.jsonl",
        rows,
        lambda rr: rr[0].update(encoder="vit_base", embedding_column="vit_base_galaxies"),
    )
    ok = alpha_star.load_table(vit, ["lin"], X, "vit_base_galaxies", "vit_base")
    assert ok["lin"]["alpha"] == rows[1]["alpha_star"]
    with pytest.raises(SystemExit, match="other embeddings.*encoder.*vit_base.*dinov3_vitb16"):
        alpha_star.load_table(vit, ["lin"], X, "vit_base_galaxies", "dinov3_vitb16")
    with pytest.raises(SystemExit, match="other embeddings.*embedding_column"):
        alpha_star.load_table(vit, ["lin"], X, "dinov3_vitb16_galaxies")
    with pytest.raises(SystemExit, match="other embeddings.*'n'"):
        alpha_star.load_table(vit, ["lin"], X[:-1], "vit_base_galaxies", "vit_base")
    with pytest.raises(SystemExit, match="other embeddings.*in_dim"):
        alpha_star.load_table(vit, ["lin"], X[:, :-1], "vit_base_galaxies", "vit_base")
