"""Review robustness: concerns 2-5 on stored geometry: in-process runs of the runner file and its module-level helpers (new-path twins: tests/unit/experiments/test_twins_review_robustness.py). Split from curvature-experiment/tests/test_review_robustness.py (P3 step 14)."""
from _helpers.paths import CE  # noqa: E402  (P3 step 14)
import argparse
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pytest
import torch


RUNNERS = CE / "runners"


def _load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), RUNNERS / name)
    mod = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, [name]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    return mod


rr = _load("11_review_robustness_run.py")


@pytest.fixture(scope="module")
def smoke():
    """The split runner's smoke fixture: generator data, a 3-epoch decoder, its geometry at the anchors."""
    data = rr.ppf.load_smoke(argparse.Namespace(seed=20260905))
    X = data["X"]; n = X.shape[0]
    k, n_anchors, d = rr.adj.SMOKE["k"], rr.adj.SMOKE["n_anchors"], rr.adj.SMOKE["d"]
    a = rr.pcp.anchor_indices(n, rr.pcp.SPLIT_SEED, rr.pcp.HOLDOUT_FRACTION, n_anchors, rr.pcp.ANCHOR_DRAW_SEED)["anchor_idx"]
    panel = rr.pcp.knn_panel(X, a, k)
    fit = rr.ppf.fit_decoder(X, d, X.shape[1], 3)
    with torch.no_grad():
        z = fit["model"].encode(fit["x64"][torch.as_tensor(a, dtype=torch.long)])
    geo = rr.ppf.decoder_geometry(fit["curvature_model"], z)
    return {"X": X, "y": np.asarray(data["labels"]["lin"], float), "a": a, "panel": panel, "geo": geo, "d": d}


def test_probe_panel_matches_published_construction(smoke):
    s = smoke
    pp = rr.probe_panel(s["X"], s["y"], s["a"], s["panel"], (100.0, 100.0))
    y_hat = rr.runner._oof_predictions_for_label(s["X"], s["y"], 100.0, rr.pcp.N_OOF_FOLDS, rr.pcp.OOF_FOLD_SEED)
    loc = rr.pcp.local_r2_panel(s["y"], y_hat, s["panel"]["indices"], rr.pcp.MIN_FINITE_NEIGHBOURS)
    np.testing.assert_array_equal(pp["r2"], loc["r2"])
    ks = [kk for kk in rr.ppf.MULTISCALE_KS if kk <= s["panel"]["indices"].shape[1]]
    assert pp["Z_multi"].shape == (len(s["a"]), len(ks) + 2)


def test_extended_controls_and_partials(smoke):
    s = smoke
    pp = rr.probe_panel(s["X"], s["y"], s["a"], s["panel"], (100.0, 100.0))
    w, b0 = rr.global_probe(s["X"], s["y"], 100.0)
    sq = rr.split_quantities(s["X"], s["y"], s["a"], s["panel"], s["geo"], w, b0, s["d"])
    Z_ext = rr.extended_controls(pp["Z_multi"], sq["cols"], sq["roughness"])
    assert Z_ext.shape[1] == pp["Z_multi"].shape[1] + 2
    np.testing.assert_array_equal(Z_ext[:, -2], sq["cols"]["hess_label"])
    parts = rr.partials(sq["cols"], pp["r2"], Z_ext, 50)
    ref = rr.ppf.partial_row(sq["cols"][rr.MISMATCH], pp["r2"], Z_ext, 50)
    assert parts[rr.MISMATCH]["partial"] == ref["partial"] and set(parts) == {rr.MISMATCH, rr.ALIGN}


def test_refuses_geometry_sha_mismatch(tmp_path, monkeypatch):
    g = tmp_path / "g.npz"; np.savez(g, anchor_idx=np.arange(3))
    monkeypatch.setattr(sys, "argv", ["x", "--encoder", "vit_base", "--geometry-npz", str(g), "--geometry-sha256", "0" * 64,
                                      "--threads", "8", "--record-path", str(tmp_path / "r.jsonl")])
    with pytest.raises(SystemExit, match="sha256"):
        rr.main()
    assert not (tmp_path / "r.jsonl").exists()


def test_smoke_end_to_end(tmp_path, monkeypatch):
    rec = tmp_path / "11_review_robustness_smoke.jsonl"
    monkeypatch.setattr(sys, "argv", ["x", "--smoke", "--threads", "8", "--record-path", str(rec), "--n-perm", "20", "--n-boot", "30"])
    rr.main()
    rows = [json.loads(l) for l in rec.read_text().splitlines()]
    assert rows[0]["row"] == "environment"
    res = [r for r in rows if r["row"] == "result"]
    assert {(r["label"], r["alpha_mode"]) for r in res} == {(l, m) for l in ("lin", "nonlin_with_nan") for m in ("published", "tuned")}
    for r in res:
        assert np.isfinite(r["partials"]["published_controls"][rr.MISMATCH]["partial"])
        assert set(r["bootstrap"]) == {"16", "32", "64"} and "heldout" in r and "surrogate" in r and "cf" in r
    assert all(r["alpha"] == 100.0 for r in res if r["alpha_mode"] == "published")


def test_robust_refuses_thread_mismatch(tmp_path, monkeypatch):
    cfrec = tmp_path / "cf.jsonl"; cfrec.write_text(json.dumps({"row": "environment", "threads": 12}) + "\n")
    g = tmp_path / "g.npz"; np.savez(g, anchor_idx=np.arange(3))
    monkeypatch.setattr(sys, "argv", ["x", "--encoder", "e", "--geometry-npz", str(g), "--threads", "8",
                                      "--published-cf-record", str(cfrec), "--record-path", str(tmp_path / "r.jsonl")])
    with pytest.raises(SystemExit, match="threads"):
        rr.main()
    assert not (tmp_path / "r.jsonl").exists()


def test_geometry_sha_optional_and_recorded(tmp_path, monkeypatch):
    """No --geometry-sha256: the run proceeds past the sha check and fails later on the missing label table, not on the sha."""
    g = tmp_path / "g.npz"; np.savez(g, anchor_idx=np.arange(3))
    monkeypatch.setattr(sys, "argv", ["x", "--encoder", "e", "--geometry-npz", str(g), "--threads", "8",
                                      "--label-table", str(tmp_path / "missing.parquet"), "--label-table-sha256", "0" * 64,
                                      "--record-path", str(tmp_path / "r.jsonl")])
    with pytest.raises((SystemExit, FileNotFoundError)) as e:
        rr.main()
    assert "geometry sha256" not in str(e.value)
