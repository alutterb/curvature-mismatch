"""--alpha-table on the geometry runners (probes/alpha_star.py): probe-facing-split, normal-scaling and
review-robustness read a committed alpha-select record, use each label's alpha* and fold alphas, and say so."""

import json

import pytest

from curvyprobes import runtime
from curvyprobes.experiments import alpha_select, normal_scaling, probe_facing_split, review_robustness


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture(autouse=True)
def threads8(monkeypatch):
    monkeypatch.setattr(runtime, "_applied", 8)


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    path = tmp_path_factory.mktemp("alpha") / "alpha.jsonl"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(runtime, "_applied", 8)
        alpha_select.main(["--smoke", "--record-path", str(path), "--threads", "8"])
    return path, {r["label"]: r for r in _rows(path) if r["row"] == "result"}


def test_split_uses_each_label_s_alpha_star_and_fold_alphas(tmp_path, table):
    path, sel = table
    assert {r["alpha_star"] for r in sel.values()} != {100.0}  # the smoke labels do not all pick 100
    rec = tmp_path / "split.jsonl"
    probe_facing_split.main(
        [
            "--mode",
            "smoke",
            "--alpha-table",
            str(path),
            "--record-path",
            str(rec),
            "--threads",
            "8",
            "--n-permutations",
            "20",
        ]
    )
    rows = _rows(rec)
    env, res = rows[0], [r for r in rows if r["row"] == "result"]
    assert env["alpha"] is None and env["alpha_table"] == str(path) and len(env["alpha_table_sha256"]) == 64
    for r in res:
        assert r["alpha"] == sel[r["label"]]["alpha_star"]
        assert r["global_oof_r2"] == pytest.approx(sel[r["label"]]["oof_r2"], abs=1e-6)  # same nested OOF probe
    with pytest.raises(SystemExit, match="exclusive"):
        probe_facing_split.main(
            [
                "--mode",
                "smoke",
                "--alpha-table",
                str(path),
                "--alpha",
                "1",
                "--record-path",
                str(tmp_path / "x.jsonl"),
                "--threads",
                "8",
            ]
        )


def test_normal_scaling_takes_a_per_label_alpha(tmp_path, table):
    path, sel = table
    rec = tmp_path / "ns.jsonl"
    normal_scaling.main(["--mode", "smoke", "--alpha-table", str(path), "--record-path", str(rec), "--threads", "8"])
    rows = _rows(rec)
    assert rows[0]["alpha"] is None and rows[0]["alpha_table_sha256"]
    assert {r["label"]: r["alpha"] for r in rows if r["row"] == "result"} == {
        k: v["alpha_star"] for k, v in sel.items()
    }


def test_robustness_alpha_star_mode_and_the_dec_column(tmp_path, table):
    path, sel = table
    rec = tmp_path / "rr.jsonl"
    review_robustness.main(
        [
            "--smoke",
            "--alpha-table",
            str(path),
            "--threads",
            "8",
            "--record-path",
            str(rec),
            "--n-perm",
            "20",
            "--n-boot",
            "30",
        ]
    )
    res = [r for r in _rows(rec) if r["row"] == "result"]
    assert {r["alpha_mode"] for r in res} == {"published", "alpha_star"}
    for r in res:
        assert set(r["partials"]["published_controls"]) == set(review_robustness.COLUMNS)
        assert "hess_mismatch_dec" in r["bootstrap"]["32"] and "hess_mismatch_dec" in r["thinned"]
        if r["alpha_mode"] == "alpha_star":
            assert r["alpha"] == sel[r["label"]]["alpha_star"]
            assert r["fold_alphas"] == sel[r["label"]]["fold_alphas"]
            assert r["global_oof_r2"] == pytest.approx(sel[r["label"]]["oof_r2"], abs=1e-6)
