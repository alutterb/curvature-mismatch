"""New-path twins for review-robustness (spec 4.3 step 13): the molecule loaders of tests/test_domain_flags.py and the
in-process rr.main() runs of tests/test_review_robustness.py, through config_from_args, the package readers and
experiments.review_robustness.main(argv)."""
import json

import numpy as np
import pandas as pd
import pytest
from _twins import _load, _toy_files

from curvyprobes import runtime
from curvyprobes.experiments import review_robustness


@pytest.fixture
def threads8(monkeypatch):
    """The thread count a policy would have applied (cli.py applies it before the import; here it is set directly)."""
    monkeypatch.setattr(runtime, "_applied", 8)


def _robust_cfg(e, t, rows):
    args = review_robustness.build_parser().parse_args(
        ["--record-path", "r.jsonl", "--labels", "gap,mu", "--label-map", "identity", "--expected-rows", str(rows),
         "--parquet-path", str(e), "--embedding-column", "toy_molecules", "--label-table", str(t)])
    return review_robustness.config_from_args(args)


def test_molecule_loaders_through_the_package_readers(tmp_path):
    X, e, t = _toy_files(tmp_path)
    data = _load(_robust_cfg(e, t, 50), pd.read_parquet(t))
    assert data["X"].shape == (50, 8)
    np.testing.assert_allclose(np.linalg.norm(data["X"], axis=1), 1.0)
    frame = pd.read_parquet(t)
    np.testing.assert_array_equal(data["labels"]["gap"], frame["gap"].to_numpy())
    np.testing.assert_array_equal(data["labels"]["mu"], frame["mu"].to_numpy())     # -99 is a value here, not a sentinel


def test_wrong_expected_rows_refuses(tmp_path):
    _, e, t = _toy_files(tmp_path)
    with pytest.raises(RuntimeError, match="expected 51"):
        _load(_robust_cfg(e, t, 51), pd.read_parquet(t))


def test_robust_refuses_geometry_sha_mismatch(tmp_path, threads8):
    g = tmp_path / "g.npz"; np.savez(g, anchor_idx=np.arange(3))
    with pytest.raises(SystemExit, match="sha256"):
        review_robustness.main(["--encoder", "vit_base", "--geometry-npz", str(g), "--geometry-sha256", "0" * 64,
                                "--threads", "8", "--record-path", str(tmp_path / "r.jsonl")])
    assert not (tmp_path / "r.jsonl").exists()


def test_robust_refuses_thread_mismatch(tmp_path, threads8):
    cfrec = tmp_path / "cf.jsonl"; cfrec.write_text(json.dumps({"row": "environment", "threads": 12}) + "\n")
    g = tmp_path / "g.npz"; np.savez(g, anchor_idx=np.arange(3))
    with pytest.raises(SystemExit, match="threads"):
        review_robustness.main(["--encoder", "e", "--geometry-npz", str(g), "--threads", "8", "--published-cf-record",
                                str(cfrec), "--record-path", str(tmp_path / "r.jsonl")])
    assert not (tmp_path / "r.jsonl").exists()


def test_robust_smoke_end_to_end(tmp_path, threads8):
    rec = tmp_path / "11_review_robustness_smoke.jsonl"
    review_robustness.main(["--smoke", "--threads", "8", "--record-path", str(rec), "--n-perm", "20", "--n-boot", "30"])
    rows = [json.loads(line) for line in rec.read_text().splitlines()]
    assert rows[0]["row"] == "environment"
    res = [r for r in rows if r["row"] == "result"]
    assert {(r["label"], r["alpha_mode"]) for r in res} == {(lab, m) for lab in ("lin", "nonlin_with_nan") for m in ("published", "tuned")}
    assert all(r["alpha"] == 100.0 for r in res if r["alpha_mode"] == "published")
