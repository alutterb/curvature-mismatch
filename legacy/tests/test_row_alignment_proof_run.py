"""Unit tests for ``pu_manifold.physics_labels`` -- the Phase 9 row-alignment / loader module: the row-alignment runner (in legacy/tests from P3 step 15, on the frozen package). Split from curvature-experiment/tests/test_physics_labels.py (P3 step 14)."""
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # legacy/: the frozen package
from _pu_manifold_ff3bd61 import physics_labels as pl  # noqa: E402


_RUNNER_PATH = (
    Path(__file__).resolve().parents[1] / "runners" / "09_row_alignment_proof_run.py"
)


@pytest.fixture(scope="module")
def runner():
    """Loads `09_row_alignment_proof_run.py` as a module by file path -- it is not a package
    member (`curvature-experiment/runners/` is a plain directory, not a `pu_manifold` package member,
    and its module name starts with a digit), mirroring
    `test_crossmodal_curvature_run.py`'s own precedent."""
    spec = importlib.util.spec_from_file_location("row_alignment_proof_run_under_test", _RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manifest_mode_writes_no_statistic_key(runner, monkeypatch, tmp_path):
    """Behavioural pin on the metadata-only rule (D9-18): monkeypatch the loaders to return
    small stub arrays, run the manifest code path against a temporary record path inside a
    temporary output root, and assert every written row parses as JSON and carries no key
    named `r2`, `rho` or `p`. Holds even if the code is refactored, unlike a source grep."""
    monkeypatch.setattr(runner.pcp, "resolve_output_root", lambda: tmp_path)

    def fake_load_physics_embeddings(**kwargs):
        return {
            "X": np.zeros((5, 3)), "row_norm": np.ones(5), "n_rows": 5, "n_features": 3,
            "source_url": "stub://embeddings", "normalization": "stub",
        }

    def fake_load_label_table(columns, expected_rows=None):
        return pd.DataFrame({name: [1.0, 2.0, -99.0, np.nan, 3.0] for name in columns})

    monkeypatch.setattr(runner.pl, "load_physics_embeddings", fake_load_physics_embeddings)
    monkeypatch.setattr(runner.pl, "load_label_table", fake_load_label_table)

    record_path = tmp_path / "09_data_manifest_stub.jsonl"
    args = runner.build_arg_parser().parse_args(
        [
            "--mode", "manifest",
            "--candidate-columns", "col_a", "col_b",
            "--record-path", str(record_path),
        ]
    )

    ok = runner.run_manifest(args)
    assert ok is True

    lines = record_path.read_text().strip().splitlines()
    assert len(lines) > 0
    for line in lines:
        row = json.loads(line)
        assert "r2" not in row
        assert "rho" not in row
        assert "p" not in row
        assert "passed" not in row
