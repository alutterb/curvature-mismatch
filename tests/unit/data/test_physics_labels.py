"""Unit tests for ``pu_manifold.physics_labels``, the Phase 9 row-alignment / loader module: the label and embedding loaders. Split from curvature-experiment/tests/test_physics_labels.py (P3 step 14)."""
from _helpers.paths import CE  # noqa: E402  (P3 step 14)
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
sys.path.insert(0, str(CE))
from pu_manifold import physics_labels as pl  # noqa: E402
from curvyprobes.data import labels


def test_shifted_pairing_wraps_and_is_a_permutation():
    for n in (5, 50):
        for shift in (0, 1, -1, n, -n, 3 * n + 2, -(3 * n + 2)):
            result = labels.shifted_pairing(n, shift)
            assert np.array_equal(np.sort(result), np.arange(n))


def test_shifted_pairing_raises_on_empty():
    with pytest.raises(ValueError):
        labels.shifted_pairing(0, 1)


def test_mask_sentinels_converts_only_sentinels_and_nonfinite():
    y = np.array([1.0, -99.0, 2.5, np.inf, -np.inf, np.nan, -99.0, 3.0])
    out = labels.mask_sentinels(y, (-99.0,))
    expected_nan_positions = np.array([False, True, False, True, True, True, True, False])
    assert np.array_equal(np.isnan(out), expected_nan_positions)
    kept = ~expected_nan_positions
    assert np.array_equal(out[kept], y[kept])

    with pytest.raises(ValueError):
        labels.mask_sentinels(y.reshape(2, 4), (-99.0,))


def test_canonical_label_raises_naming_column_and_revision(monkeypatch):
    monkeypatch.setattr(pl, "LABEL_REVISION", "v2.0")
    table = pd.DataFrame({"mag_r_desi": [1.0, 2.0, 3.0]})
    column_map = {"mag_r": "mag_r_desi_typo"}  # deliberately absent from the table

    with pytest.raises(KeyError) as excinfo:
        pl.canonical_label(table, "mag_r", column_map, sentinels=(-99.0,))
    message = str(excinfo.value)
    assert "mag_r" in message
    assert "mag_r_desi_typo" in message
    assert "v2.0" in message

    # Happy path: resolves and masks sentinels.
    good_map = {"mag_r": "mag_r_desi"}
    values = pl.canonical_label(table, "mag_r", good_map, sentinels=(-99.0,))
    assert np.array_equal(values, np.array([1.0, 2.0, 3.0]))

    with pytest.raises(KeyError):
        pl.canonical_label(table, "not_a_canonical_name", good_map, sentinels=())


def test_assert_expected_rows_is_exact_integer_comparison():
    labels.assert_expected_rows(100, 100, "physics embeddings")  # must not raise
    with pytest.raises(ValueError) as excinfo:
        labels.assert_expected_rows(99, 100, "physics embeddings")
    message = str(excinfo.value)
    assert "99" in message
    assert "100" in message
    assert "physics embeddings" in message


def _set_label_source_constants(monkeypatch, n_shards=2, repo="Smith42/galaxies", revision="v2.0", split="test"):
    monkeypatch.setattr(pl, "LABEL_REPO", repo)
    monkeypatch.setattr(pl, "LABEL_REVISION", revision)
    monkeypatch.setattr(pl, "LABEL_SPLIT", split)
    monkeypatch.setattr(pl, "LABEL_N_SHARDS", n_shards)


def test_shard_url_pins_revision(monkeypatch):
    _set_label_source_constants(monkeypatch, n_shards=16, repo="Smith42/galaxies", revision="v2.0", split="test")

    for index in range(16):
        url = pl._shard_url(index)
        assert url == f"hf://datasets/Smith42/galaxies@v2.0/data/test-{index:05d}-of-00016.parquet"
        assert "v2.0" in url

    with pytest.raises(ValueError, match="outside range"):
        pl._shard_url(-1)
    with pytest.raises(ValueError, match="outside range"):
        pl._shard_url(16)


def test_shard_url_raises_when_shard_count_is_unset(monkeypatch):
    # LABEL_N_SHARDS is now frozen (16) at module scope post-09-05, so this test explicitly
    # monkeypatches it back to UNSET (None) to prove _shard_url does not raise TypeError from
    # range(None); it must raise ValueError instead.
    monkeypatch.setattr(pl, "LABEL_N_SHARDS", None)
    with pytest.raises(ValueError, match="outside range"):
        pl._shard_url(0)


def test_load_label_table_raises_on_missing_column(monkeypatch):
    _set_label_source_constants(monkeypatch, n_shards=1)
    stub_table = pa.Table.from_pydict({"dr8_id": ["a", "b"], "mag_r_desi": [1.0, 2.0]})

    monkeypatch.setattr(pq, "read_schema", lambda url: stub_table.schema)
    monkeypatch.setattr(pq, "read_table", lambda url, columns=None: stub_table.select(columns))

    with pytest.raises(KeyError) as excinfo:
        pl.load_label_table(["mag_r_desi", "not_a_real_column"], expected_rows=2)
    message = str(excinfo.value)
    assert "not_a_real_column" in message
    assert "Smith42/galaxies" in message
    assert "v2.0" in message


def test_load_label_table_raises_on_row_count_mismatch(monkeypatch):
    _set_label_source_constants(monkeypatch, n_shards=2)
    tables_by_shard = {
        0: pa.Table.from_pydict({"mag_r_desi": [1.0, 2.0, 3.0]}),
        1: pa.Table.from_pydict({"mag_r_desi": [4.0, 5.0]}),
    }

    def fake_read_schema(url):
        return tables_by_shard[0].schema

    def fake_read_table(url, columns=None):
        for index, table in tables_by_shard.items():
            if f"{index:05d}-of-" in url:
                return table.select(columns) if columns else table
        raise AssertionError(f"unexpected url {url!r}")

    monkeypatch.setattr(pq, "read_schema", fake_read_schema)
    monkeypatch.setattr(pq, "read_table", fake_read_table)

    with pytest.raises(ValueError) as excinfo:
        pl.load_label_table(["mag_r_desi"], expected_rows=10)
    message = str(excinfo.value)
    assert "5" in message
    assert "10" in message


def test_load_label_table_raises_on_empty_read(monkeypatch):
    _set_label_source_constants(monkeypatch, n_shards=1)
    empty_table = pa.Table.from_pydict({"mag_r_desi": pa.array([], type=pa.float64())})

    monkeypatch.setattr(pq, "read_schema", lambda url: empty_table.schema)
    monkeypatch.setattr(pq, "read_table", lambda url, columns=None: empty_table.select(columns))

    with pytest.raises(ValueError, match="zero rows"):
        pl.load_label_table(["mag_r_desi"], expected_rows=5)


def test_load_label_table_concatenates_shards_in_ascending_order(monkeypatch):
    _set_label_source_constants(monkeypatch, n_shards=2)
    tables_by_shard = {
        0: pa.Table.from_pydict({"mag_r_desi": [1.0, 2.0]}),
        1: pa.Table.from_pydict({"mag_r_desi": [3.0, 4.0]}),
    }

    def fake_read_schema(url):
        return tables_by_shard[0].schema

    def fake_read_table(url, columns=None):
        for index, table in tables_by_shard.items():
            if f"{index:05d}-of-" in url:
                return table.select(columns) if columns else table
        raise AssertionError(f"unexpected url {url!r}")

    monkeypatch.setattr(pq, "read_schema", fake_read_schema)
    monkeypatch.setattr(pq, "read_table", fake_read_table)

    frame = pl.load_label_table(["mag_r_desi"], expected_rows=4)
    assert list(frame["mag_r_desi"]) == [1.0, 2.0, 3.0, 4.0]
