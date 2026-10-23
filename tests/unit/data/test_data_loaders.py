"""data/labels.py and data/embeddings.py against physics_labels.py's adapters (spec 4.3 step 7): same arrays, same
cache files, same frames, and the adapters still read the pl globals at call time."""
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "curvature-experiment"))

from curvyprobes.data import embeddings, labels  # noqa: E402
from pu_manifold import cache  # noqa: E402
from pu_manifold import physics_labels as pl  # noqa: E402


def _parquet(path, n=6, width=768):
    X = np.random.default_rng(0).standard_normal((n, width))
    pq.write_table(pa.table({"emb": pa.array(X.tolist(), type=pa.list_(pa.float64()))}), path)
    return X


def test_sealed_loader_same_arrays_and_cache_files(tmp_path, monkeypatch):
    X = _parquet(tmp_path / "e.parquet")
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "old")
    (tmp_path / "old").mkdir()
    old = pl.load_physics_embeddings(parquet_path=str(tmp_path / "e.parquet"), column="emb", expected_rows=6)
    new = embeddings.load_physics_embeddings(str(tmp_path / "e.parquet"), "emb", 6, True, tmp_path / "new")
    for k in ("X", "row_norm"):
        assert np.array_equal(old[k], new[k])
    assert {k: v for k, v in old.items() if k not in ("X", "row_norm")} == {k: v for k, v in new.items() if k not in ("X", "row_norm")}
    assert np.allclose(np.linalg.norm(new["X"], axis=1), 1.0) and np.allclose(new["row_norm"], np.linalg.norm(X, axis=1))
    names = sorted(p.name for p in (tmp_path / "old").iterdir())
    assert names == sorted(p.name for p in (tmp_path / "new").iterdir()) and len(names) == 2
    for n in names:
        assert (tmp_path / "old" / n).read_bytes() == (tmp_path / "new" / n).read_bytes()


def test_sealed_adapter_reads_the_expected_rows_global_at_call_time(tmp_path, monkeypatch):
    _parquet(tmp_path / "e.parquet")
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(pl, "EXPECTED_N_PHYSICS_ROWS", 7)
    with pytest.raises(ValueError, match="expected n_expected=7"):
        pl.load_physics_embeddings(parquet_path=str(tmp_path / "e.parquet"), column="emb")


def test_label_shards_same_frame_and_globals_read_at_call_time(monkeypatch):
    table = pa.table({"a": [1.0, 2.0], "b": [3.0, -99.0]})
    seen = []
    monkeypatch.setattr(pq, "read_schema", lambda url: seen.append(url) or table.schema)
    monkeypatch.setattr(pq, "read_table", lambda url, columns=None: table.select(columns))
    monkeypatch.setattr(pl, "LABEL_N_SHARDS", 2)
    old = pl.load_label_table(["b"], expected_rows=4)
    new = labels.load_label_table(["b"], 4, pl.LABEL_REPO, pl.LABEL_REVISION, pl.LABEL_SPLIT, 2)
    assert old.equals(new) and list(new["b"]) == [3.0, -99.0, 3.0, -99.0]
    assert seen == [pl._shard_url(0), labels.shard_url(0, pl.LABEL_REPO, pl.LABEL_REVISION, pl.LABEL_SPLIT, 2)]
    monkeypatch.setattr(pl, "LABEL_REVISION", "v9")
    assert "@v9/" in pl._shard_url(1)


def test_canonical_label_names_the_revision_given(monkeypatch):
    monkeypatch.setattr(pl, "LABEL_REVISION", "vX")
    with pytest.raises(KeyError, match="revision='vX'"):
        pl.canonical_label({"other": [1.0]}, "mag_r", {"mag_r": "MAG"}, (-99.0,))
    with pytest.raises(KeyError, match="revision='v2.0'"):
        labels.canonical_label({"other": [1.0]}, "mag_r", {"mag_r": "MAG"}, (-99.0,))


def test_pure_label_functions_are_the_package_objects():
    for name in ("resolve_hf_cache_dir", "mask_sentinels", "assert_expected_rows", "shifted_pairing", "_hf_cache_env_override"):
        assert getattr(pl, name) is getattr(labels, name), name
