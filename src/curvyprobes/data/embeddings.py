"""Embedding reads (spec 5.4 data/embeddings.py): the sealed Physics loader with its npz cache, from
pu_manifold/physics_labels.py. The parquet shim readers, the thin reader and the float32 list reader join at steps 10
and 11."""

import functools
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, cast

import numpy as np

from curvyprobes.config import prereg_labels
from curvyprobes.config.schema import DataConfig
from curvyprobes.data import labels
from curvyprobes.data.labels import _hf_cache_env_override, assert_expected_rows
from curvyprobes.data.sampling import l2_normalize
from curvyprobes.storage.paths import cache_dir, config_key, npz_cache


def load_physics_embeddings(
    resolved_path: Optional[str],
    resolved_column: Optional[str],
    resolved_expected_rows: Optional[int],
    normalize: bool,
    cache_dir: Path,
) -> Dict[str, Any]:
    """Column-projected read of the Physics ViT-B embeddings parquet. ``parquet_path``,
    ``column`` and ``expected_rows`` each default to ``None`` meaning "read the frozen
    constant" (``PHYSICS_PARQUET_PATH``, ``PHYSICS_COLUMN``, ``EXPECTED_N_PHYSICS_ROWS``); an
    explicit value overrides it; the override path is what lets ``--mode manifest`` run
    before the freeze without weakening any post-freeze call site, which passes nothing and
    therefore gets the frozen values. Raises ``RuntimeError`` naming the UNSET constant(s) when
    no override is supplied and the frozen value is still UNSET.

    Reads with ``pyarrow.parquet.read_table(path, columns=[column])``, converts to a float64
    ``(n, 768)`` array, raises ``ValueError`` when the table has zero rows or the width is not
    768, then calls :func:`assert_expected_rows` against the resolved expected row count. When
    ``normalize`` is true the array is passed through ``subsample.l2_normalize`` and the raw
    (pre-normalization) row norms are returned alongside it, so the sphere premise the radial
    curvature decomposition rests on can be checked numerically later; ``EMBEDDING_NORMALIZATION``
    is recorded in the returned dict as provenance regardless.

    Caches the result under ``cache.npz_cache`` keyed on a cfg dict carrying the resolved URL,
    column name, expected row count and normalisation, so a re-run on the execution host does
    not re-download and a changed upstream file (a different resolved cfg) misses the cache
    rather than silently reusing a stale array.

    Returns ``{"X", "row_norm", "n_rows", "n_features", "source_url", "normalization"}``.
    """
    if resolved_path is None or resolved_column is None or resolved_expected_rows is None:
        raise RuntimeError(
            "load_physics_embeddings: PHYSICS_PARQUET_PATH/PHYSICS_COLUMN/"
            "EXPECTED_N_PHYSICS_ROWS is UNSET and no override was supplied for it. No Physics "
            "number may be computed before the freeze (D9-18); see assert_preregistered."
        )

    normalization = prereg_labels.EMBEDDING_NORMALIZATION if normalize else "none (normalize=False)"
    cfg = {
        "source_url": resolved_path,
        "column": resolved_column,
        "expected_rows": int(resolved_expected_rows),
        "normalize": bool(normalize),
        "normalization": normalization,
    }

    def _compute() -> Dict[str, np.ndarray]:
        import pyarrow.parquet as pq

        with _hf_cache_env_override():
            table = pq.read_table(resolved_path, columns=[resolved_column])
        n_rows = table.num_rows
        if n_rows == 0:
            raise ValueError(f"load_physics_embeddings: read of {resolved_path!r} returned zero rows.")
        assert_expected_rows(n_rows, resolved_expected_rows, "physics embeddings")

        raw = np.asarray(table.column(resolved_column).to_pylist(), dtype=np.float64)
        if raw.ndim != 2 or raw.shape[1] != 768:
            raise ValueError(
                f"load_physics_embeddings: expected width 768, got shape {raw.shape} from "
                f"column {resolved_column!r} of {resolved_path!r}."
            )

        if normalize:
            X, row_norm = l2_normalize(raw)
        else:
            X = raw
            row_norm = np.linalg.norm(raw, axis=1)
        return {"X": X, "row_norm": row_norm}

    stem = f"physics_embeddings_{config_key(cfg)}"
    arrays = npz_cache(cache_dir, stem, cfg, _compute)

    return {
        "X": arrays["X"],
        "row_norm": arrays["row_norm"],
        "n_rows": int(arrays["X"].shape[0]),
        "n_features": int(arrays["X"].shape[1]),
        "source_url": resolved_path,
        "normalization": normalization,
    }


def read_parquet_embeddings(
    default_path: Optional[str],
    default_column: Optional[str],
    default_expected_rows: Optional[int],
    parquet_path: Optional[str] = None,
    column: Optional[str] = None,
    expected_rows: Optional[int] = None,
    normalize: bool = True,
) -> Dict[str, Any]:
    import pyarrow.parquet as pq

    path = parquet_path or default_path
    col = column or default_column
    tbl = pq.read_table(path, columns=[col])
    raw = np.stack([np.asarray(v, dtype=np.float64) for v in tbl.column(col).to_pylist()])
    want = expected_rows or default_expected_rows
    if raw.shape[0] != want:
        raise RuntimeError(f"{path}: {raw.shape[0]} rows, expected {want}")
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    X = raw / np.maximum(norms, 1e-12) if normalize else raw
    print(f"[shim] {path} -> {X.shape}, row norms {norms.min():.4f}-{norms.max():.4f}")
    return {"X": X, "n_rows": int(X.shape[0]), "n_features": int(X.shape[1])}


def physics_readers(data: DataConfig, frame: Any = None) -> Tuple[Callable[[], Dict[str, Any]], Callable[..., Any]]:
    """The two loaders load_physics calls, as a command's DataConfig names them (spec 5.3): the sealed loader on the
    package cache directory or a parquet shim reader; the sharded HF label read or a reader of the label frame the
    command read itself (at the point where the old runner installed its shim)."""
    e, lab = data.embeddings, data.labels
    load_embeddings: Callable[[], Dict[str, Any]]
    if e.reader == "hf_cached":
        load_embeddings = functools.partial(
            load_physics_embeddings, e.parquet_path, e.column, e.expected_rows, e.normalize, cache_dir()
        )
    elif e.reader == "parquet_shim_pfs_ns":
        load_embeddings = functools.partial(read_parquet_embeddings, e.parquet_path, e.column, e.expected_rows)
    elif e.reader == "parquet_shim_rr":
        load_embeddings = functools.partial(read_parquet_embeddings_quiet, e.parquet_path, e.column, e.expected_rows)
    else:
        raise ValueError(f"unknown embeddings reader {e.reader!r}")
    load_label_table: Callable[..., Any]
    if lab.reader == "hf_sharded":
        load_label_table = functools.partial(
            labels.load_label_table,
            expected_rows=lab.expected_rows,  # type: ignore[arg-type]
            repo=lab.repo,
            revision=lab.revision,
            split=lab.split,
            n_shards=lab.n_shards,
        )
    elif lab.reader == "local_call_time":
        load_label_table = functools.partial(labels.read_label_frame, frame, lab.expected_rows)
    elif lab.reader == "local_install_time":
        load_label_table = functools.partial(labels.read_label_frame_installed, frame, lab.expected_rows)
    else:
        raise ValueError(f"unknown label reader {lab.reader!r}")
    return load_embeddings, load_label_table


def read_unit_rows(path: str, col: str) -> np.ndarray:
    import pyarrow.parquet as pq

    tbl = pq.read_table(path, columns=[col])
    raw = np.stack([np.asarray(v, dtype=np.float64) for v in tbl.column(col).to_pylist()])
    return cast(np.ndarray, raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12))


def read_parquet_embeddings_quiet(
    default_path: Optional[str],
    default_column: Optional[str],
    default_expected_rows: Optional[int],
    parquet_path: Optional[str] = None,
    column: Optional[str] = None,
    expected_rows: Optional[int] = None,
    normalize: bool = True,
) -> Dict[str, Any]:
    import pyarrow.parquet as pq

    path = parquet_path or default_path
    col = column or default_column
    tbl = pq.read_table(path, columns=[col])
    raw = np.stack([np.asarray(v, dtype=np.float64) for v in tbl.column(col).to_pylist()])
    want = expected_rows or default_expected_rows
    if raw.shape[0] != want:
        raise RuntimeError(f"{path}: {raw.shape[0]} rows, expected {want}")
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    X = raw / np.maximum(norms, 1e-12) if normalize else raw
    return {"X": X, "n_rows": int(X.shape[0]), "n_features": int(X.shape[1])}
