"""Label reads (spec 5.4 data/labels.py): the revision-pinned sharded Hugging Face read with its HF_HOME override,
sentinel masking, row-count check, canonical label and shifted pairing of pu_manifold/physics_labels.py. The local
label-table readers and load_physics join at steps 9 and 10."""

import os
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

import numpy as np

from curvyprobes.config import prereg_labels


if TYPE_CHECKING:
    from types import TracebackType

    import pandas as pd


def resolve_hf_cache_dir() -> Optional[str]:
    """The first of :data:`HF_CACHE_ENV_VARS` set (non-empty) in the environment, else ``None``
    meaning the library default. Reads the environment only; sets nothing. The execution host
    may point this at a different disk (09-06); the library default is preserved when unset."""
    for var in prereg_labels.HF_CACHE_ENV_VARS:
        value = os.environ.get(var)
        if value:
            return value
    return None


def mask_sentinels(y: Any, sentinels: Any) -> np.ndarray:
    """Float64 copy of ``y`` with every value equal to any entry of ``sentinels``, and every
    non-finite value, set to ``np.nan``. Guard first: raise ``ValueError`` on a non-1-D input."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"mask_sentinels: y must be one-dimensional; got shape {arr.shape}.")
    out = arr.copy()
    sentinel_list = list(sentinels)
    if sentinel_list:
        sentinel_arr = np.asarray(sentinel_list, dtype=np.float64)
        is_sentinel = np.isin(out, sentinel_arr)
        out[is_sentinel] = np.nan
    out[~np.isfinite(out)] = np.nan
    return out


def assert_expected_rows(n_seen: int, n_expected: int, what: str) -> None:
    """Exact integer comparison, raising ``ValueError`` naming both counts and ``what``. Equal
    row count is NOT the alignment proof (D9-05); this check exists only to catch a silently
    changed upstream file."""
    if int(n_seen) != int(n_expected):
        raise ValueError(
            f"assert_expected_rows: {what} has n_seen={int(n_seen)} rows; expected "
            f"n_expected={int(n_expected)}. This is NOT the alignment proof (D9-05) -- it only "
            "catches a silently changed upstream file."
        )


def shifted_pairing(n: int, shift: int) -> np.ndarray:
    """``(np.arange(n) + shift) % n``. Every alignment uses all ``n`` pairs and no row is
    dropped at any shift magnitude. Raise ``ValueError`` when ``n < 1``."""
    if n < 1:
        raise ValueError(f"shifted_pairing: n={n} must be at least 1.")
    return (np.arange(n) + shift) % n


def canonical_label(
    table: Any, name: str, column_map: Dict[str, str], sentinels: Any, revision: str = prereg_labels.LABEL_REVISION
) -> np.ndarray:
    """Resolve ``name`` through ``column_map``, raise ``KeyError`` naming both the canonical
    name, the resolved raw column and the revision when the column is absent, then return
    :func:`mask_sentinels` of the column as float64."""
    if name not in column_map:
        raise KeyError(
            f"canonical_label: canonical name={name!r} is not a key of column_map (known: {sorted(column_map)!r})."
        )
    raw_column = column_map[name]
    columns = getattr(table, "columns", None)
    has_column = (raw_column in columns) if columns is not None else (raw_column in table)
    if not has_column:
        raise KeyError(
            f"canonical_label: canonical name={name!r} resolves to raw column={raw_column!r} "
            f"at revision={revision!r}, which is absent from the table."
        )
    values = np.asarray(table[raw_column], dtype=np.float64)
    return mask_sentinels(values, sentinels)


# Environment variable this module temporarily exports resolve_hf_cache_dir()'s resolved value
# into, for the duration of a read only, and only when not already set; huggingface_hub's
# `hf://` filesystem handler consults HF_HOME directly; HF_CACHE_ENV_VARS may name a different
# variable (e.g. HF_DATASETS_CACHE) that resolve_hf_cache_dir checks first.
_HF_HOME_ENV_VAR = "HF_HOME"


def shard_url(index: int, repo: str, revision: str, split: str, n_shards: Optional[int]) -> str:
    """``hf://datasets/{LABEL_REPO}@{LABEL_REVISION}/data/{LABEL_SPLIT}-{index:05d}-of-
    {LABEL_N_SHARDS:05d}.parquet``. The revision lives in the URL fragment, not a keyword
    that a future caller could omit (RESEARCH.md Pitfall 1). Raises ``ValueError`` naming the
    index and the (possibly UNSET) shard count when ``index`` is outside
    ``range(LABEL_N_SHARDS)``, including when ``LABEL_N_SHARDS`` itself is UNSET."""
    if n_shards is None or index not in range(n_shards):
        raise ValueError(f"_shard_url: index={index} is outside range(LABEL_N_SHARDS={n_shards!r}).")
    return f"hf://datasets/{repo}@{revision}/data/{split}-{index:05d}-of-{n_shards:05d}.parquet"


class _hf_cache_env_override:
    """Context manager: exports :func:`resolve_hf_cache_dir`'s resolved value into
    :data:`_HF_HOME_ENV_VAR` for the duration of a read, ONLY when that variable is not
    already set in the environment; an execution host that has already set ``HF_HOME`` (or
    any other :data:`HF_CACHE_ENV_VARS` entry the library itself consults) is never
    overridden. Restores the prior (absent) state on exit, never leaving a stray env var set
    across calls."""

    def __enter__(self) -> None:
        self._did_set = False
        resolved = resolve_hf_cache_dir()
        if resolved is not None and _HF_HOME_ENV_VAR not in os.environ:
            os.environ[_HF_HOME_ENV_VAR] = resolved
            self._did_set = True
        return None

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        if self._did_set:
            os.environ.pop(_HF_HOME_ENV_VAR, None)


def load_label_table(columns: Any, expected_rows: int, repo: str, revision: str, split: str, n_shards: int) -> Any:
    """Column-projected, revision-pinned read of ``LABEL_REPO@LABEL_REVISION``'s
    ``LABEL_SPLIT`` shards, concatenated in ascending shard-index order (the entire basis of
    the positional row-index join with the embeddings side,
    :data:`LABEL_SHARD_ORDER_RULE`). ``expected_rows`` defaults to ``None`` meaning
    ``EXPECTED_N_PHYSICS_ROWS``, overridable for the same pre-freeze reason
    :func:`load_physics_embeddings` documents. Raises ``RuntimeError`` naming the first UNSET
    label-source constant (:func:`_require_label_source_constants`) when the repo/revision/
    split/shard-count are not yet frozen.

    Before the first shard read, verifies shard 0's schema contains every requested column and
    raises ``KeyError`` naming the missing column(s), the repository and the revision when it
    does not, so a future ``v3.0`` fails loudly instead of silently returning an empty label
    set. After concatenation, raises ``ValueError`` on a zero-row result and calls
    :func:`assert_expected_rows` against the resolved expected row count.

    Honours :func:`resolve_hf_cache_dir` by exporting its resolved value into the environment
    for the duration of the read only if not already set (:class:`_hf_cache_env_override`),
    never overriding a value the execution host chose.

    Returns a ``pandas.DataFrame``.
    """
    column_list = list(columns)
    import pyarrow as pa
    import pyarrow.parquet as pq

    tables = []
    with _hf_cache_env_override():
        for index in range(n_shards):
            url = shard_url(index, repo, revision, split, n_shards)
            if index == 0:
                schema_names = set(pq.read_schema(url).names)
                missing = [c for c in column_list if c not in schema_names]
                if missing:
                    raise KeyError(
                        f"load_label_table: column(s) {missing!r} are absent from "
                        f"{repo!r} at revision={revision!r} (checked shard 0's "
                        f"schema: {url!r})."
                    )
            tables.append(pq.read_table(url, columns=column_list))

    full_table = pa.concat_tables(tables)
    frame = full_table.to_pandas()

    n_rows = len(frame)
    if n_rows == 0:
        raise ValueError(
            f"load_label_table: concatenated read of {n_shards} shards from {repo!r}@{revision!r} returned zero rows."
        )
    assert_expected_rows(n_rows, expected_rows, "label table")
    return frame


def load_physics(
    label_csv: str,
    load_embeddings: Callable[[], Dict[str, Any]],
    load_label_table: Callable[..., Any],
    column_map: Dict[str, str],
    sentinels: Any,
    assumed_offset: int,
    in_dim: int,
    revision: str,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    emb = load_embeddings()
    X, n_rows = emb["X"], emb["n_rows"]
    print(f"[load] physics embeddings n_rows={n_rows} {time.monotonic() - t0:.1f}s", flush=True)
    table = load_label_table(columns=list(column_map.values()))
    offset_perm = shifted_pairing(n_rows, assumed_offset)
    labels = {
        name: canonical_label(table, name, column_map, sentinels, revision)[offset_perm]
        for name in label_csv.split(",")
    }
    return {"X": np.asarray(X, dtype=np.float64), "labels": labels, "in_dim": in_dim}


def read_label_frame(
    frame: pd.DataFrame,
    default_expected_rows: Optional[int],
    columns: Iterable[str],
    expected_rows: Optional[int] = None,
) -> pd.DataFrame:
    out = frame[list(columns)].reset_index(drop=True)
    want = expected_rows if expected_rows is not None else default_expected_rows
    if len(out) != want:
        raise RuntimeError(f"label table has {len(out)} rows, expected {want}")
    return out


def read_label_frame_installed(
    frame: pd.DataFrame,
    installed_expected_rows: Optional[int],
    columns: Iterable[str],
    expected_rows: Optional[int] = None,
) -> pd.DataFrame:
    out = frame[list(columns)].reset_index(drop=True)
    want = expected_rows if expected_rows is not None else installed_expected_rows
    if want is not None and len(out) != want:
        raise RuntimeError(f"label table has {len(out)} rows, expected {want}")
    return out
