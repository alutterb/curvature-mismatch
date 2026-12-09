"""Label reads (spec 5.4 data/labels.py): the revision-pinned sharded Hugging Face read with its HF_HOME override,
sentinel masking, row-count check, canonical label and shifted pairing of pu_manifold/physics_labels.py, the local
label-table readers and load_physics."""

import contextlib
import os
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, Optional

import numpy as np

from curvyprobes.config import prereg_labels


if TYPE_CHECKING:
    import pandas as pd


def resolve_hf_cache_dir() -> Optional[str]:
    """The value of the first non-empty variable of `HF_CACHE_ENV_VARS`, else None; reads only, sets nothing.

    The execution host may point this at a different disk (09-06); the library default is preserved when unset.
    """
    for name in prereg_labels.HF_CACHE_ENV_VARS:
        value = os.environ.get(name)
        if value:
            return value
    return None


def mask_sentinels(y: Any, sentinels: Any) -> np.ndarray:
    """A float64 copy of the 1-D `y` with sentinel and non-finite values set to NaN."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"mask_sentinels: y must be one-dimensional; got shape {arr.shape}.")
    out = arr.copy()
    sentinel_values = list(sentinels)
    if sentinel_values:
        out[np.isin(out, np.asarray(sentinel_values, dtype=np.float64))] = np.nan
    out[~np.isfinite(out)] = np.nan
    return out


def assert_expected_rows(n_seen: int, n_expected: int, what: str) -> None:
    """Raise unless `n_seen == n_expected`.

    Equal row count is NOT the alignment proof (D9-05); this check exists only to catch a silently changed upstream
    file.
    """
    if int(n_seen) != int(n_expected):
        raise ValueError(
            f"assert_expected_rows: {what} has n_seen={int(n_seen)} rows; expected n_expected={int(n_expected)}. "
            f"This is NOT the alignment proof (D9-05) -- it only catches a silently changed upstream file."
        )


def shifted_pairing(n: int, shift: int) -> np.ndarray:
    """The cyclic row permutation `(i + shift) % n`."""
    if n < 1:
        raise ValueError(f"shifted_pairing: n={n} must be at least 1.")
    return (np.arange(n) + shift) % n


def canonical_label(
    table: Any,
    name: str,
    column_map: Dict[str, str],
    sentinels: Any,
    revision: str = prereg_labels.LABEL_REVISION,
) -> np.ndarray:
    """The sentinel-masked float64 column of `table` that the canonical label `name` maps to."""
    if name not in column_map:
        raise KeyError(
            f"canonical_label: canonical name={name!r} is not a key of column_map (known: {sorted(column_map)!r})."
        )
    raw_column = column_map[name]
    present = raw_column in table.columns if hasattr(table, "columns") else raw_column in table
    if not present:
        raise KeyError(
            f"canonical_label: canonical name={name!r} resolves to raw column={raw_column!r} at "
            f"revision={revision!r}, which is absent from the table."
        )
    return mask_sentinels(np.asarray(table[raw_column], dtype=np.float64), sentinels)


# huggingface_hub's hf:// filesystem handler consults HF_HOME directly; HF_CACHE_ENV_VARS may
# name a different variable (e.g. HF_DATASETS_CACHE) that resolve_hf_cache_dir checks first.
_HF_HOME_ENV_VAR = "HF_HOME"


def shard_url(index: int, repo: str, revision: str, split: str, n_shards: Optional[int]) -> str:
    """The hf:// URL of one parquet shard of `repo@revision`.

    The revision lives in the URL, not a keyword that a future caller could omit (RESEARCH.md Pitfall 1).
    """
    if n_shards is None or index not in range(n_shards):
        raise ValueError(f"_shard_url: index={index} is outside range(LABEL_N_SHARDS={n_shards!r}).")
    return f"hf://datasets/{repo}@{revision}/data/{split}-{index:05d}-of-{n_shards:05d}.parquet"


@contextlib.contextmanager
def _hf_cache_env_override() -> Iterator[None]:
    """Point HF_HOME at the resolved cache directory for the duration, unless HF_HOME is already set."""
    resolved = resolve_hf_cache_dir()
    did_set = False
    if resolved is not None and _HF_HOME_ENV_VAR not in os.environ:
        os.environ[_HF_HOME_ENV_VAR] = resolved
        did_set = True
    try:
        yield
    finally:
        if did_set:
            os.environ.pop(_HF_HOME_ENV_VAR, None)


def load_label_table(columns: Any, expected_rows: int, repo: str, revision: str, split: str, n_shards: int) -> Any:
    """Column-projected, revision-pinned read of `split`'s `n_shards` shards of `repo@revision`, concatenated in
    ascending shard-index order (the positional row join with the embeddings relies on it: LABEL_SHARD_ORDER_RULE)."""
    import pyarrow
    import pyarrow.parquet as pq

    column_list = list(columns)
    tables = []
    with _hf_cache_env_override():
        for index in range(n_shards):
            url = shard_url(index, repo, revision, split, n_shards)
            if index == 0:
                schema_names = set(pq.read_schema(url).names)
                missing = [c for c in column_list if c not in schema_names]
                if missing:
                    raise KeyError(
                        f"load_label_table: column(s) {missing!r} are absent from {repo!r} at revision={revision!r} "
                        f"(checked shard 0's schema: {url!r})."
                    )
            tables.append(pq.read_table(url, columns=column_list))
    frame = pyarrow.concat_tables(tables).to_pandas()
    if len(frame) == 0:
        raise ValueError(
            f"load_label_table: concatenated read of {n_shards} shards from {repo!r}@{revision!r} returned zero rows."
        )
    assert_expected_rows(len(frame), expected_rows, "label table")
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
    """The Physics embeddings and the comma-separated canonical labels, paired at `assumed_offset` (embeddings read
    first, then labels)."""
    t0 = time.monotonic()
    emb = load_embeddings()
    X, n_rows = emb["X"], emb["n_rows"]
    print(f"[load] physics embeddings n_rows={n_rows} {time.monotonic() - t0:.1f}s", flush=True)
    table = load_label_table(columns=list(column_map.values()))  # keyword: the readers are partials
    offset_perm = shifted_pairing(n_rows, assumed_offset)
    labels = {
        name: canonical_label(table, name, column_map, sentinels, revision)[offset_perm]
        for name in label_csv.split(",")
    }
    return {"X": np.asarray(X, dtype=np.float64), "labels": labels, "in_dim": in_dim}


def _read_label_frame(
    frame: "pd.DataFrame", columns: Iterable[str], want: Optional[int], skip_unset: bool
) -> "pd.DataFrame":
    out = frame[list(columns)].reset_index(drop=True)
    if want is None and skip_unset:
        return out
    if len(out) != want:
        raise RuntimeError(f"label table has {len(out)} rows, expected {want}")
    return out


def read_label_frame(
    frame: "pd.DataFrame",
    default_expected_rows: Optional[int],
    columns: Iterable[str],
    expected_rows: Optional[int] = None,
) -> "pd.DataFrame":
    """The `columns` of a label frame read at call time, with a row-count check (an unset count always fails)."""
    want = expected_rows if expected_rows is not None else default_expected_rows
    return _read_label_frame(frame, columns, want, skip_unset=False)


def read_label_frame_installed(
    frame: "pd.DataFrame",
    installed_expected_rows: Optional[int],
    columns: Iterable[str],
    expected_rows: Optional[int] = None,
) -> "pd.DataFrame":
    """The `columns` of a label frame installed by the command; the row-count check is skipped when no count is set."""
    want = expected_rows if expected_rows is not None else installed_expected_rows
    return _read_label_frame(frame, columns, want, skip_unset=True)
