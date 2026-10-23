"""Shared inputs of the new-path twins (spec 4.3 step 13): toy molecule-style parquet files and the load path of the
physics commands through the package readers."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from curvyprobes.config import prereg_stats
from curvyprobes.data.embeddings import physics_readers
from curvyprobes.data.labels import load_physics


def _toy_files(tmp_path, n=50, D=8):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n, D)).astype(np.float32)
    e = tmp_path / "e.parquet"
    pq.write_table(pa.table({"toy_molecules": pa.array(X.tolist(), type=pa.list_(pa.float32()))}), e)
    t = tmp_path / "t.parquet"
    pd.DataFrame({"qm9_index": np.arange(1, n + 1), "gap": rng.standard_normal(n), "mu": np.full(n, -99.0)}).to_parquet(t, index=False)
    return X, e, t


def _load(cfg, frame):
    return load_physics(cfg.labels, *physics_readers(cfg.data, frame), dict(cfg.data.labels.column_map),
                        cfg.data.labels.sentinels, cfg.data.assumed_offset, prereg_stats.AE_IN_DIM, cfg.data.labels.revision)
