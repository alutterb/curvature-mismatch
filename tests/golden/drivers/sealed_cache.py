"""Pre-seed the sealed physics-embeddings cache entry (spec 4.2 step 2, sealed loaders): the tree's own loader computes
the cache stem and cfg; the arrays are the fixture embeddings, row-normalised by the tree's own subsample.l2_normalize.

Run with EFFDIM_CACHE_DIR set to the case cache. Usage:
  python sealed_cache.py --tree T --embeddings E.parquet --column C --expected-rows N [--bad-manifest]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


class _Captured(Exception):
    pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True); ap.add_argument("--embeddings", required=True)
    ap.add_argument("--column", required=True); ap.add_argument("--expected-rows", type=int, required=True)
    ap.add_argument("--bad-manifest", action="store_true", help="write a manifest whose cfg differs (error case)")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.tree) / "curvature-experiment"))
    from pu_manifold import cache, subsample
    from pu_manifold import physics_labels as pl
    pl.EXPECTED_N_PHYSICS_ROWS = a.expected_rows          # as the runner's --expected-rows does
    seen = {}

    def capture(*args):                # (stem, cfg, compute_fn), or (cache_dir, stem, cfg, compute_fn) in the package
        seen.update(stem=args[-3], cfg=args[-2])
        raise _Captured

    pl.cache.npz_cache = capture
    if (Path(a.tree) / "src" / "curvyprobes").is_dir():     # P3 step 7 on: the sealed loader lives in the package
        from curvyprobes.data import embeddings
        embeddings.npz_cache = capture
    try:
        pl.load_physics_embeddings()
    except _Captured:
        pass
    col = pq.read_table(a.embeddings, columns=[a.column]).column(a.column).to_pylist()
    X, row_norm = subsample.l2_normalize(np.asarray(col, dtype=np.float64))
    np.savez(cache.cache_path(seen["stem"], "npz"), X=X, row_norm=row_norm)
    cfg = dict(seen["cfg"], normalize=False) if a.bad_manifest else seen["cfg"]
    cache._write_manifest(seen["stem"], cfg)
    print(json.dumps({"stem": seen["stem"], "cfg": seen["cfg"]}, sort_keys=True))


if __name__ == "__main__":
    main()
