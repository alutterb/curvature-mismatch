"""Review robustness: the reviewer's concerns 2-5 on the published five encoders, from their stored decoder geometry.

2 validation-tuned probe (nested RidgeCV for OOF predictions, RidgeCV for the global w), every published quantity
  at alpha = 100 and alpha*; 3 target-difficulty controls (hess_label, local label roughness) and a held-out Delta R^2
  on cluster-split anchors; 4 cluster-bootstrap intervals and thinned-anchor partials; 5 surrogate (S_model) vs
  exact data-side (S) change in local R^2 at t = 1.

REPRODUCTION GUARD. At alpha = 100 the runner recomputes the published partials and counterfactual summaries from the
same stored geometry and compares them with the published records (read through sweep/extract.py) before writing any
new number; any difference stops the run.

NOT PRE-REGISTERED, GATES NOTHING. Reads only; writes only its own record.
"""

import importlib.util
import os
import sys
from pathlib import Path

DIAGNOSTICS_ROOT = Path(__file__).resolve().parent
NOTEBOOK_ROOT = DIAGNOSTICS_ROOT.parent


def _runner(name: str, alias: str):
    spec = importlib.util.spec_from_file_location(alias, DIAGNOSTICS_ROOT / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pfs = _runner("09_physics_probe_facing_split_run.py", "physics_probe_facing_split_run")
ns = _runner("09_physics_normal_scaling_run.py", "physics_normal_scaling_run")
th = _runner("09_physics_normal_scaling_thin_run.py", "physics_normal_scaling_thin_run")
ppf, adj, runner = pfs.ppf, pfs.adj, pfs.runner

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from typing import Any, Dict, List, Tuple  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

from pu_manifold import linear_probe  # noqa: E402
from pu_manifold import physics_curvature_probe as pcp  # noqa: E402
from sweep import extract  # noqa: E402


from curvyprobes.experiments import review_robustness as _experiment  # noqa: E402  (P3 step 10)
from curvyprobes.experiments.review_robustness import (  # noqa: E402,F401  (P3 step 10)
    ALIGN,
    BLOCKS_MAIN,
    BLOCKS_SENS,
    BOOT_SEED,
    CF_KEYS,
    CF_SEED,
    CF_VARIANTS,
    COLUMNS,
    EXPECTED_LABELS,
    EXPERIMENT,
    MISMATCH,
    MISMATCH_DEC,
    N_BOOT,
    N_SPLITS,
    PUBLISHED_ALPHA,
    SIGN_THR,
    THIN_THR,
    TOLERANCE,
    _ols_r2_heldout,
    analyse_label,
    build_parser,
    cf_tables,
    cluster_bootstrap,
    counterfactual,
    enforce_reproduction,
    extended_controls,
    guard_summary,
    heldout_delta_r2,
    overlap_blocks,
    partials,
    published_reference,
    reference_gaps,
    reproduction_diffs,
    split_quantities,
    surrogate_fidelity,
    thinned_partial,
    threads_of,
)


from curvyprobes.probes.ridge import ALPHA_GRID, global_probe, oof_predictions_grid as oof_predictions, select_alpha  # noqa: E402,F401  (P3 step 10)


from curvyprobes.probes.panels import probe_panel  # noqa: E402,F401  (P3 step 10)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install_shims(parquet_path, column, label_table):
    """The published runners' loader shims (counterfactual runner main): read this parquet and this label table."""
    ppf.pl.PHYSICS_PARQUET_PATH = parquet_path
    ppf.pl.PHYSICS_COLUMN = column

    def _load_embeddings(parquet_path=None, column=None, expected_rows=None, normalize=True):
        import pyarrow.parquet as pq
        path = parquet_path or ppf.pl.PHYSICS_PARQUET_PATH; col = column or ppf.pl.PHYSICS_COLUMN
        tbl = pq.read_table(path, columns=[col])
        raw = np.stack([np.asarray(v, dtype=np.float64) for v in tbl.column(col).to_pylist()])
        want = expected_rows or ppf.pl.EXPECTED_N_PHYSICS_ROWS
        if raw.shape[0] != want:
            raise RuntimeError(f"{path}: {raw.shape[0]} rows, expected {want}")
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        X = raw / np.maximum(norms, 1e-12) if normalize else raw
        return {"X": X, "n_rows": int(X.shape[0]), "n_features": int(X.shape[1])}
    ppf.pl.load_physics_embeddings = _load_embeddings
    import pandas as pd
    frame = pd.read_parquet(label_table)

    def _load_label_table(columns, expected_rows=None):
        out = frame[list(columns)].reset_index(drop=True)
        want = expected_rows if expected_rows is not None else ppf.pl.EXPECTED_N_PHYSICS_ROWS
        if len(out) != want:
            raise RuntimeError(f"label table has {len(out)} rows, expected {want}")
        return out
    ppf.pl.load_label_table = _load_label_table


def main() -> None:
    """Entry (P3 step 10): experiments/review_robustness.py parses sys.argv and runs."""
    _experiment.main()


if __name__ == "__main__":
    main()
