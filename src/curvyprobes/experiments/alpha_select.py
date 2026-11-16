"""Alpha selection only: per label, the tuned ridge alpha (alpha*) of probes/alpha_star.py and its R^2.

Stage 1 of the alpha* plan (docs/next-steps.md). Reads the embeddings and the label table, writes one record with
the fold alphas, alpha*, the nested OOF R^2 and the OOF R^2 at alpha = 100 per label. No geometry, no mismatch, no
partials. The geometry runs read this record through --alpha-table once it is committed.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from curvyprobes import runtime
from curvyprobes.config import prereg_labels, prereg_stats
from curvyprobes.config.schema import data_config
from curvyprobes.data.embeddings import physics_readers
from curvyprobes.data.labels import load_physics
from curvyprobes.experiments.real_r1_inputs import QM9_LABEL_TABLE_SHA, QM9_LABELS
from curvyprobes.fixtures import load_smoke
from curvyprobes.probes.alpha_star import GRID, nested_select
from curvyprobes.storage.paths import experiment_root
from curvyprobes.storage.records import append, git_rev_parse, sha256_file, utc_now


EXPERIMENT = "alpha-select"


QM9_ROWS = 130744  # molecules.yaml expected_rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--encoder", type=str, default="smoke", help="recorded name of the encoder")
    p.add_argument("--smoke", action="store_true", help="the synthetic smoke dataset instead of the physics data")
    p.add_argument("--parquet-path", type=str, default=None)
    p.add_argument("--embedding-column", type=str, default=None)
    p.add_argument("--label-table", type=str, default=None)
    p.add_argument("--label-table-sha256", type=str, default=None, help="refuse a label table with another sha256")
    p.add_argument("--labels", type=str, default=None, help="default: the domain's pre-registered labels")
    p.add_argument(
        "--domain", choices=("galaxy", "qm9"), default="galaxy",
        help="qm9: the molecule table (one column per label, no sentinels) and its row count",
    )  # fmt: skip
    p.add_argument("--record-path", type=str, required=True)
    p.add_argument("--threads", type=int, default=8)
    return p


def run(args: argparse.Namespace) -> None:
    assert runtime.applied_threads() == args.threads, (runtime.applied_threads(), args.threads)
    record_path = Path(args.record_path).resolve()
    if record_path.exists():
        raise SystemExit(f"refusing to append to an existing record: {record_path}")
    t0 = time.monotonic()
    qm9 = args.domain == "qm9"
    if args.labels is None:
        galaxy = (prereg_labels.PRIMARY_LABEL,) + prereg_labels.SECONDARY_LABELS
        args.labels = ",".join(QM9_LABELS if qm9 else galaxy)
    if qm9 and args.label_table_sha256 is None:
        args.label_table_sha256 = QM9_LABEL_TABLE_SHA
    lab_sha = None
    if args.smoke:
        data = load_smoke(argparse.Namespace(seed=20260905))
    else:
        import pandas as pd

        lab_sha = sha256_file(args.label_table)
        if args.label_table_sha256 is not None and lab_sha != args.label_table_sha256:
            raise SystemExit(f"label table sha256 {lab_sha} != expected {args.label_table_sha256}")
        cfg = data_config(
            args.labels,
            args.parquet_path,
            args.embedding_column,
            args.label_table,
            QM9_ROWS if qm9 else None,
            "identity" if qm9 else "galaxy",
            None,
            "local_call_time",
        )
        data = load_physics(
            args.labels,
            *physics_readers(cfg, pd.read_parquet(args.label_table)),
            dict(cfg.labels.column_map),
            cfg.labels.sentinels,
            cfg.assumed_offset,
            prereg_stats.AE_IN_DIM,
            cfg.labels.revision,
        )
    X, labels = data["X"], data["labels"]
    import sklearn

    append(
        {
            "experiment": EXPERIMENT,
            "row": "environment",
            "encoder": args.encoder,
            "domain": args.domain,
            "timestamp": utc_now(),
            "repo_head": git_rev_parse(experiment_root().parent),
            "threads": args.threads,
            "smoke": bool(args.smoke),
            "parquet_path": args.parquet_path,
            "embedding_column": args.embedding_column,
            "label_table": args.label_table,
            "label_table_sha256": lab_sha,
            "labels": list(labels),
            "n": int(X.shape[0]),
            "in_dim": int(X.shape[1]),
            "grid": list(GRID),
            "n_folds": prereg_stats.N_OOF_FOLDS,
            "fold_seed": prereg_stats.OOF_FOLD_SEED,
            "rule": "docs/alpha-star-amendment.md",
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "python": sys.version.split()[0],
        },
        record_path,
    )
    for name, y in labels.items():
        sel = nested_select(X, np.asarray(y, dtype=np.float64))
        sel.pop("y_hat")
        append(
            {
                "experiment": EXPERIMENT,
                "row": "result",
                "encoder": args.encoder,
                "label": name,
                "timestamp": utc_now(),
                **sel,
            },
            record_path,
        )
        edge = "  AT GRID EDGE" if sel["at_grid_edge"] else ""
        print(
            f"[{args.encoder}] {name}: fold alphas {sel['fold_alphas']} alpha* {sel['alpha_star']:g} "
            f"OOF R2 {sel['oof_r2']:.3f} (alpha=100: {sel['oof_r2_at_100']:.3f}) {time.monotonic() - t0:.0f}s{edge}",
            flush=True,
        )
    print(f"DONE {args.encoder} -> {record_path}")


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    parser = build_parser()
    if prog is not None:
        parser.prog = prog
    run(parser.parse_args(argv))
