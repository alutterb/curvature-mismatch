"""Local probes on the real labels: does a probe that bends differently in each neighbourhood read more of the label?

Stage R1 (real_r1.py) found that the paper's tuned probe reads about six tenths of a real label's curvature. This
command asks whether the rest can be read, and what it would buy in local R^2. On top of the optimal (tuned, global)
probe it fits, in each neighbourhood, a correction that changes the probe's curvature only, and scores it on held-out
rows (local_probes_fit.py): along the decoder's 136 normal bending directions (the owner's bend refit, linear in the
embedding), along the decoder's own heights (the same patterns without the scatter off the sheet), and by any
quadratic in the chart (the ceiling). Each label is read next to its linear twins, which have nothing local to find.

Stages, in this order and enforced here: the embeddings, the geometry at the committed anchors and its spectra check;
the gate, label-free (linear targets, quadratics planted on each patch); with --stage planted, stage K's planted
labels (needs the decoder, for every row's latent code); with --stage all, only after the gate has passed, the label
table. Design, constants, predictions: curvature-experiment/results/local-probes/PREREGISTRATION.md.
"""

import argparse
import dataclasses
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_info, threadpool_limits

from curvyprobes.config import prereg_stats
from curvyprobes.config.schema import MULTISCALE_KS, AEConfig
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments.local_probes_fit import (
    LocalConfig,
    anchor_arms,
    bending_frames,
    heldout_shares,
    normal_shares,
    oracle_split,
    planted_curvature,
    stack_anchors,
)
from curvyprobes.experiments.local_probes_summary import (
    GateTolerances,
    arms_row,
    data_side_marks,
    gate_groups,
    gate_row,
    label_marks,
    pool_targets,
    wall_mark,
)
from curvyprobes.experiments.planted_k import _tracked_changes, decoder_gate, load_embeddings, parse_positions
from curvyprobes.experiments.planted_labels import BOOT_SEED, N_BLOCKS, N_BOOT, boot_weights
from curvyprobes.experiments.real_r1 import LABELS, label_fit
from curvyprobes.experiments.real_r1_fit import gate_columns, matched_sigmas, oof_probe
from curvyprobes.experiments.real_r1_inputs import (
    add_domain_flag,
    domain_labels,
    load_geometry,
    load_labels,
    preregistration,
    read_alpha_table,
    reference_paths,
)
from curvyprobes.probes.panels import knn_panel
from curvyprobes.storage.paths import experiment_root
from curvyprobes.storage.records import append, git_rev_parse, read_rows, sha256_file, utc_now


EXPERIMENT = "local-probes"


@dataclass(frozen=True, slots=True)
class GateConfig:
    """The gate's planted quadratics: on each patch, ``n_planted`` with curvature in every pattern and ``n_planted`` in
    the strong band only, added to the first ``2 n_planted`` linear targets at ``share`` of their patch variance."""

    n_planted: int = 4
    seed: int = 20261301
    share: float = 0.06


@dataclass(frozen=True, slots=True)
class RunConfig:
    """The pre-registered sizes; the unit tests shrink them to run the command on a small synthetic sheet."""

    n_anchors: int = prereg_stats.N_ANCHORS
    k: int = prereg_stats.K_NEIGHBOURS
    n_blocks: int = N_BLOCKS
    n_boot: int = N_BOOT
    labels: Tuple[str, ...] = LABELS  # the pre-registered list; a label's position in it seeds its twins
    local: LocalConfig = LocalConfig()
    gate: GateConfig = GateConfig()
    tolerances: GateTolerances = GateTolerances()
    ae: AEConfig = AEConfig()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--encoder", required=True, help="encoder name as in the committed records, e.g. vit_base")
    p.add_argument("--embeddings", required=True, help="an .npz holding X, or a parquet read with --embedding-column")
    p.add_argument("--embedding-column", default=None)
    geometry = p.add_mutually_exclusive_group(required=True)
    geometry.add_argument("--geometry", default=None, help="stored geometry at the anchors: J, Hess, image, anchor_idx")
    geometry.add_argument("--decoder-weights", default=None, help="state dict of the seed-0 decoder")
    p.add_argument("--label-table", default=None, help="the label parquet; read only after the gate has passed")
    p.add_argument("--labels", default=None, help="a subset of the domain's pre-registered labels; default all")
    p.add_argument(
        "--stage", choices=("gate", "planted", "all"), required=True,
        help="gate: label-free; planted: the gate, then stage K's planted labels (needs --decoder-weights); "
        "all: the gate, then the real labels",
    )  # fmt: skip
    p.add_argument("--d", type=int, default=16)
    p.add_argument("--anchors", default=None, help="positions in the anchor draw, START:STOP or a comma list")
    p.add_argument("--out", required=True, help="directory for the record and the per-anchor arrays")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--commit", default=None, help="the code's commit, for a tree deployed without its git directory")
    p.add_argument("--spectra", default=None, help="committed ii-rank spectra of the encoder")
    p.add_argument("--alpha-table", default=None, help="committed alpha-select record of the encoder")
    p.add_argument("--anchor-reference", default=None, help="npz holding the committed anchor_idx")
    p.add_argument("--k2-record", default=None, help="committed stage K record (the planted labels' noise levels)")
    p.add_argument("--r1-record", default=None, help="committed stage R1 record (the optimal probe's captures)")
    add_domain_flag(p)
    return p


def _log(message: str) -> None:
    print(f"[{EXPERIMENT} {utc_now()}] {message}", flush=True)


def _per_anchor(
    X: np.ndarray,
    anchor_idx: np.ndarray,
    neigh: np.ndarray,
    frames: Dict[str, np.ndarray],
    positions: np.ndarray,
    Y: np.ndarray,
    P: np.ndarray,
    finite: np.ndarray,
    cfg: LocalConfig,
    what: str,
    extra: Optional[Any] = None,
) -> Dict[str, np.ndarray]:
    """``anchor_arms`` at every anchor, stacked, with the optimal probe's paper-style local statistics on each patch
    (all its finite rows: local R^2 per penalty, label variance, count). ``extra(i, Xp, Yi, Pi, frame)`` may return more
    per-anchor columns (k, c) and their predictions (a, k, c) to append to the patch's Yi and Pi, and per-anchor
    arrays to keep."""
    rows: List[Optional[Dict[str, np.ndarray]]] = []
    kept: Dict[str, List[np.ndarray]] = {}
    for i in range(len(anchor_idx)):
        idx = neigh[i]
        Xp = X[idx] - X[anchor_idx[i]]
        Yi, Pi, fin = Y[idx], P[:, idx], finite[idx]
        f = {k: frames[k][i] for k in ("Q", "s", "V", "U")}
        if extra is not None:
            cols, preds, arrays = extra(i, Xp, Yi, Pi, f)
            Yi, Pi = np.concatenate([Yi, cols], axis=1), np.concatenate([Pi, preds], axis=2)
            for k, v in arrays.items():
                kept.setdefault(k, []).append(v)
        out = anchor_arms(Xp, f["Q"], f["s"], f["V"], f["U"], Yi, Pi, fin, int(positions[i]), cfg)
        if out is not None:
            bad = [key for key, value in out.items() if not np.isfinite(value).all()]
            if bad:  # an entered anchor has only finite sums; a NaN here would be zeroed silently when pooled
                raise SystemExit(f"{what}: anchor position {positions[i]}: non-finite {bad}")
            y, p = Yi[fin], Pi[:, fin]
            sst = ((y - y.mean(0)) ** 2).sum(0)
            out.update(
                {
                    "local_r2": 1.0 - ((y - p) ** 2).sum(1) / sst,
                    "local_variance": y.var(0),
                    "n_finite": np.array(fin.sum()),
                }
            )
        rows.append(out)
        if i % 64 == 0:
            _log(f"{what}: anchor {i + 1}/{len(anchor_idx)}")
    like = next(r for r in rows if r is not None)
    stacked = stack_anchors(rows, like)
    stacked.update({k: np.stack(v) for k, v in kept.items()})
    return stacked


def gate_targets(
    X: np.ndarray, table: Dict[str, Dict[str, Any]], cfg: RunConfig
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Stage R1's gate targets: linear functions of the embedding along 8 principal and 8 random directions, each
    noise-free and with ``gate_n_draws`` noisy copies at the noise level where their out-of-fold R^2 at the tuned
    penalty is the median of the labels' committed values. Returns the targets (n, 16 (1 + draws)), ordered by
    direction then [noise-free, copies], their out-of-fold predictions at the fixed and the tuned penalty, and facts
    for the record."""
    r1 = cfg.local.r1
    cols, star, target, width = gate_columns(X, table, r1)
    n_dir, n_draws = cols.shape[1] // width, r1.gate_n_draws
    P = oof_probe(X, cols, [(r1.alpha_fixed,) * r1.n_folds, (star,) * r1.n_folds], r1)
    Y, Pt = cols.copy(), P.copy()
    sigmas = []
    for j in range(n_dir):
        block = slice(j * width, (j + 1) * width)
        sig = matched_sigmas(cols[:, block], P[1][:, block], target)
        sigmas.append(sig.tolist())
        Y[:, j * width + 1 : (j + 1) * width] = cols[:, [j * width]] + sig * cols[:, j * width + 1 : (j + 1) * width]
        Pt[:, :, j * width + 1 : (j + 1) * width] = (
            P[:, :, [j * width]] + sig * P[:, :, j * width + 1 : (j + 1) * width]
        )
    return (
        Y,
        Pt,
        {"alpha_tuned": star, "noise_target_r2": target, "noise_sd": sigmas, "n_directions": n_dir, "n_draws": n_draws},
    )


def run_gate(
    X: np.ndarray,
    anchor_idx: np.ndarray,
    neigh: np.ndarray,
    frames: Dict[str, np.ndarray],
    positions: np.ndarray,
    W: np.ndarray,
    table: Dict[str, Dict[str, Any]],
    cfg: RunConfig,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """The gate, label-free. Targets: stage R1's linear targets; and, on each patch, quadratics planted on the first
    2 n_planted directions' first noisy copy and on their noise-free target (``planted_curvature``), which the
    optimal probe cannot see. Also the oracle step's gain split on the planted targets, and what each normal
    coordinate is on the patch, in sample (``normal_shares``) and held out (``heldout_shares``)."""
    Y, P, facts = gate_targets(X, table, cfg)
    g = cfg.gate
    width = 1 + cfg.local.r1.gate_n_draws
    base = np.arange(2 * g.n_planted) * width  # the planted targets' directions: noise-free column, then first copy

    def extra(
        i: int, Xp: np.ndarray, Yi: np.ndarray, Pi: np.ndarray, f: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        u = Xp @ f["Q"]
        q = planted_curvature(u, f["V"], g.seed, int(positions[i]), g.n_planted, cfg.local.r1.strong[1])
        noisy, clean = Yi[:, base + 1], Yi[:, base]
        gamma = np.sqrt(g.share * noisy.var(0))
        cols = np.concatenate([noisy + gamma * q, clean + gamma * q], axis=1)
        preds = np.concatenate([Pi[:, :, base + 1], Pi[:, :, base]], axis=2)
        truth = np.concatenate([clean + gamma * q] * 2, axis=1)
        split = np.stack([oracle_split(cols, preds[a], truth, u, int(positions[i]), cfg.local) for a in range(2)])
        shares = normal_shares(Xp, f["Q"], f["s"], f["V"], f["U"])
        held = heldout_shares(Xp, f["Q"], f["s"], f["V"], f["U"], int(positions[i]), cfg.local)
        return cols, preds, {"oracle_split": split, "normal_shares": shares, "heldout_shares": held}

    sums = _per_anchor(
        X, anchor_idx, neigh, frames, positions, Y, P, np.ones(X.shape[0], bool), cfg.local, "gate", extra
    )
    pooled = pool_targets(sums, gate_groups(cfg))
    row, marks = gate_row(pooled, W, facts, cfg, cfg.tolerances)
    return row, marks, pooled


def run_planted(
    X: np.ndarray,
    Z: np.ndarray,
    anchor_idx: np.ndarray,
    neigh: np.ndarray,
    frames: Dict[str, np.ndarray],
    positions: np.ndarray,
    W: np.ndarray,
    table: Dict[str, Dict[str, Any]],
    k2_record: Path,
    cfg: RunConfig,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Stage K's K2 labels (even, flip, linear; eight draws each), noise-free and with stage K's noise, read from its
    committed record, at the tuned penalty and the fixed one. Label-free: these are labels we wrote."""
    from curvyprobes.experiments.planted_k2 import KINDS, K2Config, add_noise, plant

    k2 = K2Config()
    Yc, _ = plant(Z, X, k2)
    noise = next(r for r in read_rows(k2_record) if r.get("row") == "k2")["noise"]["variance"]
    variance = np.array([v for kind in KINDS for v in noise[kind]])
    Y = np.concatenate([Yc, add_noise(Yc, variance, k2)], axis=1)
    star = float(np.median([t["alpha_star"] for t in table.values()]))
    r1 = cfg.local.r1
    P = oof_probe(X, Y, [(r1.alpha_fixed,) * r1.n_folds, (star,) * r1.n_folds], r1)
    sums = _per_anchor(X, anchor_idx, neigh, frames, positions, Y, P, np.ones(X.shape[0], bool), cfg.local, "planted")
    groups = {
        f"{kind}{tag}": [k2.column(kind, j, noisy) for j in range(k2.n_draws)]
        for noisy, tag in ((False, ""), (True, "_noisy"))
        for kind in KINDS
    }  # each kind's eight draws pooled, noise-free and noisy
    sums = pool_targets(sums, groups)
    row = arms_row(sums, W, list(groups), cfg)
    row.update({"row": "planted", "noise_variance": variance.tolist(), "alpha_tuned": star})
    return row, sums


def label_columns(
    index: int, name: str, y: np.ndarray, entry: Dict[str, Any], X: np.ndarray, cfg: RunConfig
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """One real label and its linear twins, as stage R1 builds them: the label's tuned ridge fit on all its finite rows
    is the linear part s, and twin j is s + sigma_j eps_j with sigma_j matched to the label's out-of-fold R^2 at the
    tuned penalty. Checks that the probe is the paper's and that the R^2 is the committed one. Returns the columns
    [y, s, twins] on all rows (NaN where y is not finite), their out-of-fold predictions (2, n, 10) and facts."""
    fin, cols, preds, sigmas, gaps, oof_r2 = label_fit(index, name, y, entry, X, cfg.local.r1)
    yf = y[fin]
    cols[:, 2:] = cols[:, [1]] + sigmas * cols[:, 2:]
    preds[:, :, 2:] = preds[:, :, [1]] + sigmas * preds[:, :, 2:]
    Y = np.full((X.shape[0], cols.shape[1]), np.nan)
    P = np.full((2, X.shape[0], cols.shape[1]), np.nan)
    Y[fin], P[:, fin] = cols, preds
    facts = {
        "n_finite": int(fin.sum()),
        "alpha_star": entry["alpha_star"],
        "fold_alphas": list(entry["fold_alphas"]),
        "oof_r2_fixed": oof_r2[0],
        "oof_r2_tuned": oof_r2[1],
        "oof_r2_committed": entry["oof_r2"],
        "probe_gap_vs_paper_path": gaps,
        "twin_noise_sd_over_label_sd": (sigmas / yf.std()).tolist(),
    }
    return Y, P, facts


def run(
    args: argparse.Namespace, cfg: Optional[RunConfig] = None, labels: Optional[Dict[str, np.ndarray]] = None
) -> Path:
    """Run the stages under the thread cap and return the record's path. ``labels`` (the unit tests) replaces the
    read of the label table."""
    with threadpool_limits(limits=args.threads):
        return _run(args, cfg or RunConfig(labels=domain_labels(args.domain, LABELS)), labels)


def _run(args: argparse.Namespace, cfg: RunConfig, labels: Optional[Dict[str, np.ndarray]]) -> Path:
    out = Path(args.out)
    base = f"local_probes_{args.encoder}_d{args.d}" + ("" if args.stage == "all" else f"_{args.stage}")
    record, arrays_path = out / f"{base}.jsonl", out / f"{base}.npz"
    for path in (record, arrays_path):
        if path.exists():
            raise SystemExit(f"refusing to write over an existing record: {path}")
    if args.stage == "all" and labels is None and args.label_table is None:
        raise SystemExit("--stage all needs --label-table")
    if args.stage == "all" and args.anchors is not None:
        raise SystemExit("--stage all reads the labels on every anchor; use --stage gate with --anchors")
    if args.stage == "planted" and args.decoder_weights is None:
        raise SystemExit("--stage planted needs --decoder-weights: the planted labels use every row's latent code")
    names = tuple((args.labels or ",".join(cfg.labels)).split(","))
    unknown = [name for name in names if name not in cfg.labels]
    if unknown:
        raise SystemExit(f"{unknown} are not in the pre-registered list {list(cfg.labels)}")
    repo = experiment_root().parent
    prereg = preregistration(args.domain, EXPERIMENT)
    head = args.commit or git_rev_parse(repo)
    if args.stage == "all" and labels is None and (head is None or not prereg.exists()):
        raise SystemExit("a run that reads the labels records its commit and the pre-registration: pass --commit")
    refs = reference_paths(args)
    results = experiment_root() / "results"
    refs["k2_record"] = Path(
        args.k2_record or results / "planted-k" / "records" / f"planted_k_{args.encoder}_d{args.d}.jsonl"
    )
    refs["r1_record"] = Path(
        args.r1_record
        or (prereg.parent if args.domain == "qm9" else results / "real-r1")
        / "records"
        / f"real_r1_{args.encoder}_d{args.d}.jsonl"
    )
    t0 = time.monotonic()

    X = load_embeddings(args.embeddings, args.embedding_column)
    draw = anchor_indices(
        X.shape[0], prereg_stats.SPLIT_SEED, prereg_stats.HOLDOUT_FRACTION, cfg.n_anchors, prereg_stats.ANCHOR_DRAW_SEED
    )["anchor_idx"]
    if not np.array_equal(draw, np.load(refs["anchor_reference"])["anchor_idx"]):
        raise SystemExit(f"the anchor draw differs from the committed anchors in {refs['anchor_reference']}")
    positions = parse_positions(args.anchors, cfg.n_anchors)
    anchor_idx = draw[positions]
    geo, source = load_geometry(args, X, draw, positions, cfg.ae)
    frames = bending_frames(geo["J"], geo["Hess"], geo["image"])
    spectra = decoder_gate(frames["s"], np.load(refs["spectra"])["s_insphere"][positions].astype(np.float64))
    _log(f"spectra check passed: median {spectra['gate_median']:.3g}, 95th percentile {spectra['gate_p95']:.3g}")
    panel = knn_panel(X, anchor_idx, cfg.k)
    neigh = panel["indices"]
    log_radius = np.column_stack([np.log(panel["distances"][:, kk - 1]) for kk in MULTISCALE_KS if kk <= cfg.k])
    W = boot_weights(neigh, cfg.n_blocks, cfg.n_boot, BOOT_SEED)
    table = read_alpha_table(refs["alpha_table"], X)
    missing = [name for name in names if name not in table]
    if missing:
        raise SystemExit(f"{refs['alpha_table']}: no alpha* for {missing}")

    append(
        {
            "experiment": EXPERIMENT,
            "row": "environment",
            "encoder": args.encoder,
            "domain": args.domain,
            "d": args.d,
            "stage": args.stage,
            "timestamp": utc_now(),
            "repo_head": head,
            "repo_tracked_changes": None if args.commit else _tracked_changes(repo),
            "preregistration_sha256": sha256_file(prereg) if prereg.exists() else None,
            "threads": args.threads,
            "threadpools": [{k: p[k] for k in ("user_api", "internal_api", "num_threads")} for p in threadpool_info()],
            "embeddings": str(args.embeddings),
            "embeddings_sha256": sha256_file(args.embeddings),
            "n": int(X.shape[0]),
            "in_dim": int(X.shape[1]),
            **source,
            **spectra,
            "references": {k: {"path": str(v), "sha256": sha256_file(v)} for k, v in refs.items() if v.exists()},
            "n_anchors": int(len(positions)),
            "positions": args.anchors or "all",
            "k": cfg.k,
            "n_blocks": min(cfg.n_blocks, len(positions)),
            "n_boot": cfg.n_boot,
            "boot_seed": BOOT_SEED,
            "labels": list(names),
            "constants": {"local": dataclasses.asdict(cfg.local), "gate": dataclasses.asdict(cfg.gate)},
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "python": sys.version.split()[0],
        },
        record,
    )

    def emit(**row: Any) -> None:
        append({"experiment": EXPERIMENT, "encoder": args.encoder, **row}, record)

    arrays: Dict[str, Any] = {
        "positions": positions,
        "anchor_idx": anchor_idx,
        "boot_counts": W.astype(np.uint16),
        "log_radius": log_radius.astype(np.float32),
        "strengths": frames["s"].astype(np.float32),
    }

    def save(prefix: str, sums: Dict[str, np.ndarray]) -> None:
        arrays.update(
            {f"{prefix}_{k}": v.astype(np.uint16 if v.dtype.kind == "i" else np.float32) for k, v in sums.items()}
        )
        np.savez_compressed(arrays_path, **arrays)

    row, marks, sums = run_gate(X, anchor_idx, neigh, frames, positions, W, table, cfg)
    save("gate", sums)
    emit(**row, timestamp=utc_now())
    for m in marks:
        emit(stage="gate", **m)
        _log(f"{m['id']}: {m['result']} (value {m['value']})")
    if any(m["result"] != "held" for m in marks):
        raise SystemExit("the gate failed: no real label was read")
    for m in data_side_marks(row, cfg):
        emit(stage="data_side", **m)
        _log(f"{m['id']}: {m['result']} (value {m['value']})")
    n_bands = len(cfg.local.r1.bands)
    height = [v["decoder_height"] for v in list(row["normal_coordinate_shares"].values())[:n_bands]]

    if args.stage == "planted":
        import torch

        from curvyprobes.experiments.planted_k import PlantedConfig, load_decoder

        model, _ = load_decoder(args, X, PlantedConfig(ae=cfg.ae))
        with torch.no_grad():
            Z = model.encode(torch.as_tensor(X, dtype=torch.float64)).numpy()
        row, sums = run_planted(X, Z, anchor_idx, neigh, frames, positions, W, table, refs["k2_record"], cfg)
        save("planted", sums)
        emit(**row, timestamp=utc_now())

    if args.stage == "all":
        if labels is None:
            labels = load_labels(args.label_table, names, X, args.domain)
        r1_rows = {r["label"]: r for r in read_rows(refs["r1_record"]) if r.get("row") == "label"}
        for name in names:
            t1 = time.monotonic()
            Y, P, facts = label_columns(cfg.labels.index(name), name, labels[name], table[name], X, cfg)
            sums = _per_anchor(X, anchor_idx, neigh, frames, positions, Y, P, np.isfinite(Y[:, 0]), cfg.local, name)
            save(name, sums)  # after every label: a later stop keeps the sums so far
            target_names = ["label", "linear_part"] + [f"twin_{j}" for j in range(cfg.local.r1.n_twins)]
            row = arms_row(sums, W, target_names, cfg)
            r1 = r1_rows[name]
            r1_capture = {k: r1["penalties"]["tuned"][k]["capture"]["value"][-1] for k in ("label", "twin")}
            checks, marks = label_marks(name, sums, W, r1_capture, cfg)
            wall, wall_m = wall_mark(name, sums, W, height, cfg)
            marks.append(wall_m)
            emit(row="label", label=name, twin_seed_index=cfg.labels.index(name), **facts, **row, **checks, wall=wall,
                 wall_s=time.monotonic() - t1, timestamp=utc_now())  # fmt: skip
            for m in marks:
                emit(stage="labels", **m)
                _log(f"{m['id']}: {m['result']} (value {m['value']})")
    append({"experiment": EXPERIMENT, "row": "done", "wall_s": time.monotonic() - t0, "timestamp": utc_now()}, record)
    _log(f"wrote {record}")
    return record


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    p = build_parser()
    if prog is not None:  # cli.py: --help and argparse errors name the runner file
        p.prog = prog
    run(p.parse_args(argv))
