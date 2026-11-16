"""Stage R1: how much of a real label's curvature does the paper's probe read, by band of decoder bending?

Stage K (planted_k.py) planted labels with known curvature on the real embeddings. This command reads the paper's
real labels. At each anchor the neighbours are split into two random halves; on each half we fit the chart quadratic
of a label and of the probe's out-of-fold prediction, both from data and by the same fit, and take the components of
the two Hessians on the decoder's bending patterns (real_r1_fit.py). The capture of a band of patterns is a ratio of
cross-fit sums over anchors (real_r1_summary.py). Each label is read next to its linear twin: the label's own tuned
ridge fit plus independent noise at the level that gives the twin the label's out-of-fold R^2. A twin has no
curvature of its own, so it says what the probe reads when the label's curvature is only that of a linear function
on a bent surface.

Order of work, and it is enforced here: the embeddings and the geometry at the committed anchors; the check of the
geometry's in-sphere spectra against the committed ii-rank spectra; the gate, on linear functions of the embedding
with and without noise, for which the capture must read 1; and only if the gate passes, the label table. A failed
gate writes its row and stops before any label is read.

Design, constants, predictions and falsifiers: curvature-experiment/results/real-r1/PREREGISTRATION.md.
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
from scipy.linalg import block_diag
from threadpoolctl import threadpool_info, threadpool_limits

from curvyprobes.config import prereg_stats
from curvyprobes.config.schema import AEConfig
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments.planted_k import _tracked_changes, decoder_gate, load_embeddings, parse_positions
from curvyprobes.experiments.planted_labels import BOOT_SEED, N_BLOCKS, N_BOOT, boot_weights
from curvyprobes.experiments.real_r1_fit import (
    R1Config,
    anchor_sums,
    gate_columns,
    local_r2s,
    matched_sigmas,
    noise_columns,
    oof_probe,
    paper_gaps,
    r2,
    to_views,
    twin_mix,
)
from curvyprobes.experiments.real_r1_inputs import (
    add_domain_flag,
    domain_labels,
    load_frames,
    load_labels,
    preregistration,
    read_alpha_table,
    reference_paths,
)
from curvyprobes.experiments.real_r1_summary import gate_row, label_marks, label_row, view_names
from curvyprobes.probes.panels import knn_panel
from curvyprobes.probes.ridge import global_probe
from curvyprobes.storage.paths import experiment_root
from curvyprobes.storage.records import append, git_rev_parse, sha256_file, utc_now


EXPERIMENT = "real-r1"


LABELS = ("mag_r", "photo_z", "smooth_fraction", "stellar_mass")


PROBE_GAP_MAX = 1e-6  # predictions against the paper's code path, in units of the label's standard deviation


R2_GAP_MAX = 1e-4  # the label's out-of-fold R^2 at the tuned penalty against the committed value


GATE_PENALTIES = ("fixed", "tuned", "ols")


LABEL_PENALTIES = ("fixed", "tuned")


FAMILIES = ("principal", "random")


@dataclass(frozen=True, slots=True)
class RunConfig:
    """The pre-registered sizes; the unit tests shrink them to run the command on a small synthetic sheet."""

    n_anchors: int = prereg_stats.N_ANCHORS
    k: int = prereg_stats.K_NEIGHBOURS
    n_blocks: int = N_BLOCKS
    n_boot: int = N_BOOT
    labels: Tuple[str, ...] = LABELS  # the pre-registered list; a label's position in it seeds its twins
    r1: R1Config = R1Config()
    ae: AEConfig = AEConfig()  # the decoder's architecture, read only when weights are loaded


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
    p.add_argument("--stage", choices=("gate", "all"), required=True, help="gate: label-free; all: gate, then labels")
    p.add_argument("--d", type=int, default=16)
    p.add_argument("--anchors", default=None, help="positions in the anchor draw, START:STOP or a comma list")
    p.add_argument("--out", required=True, help="directory for the record and the per-anchor sums")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--commit", default=None, help="the code's commit, for a tree deployed without its git directory")
    p.add_argument("--spectra", default=None, help="committed ii-rank spectra of the encoder")
    p.add_argument("--alpha-table", default=None, help="committed alpha-select record of the encoder")
    p.add_argument("--anchor-reference", default=None, help="npz holding the committed anchor_idx")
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
    mix: np.ndarray,
    finite: np.ndarray,
    cfg: R1Config,
    what: str,
) -> Dict[str, np.ndarray]:
    """The sums of ``anchor_sums`` at every anchor, kept per view: HH (b, t, v), N and KK (a, b, t, v); and, under
    "pattern", summed over the anchors that entered and kept per pattern."""
    views = cfg.views(frames["V"].shape[1])
    per: Dict[str, List[np.ndarray]] = {"HH": [], "N": [], "KK": []}
    pattern: Dict[str, Any] = {}
    for i in range(len(anchor_idx)):
        idx = neigh[i]
        sums = anchor_sums(
            X[idx] - X[anchor_idx[i]], frames["Q"][i], frames["V"][i], Y[idx], P[:, idx], mix, finite[idx],
            int(positions[i]), cfg,
        )  # fmt: skip
        for k, v in sums.items():
            per[k].append(to_views(v, views))
            pattern[k] = pattern.get(k, 0.0) + np.nan_to_num(v)
        if i % 64 == 0:
            _log(f"{what}: anchor {i + 1}/{len(anchor_idx)}")
    out = {"HH": np.stack(per["HH"]), "N": np.stack(per["N"], axis=1), "KK": np.stack(per["KK"], axis=1)}
    out.update({f"pattern_{k}": v for k, v in pattern.items()})
    return out


def run_gate(
    X: np.ndarray,
    anchor_idx: np.ndarray,
    neigh: np.ndarray,
    frames: Dict[str, np.ndarray],
    positions: np.ndarray,
    W: np.ndarray,
    table: Dict[str, Dict[str, Any]],
    cfg: R1Config,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, np.ndarray]]:
    """The gate: linear functions of the embedding along principal and random directions, noise-free and with noise
    at the level where their out-of-fold R^2 at the tuned penalty equals the median of the labels' committed values,
    probed at the fixed penalty, at the tuned one and near least squares. Returns the gate row, its mark and the
    per-anchor sums pooled by kind and family. The row also holds the label-free check that this code's probe is
    the paper's (``probe_gap_vs_paper_path``)."""
    Y, star, target, width = gate_columns(X, table, cfg)
    n_draws = cfg.gate_n_draws
    n_dir = Y.shape[1] // width
    penalties = [(a,) * cfg.n_folds for a in (cfg.alpha_fixed, star, cfg.alpha_ols)]
    P = oof_probe(X, Y, penalties, cfg)
    mix = block_diag(
        *(
            twin_mix(
                matched_sigmas(Y[:, j * width : (j + 1) * width], P[1][:, j * width : (j + 1) * width], target), False
            )
            for j in range(n_dir)
        )
    )
    _log(f"gate: {n_dir} directions, {n_draws} noise draws each, noise matched to R^2 {target:.4f}")
    sums = _per_anchor(X, anchor_idx, neigh, frames, positions, Y, P, mix, np.ones(X.shape[0], bool), cfg, "gate")
    family = np.repeat(np.arange(len(FAMILIES)), [len(cfg.gate_principal), cfg.gate_n_random])
    block = np.arange(n_dir) * width
    members = [
        [np.concatenate([block[family == f] + r for r in rs]) for f in range(len(FAMILIES))]
        for rs in ([0], range(1, 1 + n_draws))
    ]  # [kind][family] -> target indices: kind 0 the noise-free targets, kind 1 their noisy copies
    G = {"HH": np.stack([[sums["HH"][:, m].sum(1) for m in kind] for kind in members])}
    for key in ("N", "KK"):
        G[key] = np.stack([[sums[key][:, :, m].sum(2) for m in kind] for kind in members]).transpose(2, 0, 1, 3, 4)
    row, verdict = gate_row(G, W, GATE_PENALTIES, FAMILIES, cfg)
    # Is this code's probe the paper's on these embeddings? Asked of the first noisy target, at the fixed penalty and
    # at every tuple of tuned fold penalties the labels will use, so that a difference stops the run before a label.
    tuned = sorted({t["fold_alphas"] for t in table.values()})
    y = Y[:, :width] @ mix[1, :width]
    preds = oof_probe(X, y[:, None], [(cfg.alpha_fixed,) * cfg.n_folds, *tuned], cfg)[:, :, 0]
    row.update(
        {
            "noise_target_r2": target,
            "alpha_tuned": star,
            "n_directions": n_dir,
            "n_draws": n_draws,
            "probe_gap_vs_paper_path": paper_gaps(X, y, preds, tuned, cfg),
        }
    )
    return row, verdict, G


def label_fit(
    index: int, name: str, y: np.ndarray, entry: Dict[str, Any], X: np.ndarray, cfg: R1Config
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[float], List[float]]:
    """A label's columns on its finite rows and the paper's probes of them, with the checks that stop the run: the
    finite mask; the columns [y, s, eps_1, ..., eps_n], s the label's tuned ridge fit and eps the twins' noise, seeded by
    the label's position ``index`` in the pre-registered list; their out-of-fold predictions at the fixed penalty and at
    the label's tuned fold penalties (2, n_finite, 2 + n); the noise levels that match each twin's out-of-fold R^2 at
    the tuned penalty to the label's; the probe's gaps to the paper's code path; and the label's out-of-fold R^2 at
    the two penalties."""
    fin = np.isfinite(y)
    Xf, yf = X[fin], y[fin]
    penalties = [(cfg.alpha_fixed,) * cfg.n_folds, entry["fold_alphas"]]
    coef, intercept = global_probe(X, y, entry["alpha_star"])
    noise = noise_columns(Xf.shape[0], [(cfg.twin_seed, index, j) for j in range(cfg.n_twins)])
    cols = np.column_stack([yf, Xf @ coef + intercept, noise])  # the label, its linear part, the twins' noise
    preds = oof_probe(Xf, cols, penalties, cfg)
    p_label = preds[:, :, 0]
    gaps = paper_gaps(Xf, yf, p_label, [entry["fold_alphas"]], cfg)
    oof_r2 = [r2(yf, p_label[a]) for a in range(2)]
    if max(gaps) > PROBE_GAP_MAX:
        raise SystemExit(f"{name}: predictions differ from the paper's code path by {max(gaps):.3g} label sd")
    if abs(oof_r2[1] - entry["oof_r2"]) > R2_GAP_MAX:
        raise SystemExit(f"{name}: out-of-fold R^2 {oof_r2[1]:.6f} is not the committed {entry['oof_r2']:.6f}")
    sigmas = matched_sigmas(cols[:, 1:], preds[1][:, 1:], oof_r2[1])
    return fin, cols, preds, sigmas, gaps, oof_r2


def run_label(
    index: int,
    name: str,
    y: np.ndarray,
    entry: Dict[str, Any],
    X: np.ndarray,
    anchor_idx: np.ndarray,
    neigh: np.ndarray,
    frames: Dict[str, np.ndarray],
    positions: np.ndarray,
    W: np.ndarray,
    cfg: R1Config,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """One real label and its linear twin: the paper's probes out of fold on the label's finite rows, their check
    against the paper's code path and the committed R^2, the label's tuned ridge fit as the twin's linear part,
    ``n_twins`` noise draws at the matched level, then the per-anchor sums and local R^2 of every target, the label row
    and its marks."""
    fin, cols, preds, sigmas, gaps, oof_r2 = label_fit(index, name, y, entry, X, cfg)
    yf = y[fin]
    Y = np.full((X.shape[0], cols.shape[1]), np.nan)
    P = np.full((2, X.shape[0], cols.shape[1]), np.nan)
    Y[fin], P[:, fin] = cols, preds
    mix = twin_mix(sigmas, with_label=True)
    sums = _per_anchor(X, anchor_idx, neigh, frames, positions, Y, P, mix, fin, cfg, name)
    row, read = label_row(sums, W, LABEL_PENALTIES, cfg)
    sums.update(local_r2s(Y, P, mix, neigh))  # (penalty, target, anchor), for capture-r2; the marks do not read it
    twin_r2 = [
        r2(cols[:, 1] + s * cols[:, 2 + j], preds[1][:, 1] + s * preds[1][:, 2 + j]) for j, s in enumerate(sigmas)
    ]
    row.update(
        {
            "row": "label",
            "label": name,
            "twin_seed_index": index,
            "n_finite": int(fin.sum()),
            "alpha_star": entry["alpha_star"],
            "fold_alphas": list(entry["fold_alphas"]),
            "oof_r2_fixed": oof_r2[0],
            "oof_r2_tuned": oof_r2[1],
            "oof_r2_committed": entry["oof_r2"],
            "probe_gap_vs_paper_path": gaps,
            "linear_part_r2": r2(yf, cols[:, 1]),
            "twin_noise_sd_over_label_sd": (sigmas / yf.std()).tolist(),
            "twin_oof_r2_tuned": twin_r2,
        }
    )  # fmt: skip
    return row, label_marks(name, read, *LABEL_PENALTIES), sums


def run(
    args: argparse.Namespace, cfg: Optional[RunConfig] = None, labels: Optional[Dict[str, np.ndarray]] = None
) -> Path:
    """Run the stages under the thread cap and return the record's path. ``labels`` (the unit tests) replaces the
    read of the label table."""
    with threadpool_limits(limits=args.threads):
        return _run(args, cfg or RunConfig(labels=domain_labels(args.domain, LABELS)), labels)


def _run(args: argparse.Namespace, cfg: RunConfig, labels: Optional[Dict[str, np.ndarray]]) -> Path:
    out = Path(args.out)
    base = f"real_r1_{args.encoder}_d{args.d}" + ("_gate" if args.stage == "gate" else "")
    record, arrays_path = out / f"{base}.jsonl", out / f"{base}.npz"
    for path in (record, arrays_path):
        if path.exists():
            raise SystemExit(f"refusing to write over an existing record: {path}")
    if args.stage == "all" and labels is None and args.label_table is None:
        raise SystemExit("--stage all needs --label-table")
    if args.stage == "all" and args.anchors is not None:
        raise SystemExit("--stage all reads the labels on every anchor; use --stage gate with --anchors")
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
    t0 = time.monotonic()

    X = load_embeddings(args.embeddings, args.embedding_column)
    draw = anchor_indices(
        X.shape[0], prereg_stats.SPLIT_SEED, prereg_stats.HOLDOUT_FRACTION, cfg.n_anchors, prereg_stats.ANCHOR_DRAW_SEED
    )["anchor_idx"]
    if not np.array_equal(draw, np.load(refs["anchor_reference"])["anchor_idx"]):
        raise SystemExit(f"the anchor draw differs from the committed anchors in {refs['anchor_reference']}")
    positions = parse_positions(args.anchors, cfg.n_anchors)
    anchor_idx = draw[positions]
    frames, source = load_frames(args, X, draw, positions, cfg.ae)
    gate = decoder_gate(frames["s"], np.load(refs["spectra"])["s_insphere"][positions].astype(np.float64))
    _log(f"spectra check passed: median {gate['gate_median']:.3g}, 95th percentile {gate['gate_p95']:.3g}")
    neigh = knn_panel(X, anchor_idx, cfg.k)["indices"]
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
            **gate,
            "references": {k: {"path": str(v), "sha256": sha256_file(v)} for k, v in refs.items()},
            "n_anchors": int(len(positions)),
            "positions": args.anchors or "all",
            "k": cfg.k,
            "n_blocks": min(cfg.n_blocks, len(positions)),
            "n_boot": cfg.n_boot,
            "boot_seed": BOOT_SEED,
            "labels": list(names),
            "views": view_names(cfg.r1),
            "constants": dataclasses.asdict(cfg.r1),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "python": sys.version.split()[0],
        },
        record,
    )

    def emit(**row: Any) -> None:
        append({"experiment": EXPERIMENT, "encoder": args.encoder, **row}, record)

    arrays: Dict[str, Any] = {"positions": positions, "anchor_idx": anchor_idx, "boot_counts": W.astype(np.uint16)}
    row, verdict, G = run_gate(X, anchor_idx, neigh, frames, positions, W, table, cfg.r1)
    arrays.update({f"gate_{k}": v.astype(np.float32) for k, v in G.items()})
    emit(**row, timestamp=utc_now())
    emit(stage="gate", **verdict)
    _log(
        f"gate: {verdict['result']} ({row['checks']}); probe against the paper's path {row['probe_gap_vs_paper_path']}"
    )
    np.savez_compressed(arrays_path, **arrays)
    if verdict["result"] != "held":
        raise SystemExit("the gate failed: no real label was read")
    if max(row["probe_gap_vs_paper_path"]) > PROBE_GAP_MAX:
        raise SystemExit("the probe differs from the paper's code path on a label-free target: no real label was read")

    if args.stage == "all":
        if labels is None:
            labels = load_labels(args.label_table, names, X, args.domain)
        for name in names:
            t1 = time.monotonic()
            row, marks, sums = run_label(
                cfg.labels.index(name),
                name,
                labels[name],
                table[name],
                X,
                anchor_idx,
                neigh,
                frames,
                positions,
                W,
                cfg.r1,
            )
            arrays.update({f"{name}_{k}": v.astype(np.float32) for k, v in sums.items()})
            np.savez_compressed(arrays_path, **arrays)  # after every label: a later stop keeps the sums so far
            emit(**row, wall_s=time.monotonic() - t1, timestamp=utc_now())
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
