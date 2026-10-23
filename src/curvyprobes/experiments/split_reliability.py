"""Reliability of the published per-anchor statistics across independent halves of the data.

docs/superpowers/specs/2026-10-17-published-statistic-reliability-design.md. The published computation of
`experiments/probe_facing_split.py` (d = 16, alpha = 100), composed from the same library functions it calls
(`oof_predictions_finite`, `local_r2_panel`, `global_probe`'s Ridge, `local_quadratics`, `split_columns`,
`partial_row`), run once on all galaxies and checked against the stored record's summaries (a hard stop), then once on
each half of ksplit's point partition with every label-dependent step refitted inside the half. Reported: the per-anchor
agreement of every published column between the halves, a cross-half prediction, and the published partials within
each half. Unblinded and descriptive.
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from curvyprobes.config.schema import ProbeConfig
from curvyprobes.experiments.curvature_capacity import Inputs
from curvyprobes.geometry.algebra import local_quadratics
from curvyprobes.probes.panels import local_r2_panel
from curvyprobes.probes.probe_facing import split_columns
from curvyprobes.probes.ridge import global_probe, oof_predictions_finite
from curvyprobes.stats import partial_row, spearman_finite


COLUMNS = (
    "H_tan_norm",
    "pf_full",
    "pf_tan",
    "pf_rad",
    "pf_trace_tan",
    "hess_label",
    "hess_mismatch_dec",
    "hess_mismatch_emp",
    "probe_emp",
    "align_cos_full",
    "align_cos_tan",
    "cross_full",
    "cross_tan",
    "bias_sq",
)  # probe_facing_split.COLUMNS, in its order (that module imports torch, so the tuple is restated and tested equal)
RTOL, RTOL_PARTIAL, ATOL = 1e-6, 1e-4, 1e-9  # the spec's tolerances; ATOL for values that are numerical zeros


def label_pass(
    X: np.ndarray,
    y: np.ndarray,
    anchors: np.ndarray,
    panel: Dict[str, np.ndarray],
    Z_radii: Tuple[np.ndarray, np.ndarray],
    geo: Dict[str, np.ndarray],
    d: int,
    probe: ProbeConfig,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """The published per-label computation on the rows in ``mask`` (all rows when None): the 5-fold out-of-fold ridge
    probe, local R² and its controls on the anchors' panel neighbours, the probe's Ridge(alpha) weights, the label and
    probe quadratics in the decoder's Monge coordinates and `split_columns`. Outside the mask the label (and, in a
    half, the probe target) is NaN, so every fit and every neighbourhood uses only the mask's rows. Z_radii: the
    sealed (log r) and multiscale (log r at the multiscale k) radius columns, which use X only."""
    yy = np.asarray(y, dtype=np.float64) if mask is None else np.where(mask, y, np.nan)
    y_hat = oof_predictions_finite(X, yy, probe.alpha, probe.n_folds, probe.fold_seed)
    loc = local_r2_panel(yy, y_hat, panel["indices"], probe.min_finite)
    w, b0 = global_probe(X, yy, probe.alpha)
    p = X @ w if mask is None else np.where(mask, X @ w, np.nan)
    lq = local_quadratics(X, anchors, panel["indices"], geo, {"y": yy, "p": p}, probe.min_finite)
    sc = split_columns(geo, w, b0, lq["hess"]["y"], lq["hess"]["p"], d)
    cols = dict(sc["cols"])
    cols["bias_sq"] = (yy[anchors] - y_hat[anchors]) ** 2
    lv, cnt = loc["local_label_variance"], loc["local_evaluation_count"].astype(np.float64)
    return {
        "cols": cols,
        "r2": loc["r2"],
        "lv": lv,
        "count": cnt,
        "Z_sealed": np.column_stack([Z_radii[0], lv, cnt]),
        "Z_multi": np.column_stack([Z_radii[1], lv, cnt]),
        "checks": sc["checks"],
        "global_oof_r2": 1.0 - float(np.nansum((yy - y_hat) ** 2) / np.nansum((yy - np.nanmean(yy)) ** 2)),
        "n_masked_anchors": int(loc["n_masked_anchors"]),
        "n_quad_nan": int((~np.isfinite(lq["hess"]["y"]).all(axis=(1, 2))).sum()),
        "n_rows": int(np.isfinite(yy).sum()),
        "w": w,
        "lq": lq,
    }


def summaries(
    res: Dict[str, Any], log_r: np.ndarray, n_perm: int, columns: Tuple[str, ...] = COLUMNS
) -> Dict[str, Any]:
    """The published record's summary of one label: per column the raw Spearman with local R², the sealed and
    multiscale Freedman-Lane partials, the rank correlations with H_tan_norm, log r and pf_full, the median; and the
    label-level values the record stores."""
    cols, r2 = res["cols"], res["r2"]
    rows = {
        c: {
            "raw_rho": spearman_finite(cols[c], r2),
            "sealed": partial_row(cols[c], r2, res["Z_sealed"], n_perm),
            "multiscale": partial_row(cols[c], r2, res["Z_multi"], n_perm),
            "rho_vs_H_tan_norm": spearman_finite(cols[c], cols["H_tan_norm"]),
            "rho_vs_log_r": spearman_finite(cols[c], log_r),
            "rho_vs_pf_full": spearman_finite(cols[c], cols["pf_full"]),
            "median": float(np.nanmedian(cols[c])),
        }
        for c in columns
    }
    lq = res["lq"]
    return {
        "global_oof_r2": res["global_oof_r2"],
        "n_masked_anchors": res["n_masked_anchors"],
        "local_r2_p05_p50_p95": [float(v) for v in np.nanpercentile(r2, [5, 50, 95])],
        "checks": res["checks"],
        "u_scale_p50": float(np.nanmedian(lq["u_scale"])),
        "label_quad_r2_gain_p50": float(np.nanmedian(lq["r2_quad"]["y"] - lq["r2_lin"]["y"])),
        "probe_quad_r2_p50": float(np.nanmedian(lq["r2_quad"]["p"])),
        "probe_lin_r2_p50": float(np.nanmedian(lq["r2_lin"]["p"])),
        "align_cos_full_p25_p50_p75": [float(v) for v in np.nanpercentile(cols["align_cos_full"], [25, 50, 75])],
        "align_cos_tan_p25_p50_p75": [float(v) for v in np.nanpercentile(cols["align_cos_tan"], [25, 50, 75])],
        "columns": rows,
    }


REFERENCE_KEYS = (
    "global_oof_r2",
    "n_masked_anchors",
    "local_r2_p05_p50_p95",
    "checks",
    "u_scale_p50",
    "label_quad_r2_gain_p50",
    "probe_quad_r2_p50",
    "probe_lin_r2_p50",
    "align_cos_full_p25_p50_p75",
    "align_cos_tan_p25_p50_p75",
    "columns",
)


def reference_from_record(rows: List[Dict[str, Any]], d: int) -> Dict[str, Any]:
    """{label: the stored summary} from the published record's `result` rows at dimension d."""
    return {r["label"]: {k: r[k] for k in REFERENCE_KEYS} for r in rows if r.get("row") == "result" and r.get("d") == d}


def _close(got: float, want: float, rtol: float) -> bool:
    return bool(np.isclose(got, want, rtol=rtol, atol=ATOL) or (np.isnan(got) and np.isnan(want)))


def compare_reference(got: Dict[str, Any], want: Dict[str, Any]) -> List[str]:
    """The failures of the reference check: every stored number of one label's summary against the recomputed one,
    floats at RTOL (partials at RTOL_PARTIAL), p-values, counts and flags exactly."""
    bad: List[str] = []

    def num(path: str, g: Any, w: Any, rtol: float) -> None:
        if not _close(float(g), float(w), rtol):
            bad.append(f"{path}: {g!r} != {w!r}")

    for k in ("global_oof_r2", "u_scale_p50", "label_quad_r2_gain_p50", "probe_quad_r2_p50", "probe_lin_r2_p50"):
        num(k, got[k], want[k], RTOL)
    if got["n_masked_anchors"] != want["n_masked_anchors"]:
        bad.append(f"n_masked_anchors: {got['n_masked_anchors']} != {want['n_masked_anchors']}")
    for k in ("local_r2_p05_p50_p95", "align_cos_full_p25_p50_p75", "align_cos_tan_p25_p50_p75"):
        for i, (g, w) in enumerate(zip(got[k], want[k], strict=True)):
            num(f"{k}[{i}]", g, w, RTOL)
    if set(got["checks"]) != set(want["checks"]):
        bad.append(f"checks keys: {sorted(got['checks'])} != {sorted(want['checks'])}")
    for k in set(got["checks"]) & set(want["checks"]):
        num(f"checks.{k}", got["checks"][k], want["checks"][k], RTOL)
    for c, w in want["columns"].items():
        g = got["columns"][c]
        for k in ("raw_rho", "rho_vs_H_tan_norm", "rho_vs_log_r", "rho_vs_pf_full", "median"):
            num(f"{c}.{k}", g[k], w[k], RTOL)
        for ctl in ("sealed", "multiscale"):
            gc, wc = g[ctl], w[ctl]
            if gc["n_finite"] != wc["n_finite"] or gc["undefined"] != wc["undefined"]:
                bad.append(f"{c}.{ctl}: n_finite/undefined {gc} != {wc}")
            elif not gc["undefined"]:  # an undefined partial has p = NaN on both sides
                if gc["p"] != wc["p"]:
                    bad.append(f"{c}.{ctl}.p: {gc['p']!r} != {wc['p']!r}")
                num(f"{c}.{ctl}.partial", gc["partial"], wc["partial"], RTOL_PARTIAL)
    return bad


def reference_check(got: Dict[str, Any], want: Dict[str, Any], label: str) -> Dict[str, Any]:
    """The hard stop of the spec's step 1: SystemExit unless every stored number is reproduced."""
    bad = compare_reference(got, want)
    if bad:
        raise SystemExit(
            f"reference check failed for {label} ({len(bad)} differences; first: {bad[:3]}): "
            "this run is not computing the published statistic"
        )
    return {"pass": True, "n_columns": len(want["columns"])}


AGREE_COLUMNS = (
    "hess_label",
    "pf_full",
    "pf_tan",
    "pf_rad",
    "hess_mismatch_dec",
    "hess_mismatch_emp",
    "align_cos_full",
    "probe_emp",
)
PREDICTORS = ("hess_mismatch_dec", "align_cos_full")  # the published association: mismatch and alignment
AGGREGATE_COLUMNS = ("hess_mismatch_dec", "hess_mismatch_emp", "align_cos_full", "align_cos_tan")
LOWER_Q, UPPER_Q = 1.25, 98.75  # Bonferroni over the two primary labels


def category(rho: float) -> str:
    """The spec's reporting category of a half-sample Spearman (by the point estimate)."""
    return "high" if rho >= 0.7 else "moderate" if rho >= 0.4 else "low"


def _rank_partial(x: np.ndarray, y: np.ndarray, C: Optional[np.ndarray]) -> float:
    from curvyprobes.stats import partial_spearman

    try:
        return partial_spearman(x, y, C)
    except ValueError:  # controls that explain x or y fully
        return float("nan")


def _pct(boot: np.ndarray) -> List[float]:
    return [float(v) for v in np.nanpercentile(boot, [LOWER_Q, UPPER_Q])]


def agreement(h0: Dict[str, Any], h1: Dict[str, Any], blocks: np.ndarray, Wb: np.ndarray) -> Dict[str, Any]:
    """Per column (AGREE_COLUMNS, local R² and the controls): the Spearman across anchors between the P0 and P1
    values, its Spearman-Brown full-sample estimate 2 rho / (1 + rho) (for rho > 0; NaN otherwise), the partial Spearman controlling both halves'
    local label variance and count, the category, and block-bootstrap intervals of rho and the partial."""
    series = {c: (h0["cols"][c], h1["cols"][c]) for c in AGREE_COLUMNS}
    series.update(
        {
            "local_r2": (h0["r2"], h1["r2"]),
            "local_label_variance": (h0["lv"], h1["lv"]),
            "count": (h0["count"], h1["count"]),
        }
    )
    C = np.column_stack([h0["lv"], h0["count"], h1["lv"], h1["count"]])
    out: Dict[str, Any] = {}
    for name, (x0, x1) in series.items():
        ok = np.isfinite(x0) & np.isfinite(x1) & np.isfinite(C).all(axis=1)
        ctl = None if name in ("local_label_variance", "count") else C
        idx_all = np.flatnonzero(ok)

        def stat(idx: np.ndarray) -> Tuple[float, float]:
            rho = spearman_finite(x0[idx], x1[idx])
            return rho, (_rank_partial(x0[idx], x1[idx], ctl[idx]) if ctl is not None else float("nan"))

        rho, part = stat(idx_all)
        boot = np.array([stat(np.repeat(idx_all, wb[blocks[idx_all]].astype(np.int64))) for wb in Wb])
        out[name] = {
            "rho": rho,
            "rho_interval": _pct(boot[:, 0]),
            "spearman_brown": 2 * rho / (1 + rho) if rho > 0 else float("nan"),
            "category": category(rho),
            "partial_given_lv_count": part,
            "partial_interval": _pct(boot[:, 1]) if ctl is not None else [float("nan")] * 2,
            "n_anchors": int(ok.sum()),
        }
    return out


def cross_half(halves: List[Dict[str, Any]], blocks: np.ndarray, Wb: np.ndarray, n_perm: int) -> Dict[str, Any]:
    """Each half's mismatch and alignment against the other half's local R²: the raw Spearman and the partial with the
    target half's sealed controls (log r, its local label variance and count), both directions, averaged; intervals
    from the block bootstrap of the averaged statistics; Freedman-Lane p per direction (partial_row)."""
    out: Dict[str, Any] = {}
    for c in PREDICTORS:
        dirs = []
        for src, tgt in ((0, 1), (1, 0)):
            x, r2, Z = halves[src]["cols"][c], halves[tgt]["r2"], halves[tgt]["Z_sealed"]
            ok = np.isfinite(x) & np.isfinite(r2) & np.isfinite(Z).all(axis=1)
            dirs.append((x, r2, Z, np.flatnonzero(ok), partial_row(x, r2, Z, n_perm)))

        def stat(weights: np.ndarray) -> Tuple[float, float]:
            raw, part = [], []
            for x, r2, Z, idx, _ in dirs:
                ii = np.repeat(idx, weights[idx].astype(np.int64))
                raw.append(spearman_finite(x[ii], r2[ii]))
                part.append(_rank_partial(x[ii], r2[ii], Z[ii]))
            return float(np.mean(raw)), float(np.mean(part))

        raw, part = stat(np.ones(blocks.size))
        boot = np.array([stat(wb[blocks]) for wb in Wb])
        out[c] = {
            "raw_rho": raw,
            "raw_interval": _pct(boot[:, 0]),
            "partial": part,
            "partial_interval": _pct(boot[:, 1]),
            "freedman_lane": {"P0_to_P1": dirs[0][4], "P1_to_P0": dirs[1][4]},
        }
    return out


def aggregate(full: Dict[str, Any], halves: List[Dict[str, Any]], log_r: np.ndarray, n_perm: int) -> Dict[str, Any]:
    """The published partials (sealed and multiscale, Freedman-Lane p) of the mismatch and alignment columns within each
    half, beside the full-sample summary."""
    per = [summaries(h, log_r, n_perm, AGGREGATE_COLUMNS)["columns"] for h in halves]
    return {
        c: {
            "full": {k: full["columns"][c][k] for k in ("raw_rho", "sealed", "multiscale")},
            "P0": {k: per[0][c][k] for k in ("raw_rho", "sealed", "multiscale")},
            "P1": {k: per[1][c][k] for k in ("raw_rho", "sealed", "multiscale")},
        }
        for c in AGGREGATE_COLUMNS
    }


SEED = 20261018  # the bootstrap's block draws; the permutations use the published prereg_stats.PERMUTATION_SEED


@dataclass
class Config:
    d: int = 16
    n_perm: int = 2000  # the published number of permutations
    n_boot: int = 1000
    n_blocks: int = 32
    seed: int = SEED


def run_label(
    X: np.ndarray,
    y: np.ndarray,
    anchors: np.ndarray,
    panel: Dict[str, np.ndarray],
    Z_radii: Tuple[np.ndarray, np.ndarray],
    geo: Dict[str, np.ndarray],
    part: np.ndarray,
    reference: Dict[str, Any],
    label: str,
    cfg: Config,
    probe: ProbeConfig,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The blocks (all n_blocks found, or stop), the reference pass (checked against the stored summary, a hard stop),
    the two half passes, the agreement, the cross-half prediction and the aggregate replication for one label."""
    from curvyprobes.stats import block_weights, overlap_blocks, overlap_matrix

    t0 = time.monotonic()
    log_r = Z_radii[0]
    blocks = overlap_blocks(overlap_matrix(panel["indices"]), cfg.n_blocks)
    n_found = int(np.unique(blocks).size)
    if n_found != cfg.n_blocks:
        raise SystemExit(
            f"overlap_blocks found {n_found} blocks, not {cfg.n_blocks}: the bootstrap would be degenerate"
        )

    full = label_pass(X, y, anchors, panel, Z_radii, geo, cfg.d, probe)
    s_full = summaries(full, log_r, cfg.n_perm)
    check = reference_check(s_full, reference, label)
    print(f"[reliability] {label}: reference check passed at {time.monotonic() - t0:.0f}s", flush=True)
    halves = [label_pass(X, y, anchors, panel, Z_radii, geo, cfg.d, probe, mask=part == p) for p in (0, 1)]
    Wb = block_weights(np.arange(cfg.n_blocks), cfg.n_boot, cfg.seed)
    print(f"[reliability] {label}: half passes done at {time.monotonic() - t0:.0f}s", flush=True)
    row: Dict[str, Any] = {
        "experiment": "split-reliability",
        "label": label,
        "reference": check,
        "full": s_full,
        "halves": [{k: h[k] for k in ("n_rows", "n_masked_anchors", "n_quad_nan", "global_oof_r2")} for h in halves],
        "n_blocks_found": n_found,
        "agreement": agreement(halves[0], halves[1], blocks, Wb),
        "cross_half": cross_half(halves, blocks, Wb, cfg.n_perm),
        "aggregate": aggregate(s_full, halves, log_r, cfg.n_perm),
        "config": vars(cfg),
        "wall_s": time.monotonic() - t0,
    }
    arrays: Dict[str, Any] = {"anchor_idx": anchors, "blocks": blocks}
    for tag, res in (("full", full), ("P0", halves[0]), ("P1", halves[1])):
        arrays.update({f"{tag}_{c}": v for c, v in res["cols"].items()})
        arrays.update({f"{tag}_r2": res["r2"], f"{tag}_lv": res["lv"], f"{tag}_count": res["count"]})
    return row, arrays


GEOMETRY_D16 = "/path/to/data/effdim/probe-facing-out/probe-facing/09_probe_facing_geometry_d16.npz"
GEOMETRY_D16_SHA = "477886ad7036ff6a18897409bdbb1db15262457bb618da64fadaaba138b82ff9"  # the sealed geometry (r1-main)
RECORD_SHA = "09e869ff61a1626a24773437834aa66dd3de02c4fdae80ec4498ece243e7be65"  # 09_physics_probe_facing_split.jsonl
REFERENCE = Path(__file__).resolve().parents[3] / "results/reliability/reference_09_physics_probe_facing_split_d16.json"
LABELS = ("mag_r", "photo_z", "smooth_fraction", "stellar_mass")


def load_reference(path: Path, label: str) -> Dict[str, Any]:
    """The stored d = 16 summary of one label, from the committed copy of the published record's result rows; refused
    unless it was taken from the record with the published sha."""
    ref = json.loads(Path(path).read_text())
    if ref["source_sha256"] != RECORD_SHA:
        raise SystemExit(f"{path}: taken from a record with sha {ref['source_sha256']}, not {RECORD_SHA}")
    return dict(ref["labels"][label])


def load_inputs(a: argparse.Namespace) -> Tuple[Inputs, Dict[str, np.ndarray]]:
    """X and the label as the published job read them (every sha checked: the embeddings, the label table, X's content,
    the sealed geometry), the published anchor draw (asserted against the geometry) and the geometry's algebra."""
    from curvyprobes.config import prereg_stats
    from curvyprobes.config.schema import data_config
    from curvyprobes.data.embeddings import physics_readers
    from curvyprobes.data.labels import load_physics
    from curvyprobes.data.sampling import anchor_indices
    from curvyprobes.experiments.curvature_capacity import LABEL_TABLE_SHA, PARQUET_SHA, X_CONTENT_SHA, sha256_bytes
    from curvyprobes.geometry.decoder import geometry_from_arrays
    from curvyprobes.storage.records import sha256_file

    for path, want in ((a.parquet_path, PARQUET_SHA), (a.label_table, LABEL_TABLE_SHA), (a.geometry, GEOMETRY_D16_SHA)):
        got = sha256_file(path)
        if got != want:
            raise SystemExit(f"sha256 {got} != expected {want}: {path}")
    import pandas as pd

    data = data_config(
        a.label, a.parquet_path, a.embedding_column, a.label_table, None, "galaxy", None, "local_install_time"
    )
    loaded = load_physics(
        a.label,
        *physics_readers(data, pd.read_parquet(a.label_table)),
        dict(data.labels.column_map),
        data.labels.sentinels,
        data.assumed_offset,
        prereg_stats.AE_IN_DIM,
        data.labels.revision,
    )
    X = loaded["X"]
    if sha256_bytes(X) != X_CONTENT_SHA:
        raise SystemExit(f"X content sha256 {sha256_bytes(X)} != the sealed X {X_CONTENT_SHA}")
    anchors = anchor_indices(
        X.shape[0],
        prereg_stats.SPLIT_SEED,
        prereg_stats.HOLDOUT_FRACTION,
        prereg_stats.N_ANCHORS,
        prereg_stats.ANCHOR_DRAW_SEED,
    )["anchor_idx"]
    z = np.load(a.geometry)
    if not np.array_equal(z["anchor_idx"], anchors):
        raise SystemExit("anchor draw differs from the sealed geometry")
    y = np.asarray(loaded["labels"][a.label], dtype=np.float64)
    inp = Inputs(
        X,
        y,
        anchors,
        z["J"],
        z["Hess"],
        z["image"],
        True,
        {"geometry_sha256": GEOMETRY_D16_SHA, "X_content_sha256": X_CONTENT_SHA},
    )
    return inp, geometry_from_arrays(z["J"], z["Hess"], z["image"])


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    from curvyprobes.config.schema import AnchorConfig
    from curvyprobes.experiments.curvature_capacity import COLUMN, LABEL_TABLE, PARQUET
    from curvyprobes.experiments.curvature_split import PANEL_SHA
    from curvyprobes.experiments.nonlinear_gain import KSPLIT, load_ksplit_split
    from curvyprobes.probes.panels import knn_panel

    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--label", required=True, choices=LABELS)
    p.add_argument("--out", required=True, help="output directory (records and per-anchor arrays)")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--reference", default=str(REFERENCE), help="the committed copy of the stored d = 16 summaries")
    p.add_argument("--geometry", default=GEOMETRY_D16)
    p.add_argument("--ksplit", default=KSPLIT, help="ksplit's frozen split (read only; its partition only)")
    p.add_argument("--parquet-path", default=PARQUET)
    p.add_argument("--embedding-column", default=COLUMN)
    p.add_argument("--label-table", default=LABEL_TABLE)
    if prog is not None:
        p.prog = prog
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, probe, anchors_cfg = Config(), ProbeConfig(), AnchorConfig()
    ref = load_reference(Path(a.reference), a.label)
    inp, geo = load_inputs(a)
    frozen, ks_sha = load_ksplit_split(Path(a.ksplit), inp, PANEL_SHA)
    panel = knn_panel(inp.X, inp.anchor_idx, anchors_cfg.k)
    ks = [kk for kk in anchors_cfg.multiscale_ks if kk <= anchors_cfg.k]
    Z_radii = (panel["log_knn_radius"], np.column_stack([np.log(panel["distances"][:, kk - 1]) for kk in ks]))
    row, arrays = run_label(inp.X, inp.y, inp.anchor_idx, panel, Z_radii, geo, frozen["part"], ref, a.label, cfg, probe)
    row["provenance"] = {
        **inp.provenance,
        "ksplit_split_sha256": ks_sha,
        "record_sha256": RECORD_SHA,
        "threads": a.threads,
        "numpy": np.__version__,
    }
    (out / f"reliability_{a.label}.json").write_text(json.dumps(row, indent=1) + "\n")
    with open(out / "reliability.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    np.savez_compressed(out / f"reliability_{a.label}_arrays.npz", **arrays)
    for c in ("hess_label", "hess_mismatch_dec", "align_cos_full", "local_r2"):
        g = row["agreement"][c]
        print(
            f"{a.label} {c}: rho {g['rho']:+.3f} {g['rho_interval']} {g['category']}; partial "
            f"{g['partial_given_lv_count']:+.3f}",
            flush=True,
        )
    print(f"{a.label}: done ({row['wall_s']:.0f}s)", flush=True)
    print("RELIABILITY_DONE", flush=True)
