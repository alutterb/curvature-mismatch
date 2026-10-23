"""Test 1 (streamlined): does label curvature align with manifold bending beyond least squares?

docs/superpowers/specs/2026-10-14-test1-streamlined-design.md. One label per run: the near-OLS split y = beta.x + r,
N surrogate labels beta.x + r_syn with r_syn a matched smooth random field, local quadratic Hessians on 5 frozen
half-splits of each anchor's 2,048 neighbours, G = the cross-fitted share of traceless Hessian energy in the top-k
right singular vectors of the in-sphere II, E = G_y / median(G_band) - 1 with a 32-block paired bootstrap, the Haar
control (residual Hessian rotated, K kept) and the leak placebo. Unblinded and exploratory. No torch.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from curvyprobes.data.surrogates import knn_graph, knn_indices, near_ols, readout_link, surrogate_fields
from curvyprobes.geometry.ii_spectrum import sym_flatten
from curvyprobes.geometry.local_fit import (
    analytic_hessians,
    haar_matrices,
    haar_rotate,
    ii_frames,
    local_fit,
    traceless_projector,
)
from curvyprobes.stats import alignment_terms, block_weights, excess, overlap_blocks, overlap_matrix, ratio_of_sums


POD = "/path/to/data"
PARQUET = f"{POD}/EffDim/sweep-out/hf/physics/vit_base_test.parquet"
PARQUET_SHA = "398f2b31d4a841b08f568f132ade3ba27be9ecb364f02f5a392c3004e19929a6"
COLUMN = "vit_base_galaxies"
LABEL_TABLE = f"{POD}/effdim/labels_Smith42_galaxies_v2.0_test.parquet"
LABEL_TABLE_SHA = "60f2f82e64e4036eb4eff9a448b15365dd1e974e52779fe7c1323db0d9dabfd9"
GEOMETRY = f"{POD}/EffDim/sweep-out/geometry/vit_base/09_probe_facing_geometry_d16_seed0.npz"
GEOMETRY_SHA = "e0e8eca81a8532e05a08293fba65a75af9fde9a1f39198e11cb17c22721538bf"
X_CONTENT_SHA = "8c34e797465db3b8977b6e31039c8a5ab2c70d73190b267597182b76324c470d"  # sha256(X.tobytes()), sealed npz
SPECTRA = Path(__file__).resolve().parents[3] / "curvature-experiment/results/ii-rank/ii_rank_vit_base_d16_spectra.npz"
LABELS = ("mag_r", "photo_z")
SEED = 20261014  # offsets: 0 splits, 1 match noise, 2 band noise, 3 Haar, 4 bootstrap, 5 random leak vectors
STAT_NAMES = ("local_var", "hess_median", "hess_iqr", "grad_median", "hess_pooled")
EXPONENTS = np.array([2.0, 2.0, 2.0, 1.0, 2.0])  # how each statistic scales with the amplitude A
MATCH_RANGE = (0.625, 99.375)  # match ok: each residual statistic inside the band's central 98.75%
LEAK_MAX = 0.05
UPPER_Q = 98.75  # the one-sided Bonferroni level for two labels, used for every 'above the band' comparison


@dataclass
class Config:
    k_panel: int = 2048
    n_splits: int = 5
    ks: Tuple[int, ...] = (16, 32, 64)
    k_primary: int = 32
    n_surrogates: int = 200
    n_haar: int = 200
    n_boot: int = 2000
    n_blocks: int = 32
    graph_k: int = 10
    n_match: int = 8
    tau_grid: Tuple[float, ...] = tuple(float(t) for t in np.logspace(-1, 3, 25))
    n_leak: int = 8
    min_rows: int = 32  # prereg_stats.MIN_FINITE_NEIGHBOURS
    seed: int = SEED


@dataclass
class Inputs:
    X: np.ndarray  # (n, D) embeddings
    y: np.ndarray  # (n,) label, NaN where missing
    anchor_idx: np.ndarray  # (b,)
    J: np.ndarray  # (b, D, d) decoder geometry at the anchors
    Hess: np.ndarray  # (b, D, d, d)
    image: np.ndarray  # (b, D)
    radial: bool = True
    provenance: Dict[str, Any] = field(default_factory=dict)


def sha256_bytes(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def freeze_panel(X: np.ndarray, anchor_idx: np.ndarray, cfg: Config) -> Dict[str, np.ndarray]:
    """The neighbour panel (indices into X), its half-splits (S, b, 2, k/2), the kNN graph indices, and what they
    belong to (the anchors, X's content sha, k_panel)."""
    from curvyprobes.probes.panels import knn_panel

    panel = knn_panel(X, anchor_idx, cfg.k_panel)
    idx = panel["indices"]
    rng = np.random.default_rng(cfg.seed)
    half = idx.shape[1] // 2
    splits = np.zeros((cfg.n_splits, idx.shape[0], 2, half), dtype=np.int64)
    for s in range(cfg.n_splits):
        perm = np.array([rng.permutation(idx.shape[1]) for _ in range(idx.shape[0])])
        splits[s, :, 0] = np.take_along_axis(idx, perm[:, :half], axis=1)
        splits[s, :, 1] = np.take_along_axis(idx, perm[:, half : 2 * half], axis=1)
    return {
        "indices": idx,
        "distances": panel["distances"],
        "splits": splits,
        "knn": knn_indices(X, cfg.graph_k),
        "anchor_idx": np.asarray(anchor_idx),
        "x_sha256": np.array(sha256_bytes(X)),
        "k_panel": np.array(cfg.k_panel),
    }


def split_fits(inp: Inputs, Q: np.ndarray, splits: np.ndarray, T: np.ndarray, min_rows: int) -> Dict[str, np.ndarray]:
    """local_fit on both halves of every split: hA, hB (S, b, t, m) and gA, gB (S, b, t, d)."""
    out: Dict[str, List[np.ndarray]] = {"hA": [], "hB": [], "gA": [], "gB": []}
    for s in range(splits.shape[0]):
        for half, tag in ((0, "A"), (1, "B")):
            f = local_fit(inp.X, inp.anchor_idx, splits[s, :, half], Q, T, min_rows)
            out["h" + tag].append(f["hess"])
            out["g" + tag].append(f["grad"])
    return {k: np.stack(v) for k, v in out.items()}


def column(fits: Dict[str, np.ndarray], j: int) -> Dict[str, np.ndarray]:
    """The fits of column j alone, keeping the target axis."""
    return {k: v[:, :, j : j + 1] for k, v in fits.items()}


def summaries(fits: Dict[str, np.ndarray], T: np.ndarray, neigh: np.ndarray) -> np.ndarray:
    """(t, 5) rotation-invariant scalars per target, in STAT_NAMES order: the median local variance on the panel, the
    median and IQR over anchors of the split-averaged traceless <h_A, h_B>, the median gradient norm, the pooled sum."""
    d = fits["gA"].shape[-1]
    P0 = traceless_projector(d)
    prod = np.einsum("sbtm,mn,sbtn->bt", fits["hA"], P0, fits["hB"]) / fits["hA"].shape[0]
    grad = 0.5 * (np.linalg.norm(fits["gA"], axis=-1) + np.linalg.norm(fits["gB"], axis=-1)).mean(axis=0)
    lv = np.nanvar(T[neigh], axis=1)  # (b, t)
    q25, q50, q75 = np.nanpercentile(prod, [25, 50, 75], axis=0)
    return np.stack(
        [np.nanmedian(lv, axis=0), q50, q75 - q25, np.nanmedian(grad, axis=0), np.nansum(prod, axis=0)], axis=1
    )


def match_table(
    inp: Inputs, Q: np.ndarray, panel: Dict[str, np.ndarray], W: Any, rows: np.ndarray, cfg: Config
) -> np.ndarray:
    """(n_tau, 5): the median statistics of n_match unit-amplitude surrogates at each tau of the grid, the same seeded
    noise at every tau. It depends on X, the mask and the graph only, so both versions of a label share it."""
    table = []
    for tau in cfg.tau_grid:
        F = surrogate_fields(inp.X, W, rows, tau, cfg.n_match, cfg.seed + 1)
        table.append(np.median(summaries(split_fits(inp, Q, panel["splits"], F, cfg.min_rows), F, panel["indices"]), 0))
    return np.stack(table)


def match(table: np.ndarray, target: np.ndarray, cfg: Config) -> Dict[str, Any]:
    """(tau, A) minimising the summed squared log ratios of the surrogate statistics (A^p times the table row) to the
    residual's, A in closed form per tau. A non-positive residual statistic has no log: it is left out of the loss and
    listed in ``dropped``. Whether the match is good is decided in ``run`` against the band's spread."""
    use = target > 0
    best: Dict[str, Any] = {"loss": np.inf}
    for tau, row in zip(cfg.tau_grid, table):
        use_t = use & (row > 0)
        if not use_t.any():
            continue
        lt, ls, pt = np.log(target[use_t]), np.log(row[use_t]), EXPONENTS[use_t]
        logA = float(pt @ (lt - ls) / (pt @ pt))
        loss = float(((ls + pt * logA - lt) ** 2).sum())
        if loss < best["loss"]:
            best = {"tau": float(tau), "A": float(np.exp(logA)), "loss": loss}
    best["dropped"] = [n for n, u in zip(STAT_NAMES, use) if not u]
    return best


def leak(inp: Inputs, Q: np.ndarray, splits: np.ndarray, beta: np.ndarray, cfg: Config) -> Dict[str, Any]:
    """The leak placebo: linear labels v.x, whose Hessian on the decoder manifold is <v, II>, for three groups of v:
    the top n_leak eigenvectors of sum_a Q_a Q_a^T (the decoder's tangent directions), beta / |beta| (the label's own
    readout) and n_leak seeded random unit vectors. rho = sum <P0(h_A - h*), P0(h_B - h*)> / (S sum ||P0 h*||^2) over
    splits, anchors and the group's v (cross-fitted, so fit noise cancels). Clean: rho <= LEAK_MAX for all v pooled
    and for beta."""
    w, U = np.linalg.eigh(np.einsum("bai,bci->ac", Q, Q))
    G = np.random.default_rng(cfg.seed + 5).standard_normal((Q.shape[1], cfg.n_leak))
    groups = {
        "tangent": U[:, np.argsort(w)[::-1][: cfg.n_leak]],
        "beta": (beta / np.linalg.norm(beta))[:, None],
        "random": G / np.linalg.norm(G, axis=0),
    }
    v = np.concatenate(list(groups.values()), axis=1)
    f = split_fits(inp, Q, splits, inp.X @ v, cfg.min_rows)
    exact = np.swapaxes(analytic_hessians(inp.J, inp.Hess, v), 0, 1)[None]  # (1, b, p, m)
    P0 = traceless_projector(Q.shape[2])
    num = np.einsum("sbpm,mn,sbpn->p", f["hA"] - exact, P0, f["hB"] - exact)
    den = f["hA"].shape[0] * np.einsum("sbpm,mn,sbpn->p", exact, P0, exact)
    out: Dict[str, Any] = {}
    start = 0
    for name, g in groups.items():
        sl = slice(start, start + g.shape[1])
        out[f"rho_{name}"] = float(num[sl].sum() / den[sl].sum())
        start += g.shape[1]
    out["rho_all"] = float(num.sum() / den.sum())
    out["clean"] = out["rho_all"] <= LEAK_MAX and out["rho_beta"] <= LEAK_MAX
    return out


def version(
    shared: Dict[str, np.ndarray],
    resid: Dict[str, np.ndarray],
    band: Dict[str, np.ndarray],
    V: np.ndarray,
    Wb: np.ndarray,
    cfg: Config,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """One version of the test: y = shared + resid against the band shared + r_syn. G per k, E, its bootstrap lower
    bound, y's percentile in the band, and the Haar control (resid rotated per anchor, the same rotation for both
    halves and every split, shared kept). Returns its record part and the per-anchor terms at k_primary."""
    ks, kp = list(cfg.ks), cfg.k_primary
    ty = alignment_terms(shared["hA"] + resid["hA"], shared["hB"] + resid["hB"], V, ks)
    tb = alignment_terms(shared["hA"] + band["hA"], shared["hB"] + band["hB"], V, ks)
    rng = np.random.default_rng(cfg.seed + 3)
    hn, hd = [], []
    for _ in range(cfg.n_haar):
        R = haar_matrices(rng, V.shape[0], resid["gA"].shape[-1])
        th = alignment_terms(
            shared["hA"] + haar_rotate(resid["hA"], R), shared["hB"] + haar_rotate(resid["hB"], R), V, [kp]
        )
        hn.append(th["num"][kp][:, 0])
        hd.append(th["den"][:, 0])
    num_haar, den_haar = np.stack(hn, axis=1), np.stack(hd, axis=1)
    per_k: Dict[str, Any] = {}
    for k in ks:
        Gy = float(ratio_of_sums(ty["num"][k], ty["den"])[0])
        Gb = ratio_of_sums(tb["num"][k], tb["den"])
        E_rep = excess(ratio_of_sums(ty["num"][k], ty["den"], Wb)[:, 0], ratio_of_sums(tb["num"][k], tb["den"], Wb))
        per_k[str(k)] = {
            "G_y": Gy,
            "G_band_p2.5_p50_p97.5": [float(v) for v in np.percentile(Gb, [2.5, 50, 97.5])],
            "G_band_p98.75": float(np.percentile(Gb, UPPER_Q)),
            "E": float(excess(np.asarray(Gy), Gb)),
            "E_lower_98.75": float(np.percentile(E_rep, 100 - UPPER_Q)),
            "percentile_in_band": float(100.0 * np.mean(Gb < Gy)),
            "N0": k / (V.shape[1] - 1),
        }
    pk = per_k[str(kp)]
    Gh = ratio_of_sums(num_haar, den_haar)
    haar = {
        "G_haar_p2.5_p50_p97.5": [float(v) for v in np.percentile(Gh, [2.5, 50, 97.5])],
        "G_haar_p98.75": float(np.percentile(Gh, UPPER_Q)),
        "G_y_above_haar_p98.75": bool(pk["G_y"] > np.percentile(Gh, UPPER_Q)),
        "haar_median_inside_band": bool(np.median(Gh) <= pk["G_band_p98.75"]),
    }
    haar["erases"] = haar["G_y_above_haar_p98.75"] and haar["haar_median_inside_band"]
    part = {
        "per_k": per_k,
        "haar": haar,
        "excess": bool(pk["E_lower_98.75"] > 0 and pk["G_y"] > pk["G_band_p98.75"]),
    }
    arrays = {
        "num_y": ty["num"][kp][:, 0],
        "den_y": ty["den"][:, 0],
        "num_band": tb["num"][kp],
        "den_band": tb["den"],
        "num_haar": num_haar,
        "den_haar": den_haar,
    }
    return part, arrays


def version_reading(part: Dict[str, Any], match_ok: bool, pooled: float, leak_clean: bool) -> str:
    """The spec's readings for one version; a residual with no detectable curvature (pooled <= 0) has no excess."""
    if pooled <= 0 or not part["excess"]:
        return "no excess"
    causes = [] if part["haar"]["erases"] else ["excess survives Haar"]
    causes += [] if leak_clean else ["estimator leak"]
    causes += [] if match_ok else ["surrogate match failed"]
    return "geometric excess" if not causes else "not interpretable: " + ", ".join(causes)


def combined_reading(linear: str, link: str) -> str:
    """The headline needs the excess in both versions; an excess that only the linear version shows is the curved
    link of the readout."""
    if linear == link and linear in ("geometric excess", "no excess"):
        return linear
    if linear == "geometric excess" and link == "no excess":
        return "explained by a nonlinear link of the readout"
    return f"not interpretable (linear: {linear}; link: {link})"


def run(inp: Inputs, cfg: Config, label: str, panel: Dict[str, np.ndarray]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The whole test for one label, in its linear version (shared part beta.x, residual r) and its link version
    (shared part g(beta.x), residual r' = y - g(beta.x)). Returns the record row and the per-anchor arrays."""
    t0 = time.monotonic()
    fr = ii_frames(inp.J, inp.Hess, inp.image, radial=inp.radial, traceless=True)
    Q, V = fr["Q"], fr["V"]
    d = Q.shape[2]
    trace_leak = float(
        np.abs(np.einsum("bmk,m->bk", V[:, :, : max(cfg.ks)], sym_flatten(np.eye(d)) / np.sqrt(d))).max()
    )
    if trace_leak > 1e-10:
        raise SystemExit(f"V_k is not traceless ({trace_leak:.1e}): the traceless II has rank below {max(cfg.ks)}")
    rows = np.isfinite(inp.y)
    split = near_ols(inp.X, inp.y[:, None], rows)
    beta = split["beta"][:, 0]
    K = np.where(rows, inp.X @ beta, np.nan)
    r = split["resid"][:, 0]
    g = readout_link(K, inp.y, rows)
    r_link = inp.y - g
    base = split_fits(inp, Q, panel["splits"], np.stack([K, r, g, r_link], axis=1), cfg.min_rows)
    W = knn_graph(panel["knn"])
    table = match_table(inp, Q, panel, W, rows, cfg)
    blocks = overlap_blocks(overlap_matrix(panel["indices"]), cfg.n_blocks)
    Wb = block_weights(blocks, cfg.n_boot, cfg.seed + 4)
    lk = leak(inp, Q, panel["splits"], beta, cfg)
    unit: Dict[float, Tuple[Dict[str, np.ndarray], np.ndarray]] = {}  # tau -> unit band fits, per-member statistics
    row: Dict[str, Any] = {}
    arrays: Dict[str, Any] = {"anchor_idx": inp.anchor_idx, "blocks": blocks}
    for name, js, jr, res in (("linear", 0, 1, r), ("link", 2, 3, r_link)):
        target = summaries(column(base, jr), res[:, None], panel["indices"])[0]
        m = match(table, target, cfg)
        if m["tau"] not in unit:
            F = surrogate_fields(inp.X, W, rows, m["tau"], cfg.n_surrogates, cfg.seed + 2)
            bf = split_fits(inp, Q, panel["splits"], F, cfg.min_rows)
            unit[m["tau"]] = (bf, summaries(bf, F, panel["indices"]))
        bf, stats = unit[m["tau"]]
        A = m["A"]
        band = {"hA": A * bf["hA"], "hB": A * bf["hB"], "gA": A * bf["gA"], "gB": A * bf["gB"]}
        member = stats * A**EXPONENTS  # (N, 5): each band member's statistics at amplitude A
        ratio = np.median(member, axis=0) / target
        pct = 100.0 * np.mean(member < target, axis=0)
        ok = bool(((pct >= MATCH_RANGE[0]) & (pct <= MATCH_RANGE[1])).all())
        part, arr = version(column(base, js), column(base, jr), band, V, Wb, cfg)
        reading = version_reading(part, ok, float(target[STAT_NAMES.index("hess_pooled")]), lk["clean"])
        row[name] = {
            "match": {
                **m,
                "target": dict(zip(STAT_NAMES, target.tolist())),
                "band_median_over_target": dict(zip(STAT_NAMES, ratio.tolist())),
                "percentile_in_band": dict(zip(STAT_NAMES, pct.tolist())),
                "ok": ok,
            },
            **part,
            "reading": reading,
        }
        arrays.update({f"{name}_{k}": v for k, v in arr.items()})
    row = {
        "experiment": "curvature-capacity",
        "label": label,
        "n_rows_finite": int(rows.sum()),
        "n_anchors_finite": int(rows[inp.anchor_idx].sum()),
        "n_blocks_found": int(np.unique(blocks).size),
        "y_sha256": sha256_bytes(inp.y),
        "ridge": float(split["ridge"]),
        "beta_norm": float(np.linalg.norm(beta)),
        "var_y": float(np.nanvar(inp.y)),
        "var_r": float(np.nanvar(r)),
        "var_r_link": float(np.nanvar(r_link)),
        **row,
        "leak": lk,
        "reading": combined_reading(row["linear"]["reading"], row["link"]["reading"]),
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()},
        "provenance": inp.provenance,
        "wall_s": time.monotonic() - t0,
    }
    return row, arrays


def load_inputs(a: argparse.Namespace) -> Inputs:
    """X, the label and the seed-0 geometry, read as the R4 seed-0 sweep job read them, every sha checked."""
    import pandas as pd

    from curvyprobes.config import prereg_stats
    from curvyprobes.config.schema import data_config
    from curvyprobes.data.embeddings import physics_readers
    from curvyprobes.data.labels import load_physics
    from curvyprobes.data.sampling import anchor_indices
    from curvyprobes.storage.records import sha256_file

    for path, want in ((a.parquet_path, PARQUET_SHA), (a.label_table, LABEL_TABLE_SHA), (a.geometry, GEOMETRY_SHA)):
        got = sha256_file(path)
        if got != want:
            raise SystemExit(f"sha256 {got} != expected {want}: {path}")
    data = data_config(
        a.label, a.parquet_path, a.embedding_column, a.label_table, None, "galaxy", None, "local_install_time"
    )
    frame = pd.read_parquet(a.label_table)
    loaded = load_physics(
        a.label,
        *physics_readers(data, frame),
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
        raise SystemExit("the stored geometry's anchors differ from anchor_indices(...)")
    fr = ii_frames(z["J"], z["Hess"], z["image"], radial=True, traceless=True)
    s0 = np.load(a.spectra)["s_insphere"].astype(np.float64)
    dev = float(np.abs(fr["s"] - s0).max(axis=1).max() / s0[:, 0].min())
    if dev > 1e-6:
        raise SystemExit(f"in-sphere singular values differ from test 0 by {dev:.2e} (relative): not test 0's II")
    prov = {
        "parquet_sha256": PARQUET_SHA,
        "label_table_sha256": LABEL_TABLE_SHA,
        "geometry_sha256": GEOMETRY_SHA,
        "X_content_sha256": X_CONTENT_SHA,
        "test0_spectra_max_rel_dev": dev,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
    }
    y = np.asarray(loaded["labels"][a.label], dtype=np.float64)
    return Inputs(X, y, anchors, z["J"], z["Hess"], z["image"], True, prov)


def load_or_freeze_panel(path: Path, inp: Inputs, cfg: Config) -> Tuple[Dict[str, np.ndarray], str]:
    """The frozen panel: computed and written once (through a temporary file, so a crash leaves no partial panel),
    then only read, after checking that it belongs to these anchors, this X and this k. Its sha goes into the record."""
    from curvyprobes.storage.records import sha256_file

    if not path.exists():
        f = freeze_panel(inp.X, inp.anchor_idx, cfg)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, **f)  # type: ignore[arg-type]
        os.replace(tmp, path)
    z = np.load(path)
    panel = {k: z[k] for k in z.files}
    if not np.array_equal(panel["anchor_idx"], inp.anchor_idx):
        raise SystemExit(f"{path}: frozen for other anchors")
    if str(panel["x_sha256"]) != sha256_bytes(inp.X) or int(panel["k_panel"]) != cfg.k_panel:
        raise SystemExit(f"{path}: frozen for another X or another k_panel")
    return panel, sha256_file(str(path))


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--label", required=True, choices=LABELS)
    p.add_argument("--out", required=True, help="output directory (records, per-anchor arrays, the frozen panel)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--parquet-path", default=PARQUET)
    p.add_argument("--embedding-column", default=COLUMN)
    p.add_argument("--label-table", default=LABEL_TABLE)
    p.add_argument("--geometry", default=GEOMETRY)
    p.add_argument("--spectra", default=str(SPECTRA))
    if prog is not None:
        p.prog = prog
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    inp = load_inputs(a)
    panel, panel_sha = load_or_freeze_panel(out / "frozen_panel.npz", inp, cfg)
    inp.provenance.update({"panel_sha256": panel_sha, "threads": a.threads})
    row, arrays = run(inp, cfg, a.label, panel)
    (out / f"capacity_{a.label}.json").write_text(json.dumps(row, indent=1) + "\n")
    with open(out / "capacity.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    np.savez_compressed(out / f"capacity_{a.label}_arrays.npz", **arrays)
    for name in ("linear", "link"):
        v = row[name]
        pk = v["per_k"][str(cfg.k_primary)]
        print(
            f"{a.label} {name}: G_y {pk['G_y']:.3f} band {pk['G_band_p2.5_p50_p97.5']} E {pk['E']:+.3f} "
            f"(lower {pk['E_lower_98.75']:+.3f}) | Haar {v['haar']['G_haar_p2.5_p50_p97.5']} | match ok "
            f"{v['match']['ok']} | {v['reading']}",
            flush=True,
        )
    print(f"{a.label}: leak {row['leak']} | {row['reading']} ({row['wall_s']:.0f}s)", flush=True)
    print("CAPACITY_DONE", flush=True)
