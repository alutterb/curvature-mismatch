"""Affine witness: does projected curvature mismatch carry label information no affine readout captures? (spec
the design notes, not published; section numbers below are theirs).

Stages, each refusing to run without its predecessor's outputs: ``prepare`` (inputs, the seeded 50/20/30 split, the
decoder refit on discovery features only, anchors, radii), ``controls`` (probes, the common operator, the frozen scores,
controls A-C and the identity checks on the data; confirmation label values are hidden), ``freeze`` (the frozen config
and its sha) and ``confirm`` (the only stage that reads confirmation labels: test A, test B, comparators, decision
rows)."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from curvyprobes.experiments.witness_inference import binomial_flag, witness_test
from curvyprobes.geometry.algebra import quad_design
from curvyprobes.geometry.witness_operator import ball_radii, knn_distances


LABELS = ("mag_r", "photo_z")
ENCODERS = {
    "vit_base": ("/path/to/data/EffDim/sweep-out/hf/physics/vit_base_test.parquet", "vit_base_galaxies"),
    "clip_base": ("/path/to/data/EffDim/sweep-out/hf/physics/clip_base_test.parquet", "clip_base_galaxies"),
}
CLIP_PARQUET_SHA = "f40423e9cc5e24e71dc08da872aa5cca0c272808fca2c51ee73f0696ca8b7dba"
TIMING_KEYS = ("wall_s", "wallclock_fit_s", "started_utc")


@dataclass(frozen=True)
class Config:
    """Every frozen choice of the plan's Global Constraints; the tests pass smaller sizes."""

    split_seed: int = 20261020
    fractions: Tuple[float, float] = (0.5, 0.2)
    dup_tol: float = 1e-6
    d: int = 16
    max_epochs: int = 600
    ae_split_seed: int = 20260813
    ae_holdout: float = 0.2
    anchor_seed: int = 20260902
    n_anchors: int = 512
    k_ball: int = 1024
    multiscale_ks: Tuple[int, ...] = (8, 32, 128, 512, 1024)
    min_rows: Optional[int] = None
    min_cal: int = 100
    min_conf: int = 100
    cond_max: float = 1e10
    tol_multipliers: Tuple[float, ...] = (0.1, 10.0, 100.0, 1e4)
    ridge_folds: int = 5
    ridge_seed: int = 20261020
    alpha_pub: float = 100.0
    w_test_seed: int = 20261023
    w0_seed: int = 20261024
    n_null_a: int = 2000
    n_null_b: int = 200
    n_pos: int = 200
    pos_levels: Tuple[float, ...] = (0.001, 0.003, 0.01, 0.03)
    power_threshold: float = 0.8
    power_level: float = 0.01
    n_boot: int = 1000
    n_boot_a_sens: int = 1000
    vif_max: float = 30.0
    seed_b: int = 20261100
    seed_c: int = 20261200
    seed_boot_b: int = 20261030
    seed_boot_a: int = 20261031
    labels: Tuple[str, ...] = LABELS
    design: Callable[[np.ndarray], np.ndarray] = field(default=quad_design, compare=False)

    def frozen_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["design"] = getattr(self.design, "__name__", repr(self.design))
        return out


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else str(v)
    return o


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(jsonable(obj), indent=1, sort_keys=True) + "\n")


def load_inputs(a: argparse.Namespace) -> Dict[str, Any]:
    """X (L2-normalised rows) and both labels as every probe in this project reads them, with the sha checks of
    split_reliability.load_inputs except the sealed geometry and published anchors (not used here). CLIP-B: the parquet
    sha is checked and X's content sha recorded (no sealed value exists)."""
    import pandas as pd

    from curvyprobes.config import prereg_stats
    from curvyprobes.config.schema import data_config
    from curvyprobes.data.embeddings import physics_readers
    from curvyprobes.data.labels import load_physics
    from curvyprobes.experiments.curvature_capacity import LABEL_TABLE_SHA, PARQUET_SHA, X_CONTENT_SHA
    from curvyprobes.storage.records import sha256_file

    want = PARQUET_SHA if a.encoder == "vit_base" else CLIP_PARQUET_SHA
    for path, sha in ((a.parquet_path, want), (a.label_table, LABEL_TABLE_SHA)):
        got = sha256_file(path)
        if got != sha:
            raise SystemExit(f"sha256 {got} != expected {sha}: {path}")
    data = data_config(
        ",".join(LABELS), a.parquet_path, a.embedding_column, a.label_table, None, "galaxy", None, "local_install_time"
    )
    loaded = load_physics(
        ",".join(LABELS),
        *physics_readers(data, pd.read_parquet(a.label_table)),
        dict(data.labels.column_map),
        data.labels.sentinels,
        data.assumed_offset,
        prereg_stats.AE_IN_DIM,
        data.labels.revision,
    )
    X = np.asarray(loaded["X"], dtype=np.float64)
    xsha = sha256_array(X)
    if a.encoder == "vit_base" and xsha != X_CONTENT_SHA:
        raise SystemExit(f"X content sha256 {xsha} != the sealed X {X_CONTENT_SHA}")
    labels = {k: np.asarray(loaded["labels"][k], dtype=np.float64) for k in LABELS}
    manifest = {
        "encoder": a.encoder,
        "parquet": a.parquet_path,
        "parquet_sha256": want,
        "label_table": a.label_table,
        "label_table_sha256": LABEL_TABLE_SHA,
        "X_content_sha256": xsha,
        "X_shape": list(X.shape),
    }
    return {"X": X, "labels": labels, "manifest": manifest}


def three_way_split(n: int, seed: int, X: np.ndarray, dup_tol: float = 1e-6) -> Dict[str, Any]:
    """default_rng(seed).permutation(n): first round(0.5 n) discovery, next round(0.2 n) calibration, the rest
    confirmation. Near-duplicate pairs (distance < dup_tol, 2-NN search) join the part of the member with the smaller
    original row index. sha = sha256 of the three sorted index arrays."""
    from sklearn.neighbors import NearestNeighbors

    perm = np.random.default_rng(seed).permutation(n)
    n_d, n_c = int(round(0.5 * n)), int(round(0.2 * n))
    part = np.empty(n, dtype=np.int64)
    part[perm[:n_d]] = 0
    part[perm[n_d : n_d + n_c]] = 1
    part[perm[n_d + n_c :]] = 2
    dist, idx = NearestNeighbors(n_neighbors=2).fit(X).kneighbors(X)
    pairs = set()
    for i in range(n):
        for dd, j in zip(dist[i], idx[i]):
            if j != i and dd < dup_tol:
                pairs.add((min(i, int(j)), max(i, int(j))))
    dup_pairs = sorted([list(p) for p in pairs])
    for i, j in dup_pairs:
        part[j] = part[i]
    out: Dict[str, Any] = {k: np.flatnonzero(part == v) for k, v in (("disc", 0), ("cal", 1), ("conf", 2))}
    h = hashlib.sha256()
    for k in ("disc", "cal", "conf"):
        h.update(np.ascontiguousarray(out[k], dtype=np.int64).tobytes())
    out["dup_pairs"] = dup_pairs
    out["sha"] = h.hexdigest()
    return out


def masked_labels(labels: Dict[str, np.ndarray], conf: np.ndarray) -> Dict[str, np.ndarray]:
    """Copies of the labels with the confirmation entries replaced by NaN (every stage before ``confirm``)."""
    out = {}
    for k, v in labels.items():
        m = np.array(v, dtype=np.float64, copy=True)
        m[conf] = np.nan
        out[k] = m
    return out


def fit_instrument(X_disc: np.ndarray, cfg: Config) -> Dict[str, Any]:
    """The decoder refit on discovery features only (sealed configuration; fit_decoder's own train/holdout split runs
    inside the discovery rows), its anchors from that holdout (anchor_indices), and the decoder geometry there."""
    import torch

    from curvyprobes.config.schema import AEConfig, SplitConfig
    from curvyprobes.data.sampling import anchor_indices, split_indices
    from curvyprobes.geometry.decoder import decoder_geometry
    from curvyprobes.models.fit import fit_decoder

    n, D = X_disc.shape
    split = SplitConfig(split_seed=cfg.ae_split_seed, holdout_fraction=cfg.ae_holdout)
    fit = fit_decoder(X_disc, cfg.d, D, cfg.max_epochs, ae=AEConfig(), split=split, projection="sphere")
    anc = anchor_indices(n, cfg.ae_split_seed, cfg.ae_holdout, cfg.n_anchors, cfg.anchor_seed)
    holdout = np.sort(split_indices(n, cfg.ae_split_seed, cfg.ae_holdout)[1])
    holdout_matches = bool(np.array_equal(np.sort(anc["holdout_idx"]), holdout))
    local = np.asarray(anc["anchor_idx"])
    with torch.no_grad():
        z = fit["model"].encode(fit["x64"][torch.as_tensor(local, dtype=torch.long)])
    geo = decoder_geometry(fit["curvature_model"], z)
    state = fit["model"].state_dict()
    h = hashlib.sha256()
    for k in state:
        h.update(state[k].detach().cpu().double().numpy().tobytes())
    return {
        "J": np.asarray(geo["J"], dtype=np.float64),
        "Hess": np.asarray(geo["Hess"], dtype=np.float64),
        "image": np.asarray(geo["image"], dtype=np.float64),
        "z_anchor": z.detach().cpu().numpy().astype(np.float64),
        "anchor_local": local,
        "state": state,
        "state_sha": h.hexdigest(),
        "var_explained": float(fit["var_explained"]),
        "wallclock_fit_s": float(fit["wallclock_fit_s"]),
        "holdout_matches_fit": holdout_matches,
    }


def prepare(
    X: np.ndarray, labels: Dict[str, np.ndarray], cfg: Config, out: Path, manifest: Dict[str, Any]
) -> Dict[str, Any]:
    """Stage ``prepare``: split.npz, instrument.npz (J float64, Hess float32 as the sealed npz, image, z_anchor,
    anchor_idx as global rows, radii, multiscale k-NN distances), decoder_state.pt, prepare.json."""
    import torch

    t0 = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    s = three_way_split(X.shape[0], cfg.split_seed, X, cfg.dup_tol)
    print(f"[witness] split disc {len(s['disc'])} cal {len(s['cal'])} conf {len(s['conf'])} "
          f"dups {len(s['dup_pairs'])} sha {s['sha'][:12]}", flush=True)  # fmt: skip
    Xd = X[s["disc"]]
    inst = fit_instrument(Xd, cfg)
    anchor_idx = s["disc"][inst["anchor_local"]]
    ax = X[anchor_idx]
    radii = ball_radii(Xd, ax, cfg.k_ball)
    ms = knn_distances(Xd, ax, cfg.multiscale_ks)
    np.savez(out / "split.npz", disc=s["disc"], cal=s["cal"], conf=s["conf"])
    np.savez(
        out / "instrument.npz",
        J=inst["J"],
        Hess=inst["Hess"].astype(np.float32),
        image=inst["image"],
        z_anchor=inst["z_anchor"],
        anchor_idx=anchor_idx,
        radii=radii,
        multiscale=ms,
    )
    torch.save(inst["state"], out / "decoder_state.pt")

    rec = {
        "manifest": manifest,
        "config": cfg.frozen_dict(),
        "split_sha256": s["sha"],
        "counts": {k: len(s[k]) for k in ("disc", "cal", "conf")},
        "finite_by_part": {
            lab: {k: int(np.isfinite(v[s[k]]).sum()) for k in ("disc", "cal")} for lab, v in labels.items()
        },
        "dup_pairs": s["dup_pairs"],
        "decoder": {"state_sha256": inst["state_sha"], "var_explained": inst["var_explained"]},
        "holdout_matches_fit": inst["holdout_matches_fit"],
        "files": {f: file_digest(out / f) for f in ("split.npz", "instrument.npz", "decoder_state.pt")},
        "timing_keys": list(TIMING_KEYS),
        "wallclock_fit_s": inst["wallclock_fit_s"],
        "started_utc": started,
        "wall_s": time.monotonic() - t0,
    }
    if not inst["holdout_matches_fit"]:
        raise SystemExit("anchor_indices' holdout differs from fit_decoder's internal split")
    write_json(out / "prepare.json", rec)
    print(f"[witness] decoder var_explained {inst['var_explained']:.5f} fit {inst['wallclock_fit_s']:.0f}s; "
          f"anchors {len(anchor_idx)}; PREPARE_DONE", flush=True)  # fmt: skip
    return rec


# ---------------------------------------------------------------- stage controls (Task 4)

EPS = float(np.finfo(float).eps)
CONDITIONS = ("homoskedastic", "pc1", "fu2")


def rng_b(cfg: Config, condition: int, test: int, realisation: int) -> np.random.Generator:
    """Control-B noise stream (condition, test A = 0 / test B = 1, realisation); disjoint from control C."""
    return np.random.default_rng(np.random.SeedSequence(cfg.seed_b, spawn_key=(condition, test, realisation)))


def rng_c(cfg: Config, level: int, realisation: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(cfg.seed_c, spawn_key=(level, realisation)))


def load_prepared(out: Path) -> Dict[str, Any]:
    """The prepare outputs, refused unless their shas match prepare.json."""
    files = _stage_files(out, ("prepare.json", "split.npz", "instrument.npz", "decoder_state.pt"))
    prep = json.loads((out / "prepare.json").read_text())
    for f, sha in prep["files"].items():
        if files[f] != sha:
            raise SystemExit(f"{out / f}: sha {files[f]} differs from prepare.json {sha}")
    files["prepare.json"] = json_digest(out / "prepare.json")  # without its timing keys
    s = np.load(out / "split.npz")
    ins = np.load(out / "instrument.npz")
    return {
        "prep": prep,
        "files": files,
        "disc": s["disc"],
        "cal": s["cal"],
        "conf": s["conf"],
        "J": np.asarray(ins["J"], dtype=np.float64),
        "Hess": np.asarray(ins["Hess"], dtype=np.float64),
        "anchor_idx": ins["anchor_idx"],
        "radii": ins["radii"],
        "multiscale": ins["multiscale"],
    }


@dataclass
class LabelOp:
    """One label's common operator: rows A = discovery with a finite label; X, y centred by their means over A."""

    name: str
    A: np.ndarray
    X_A: np.ndarray  # uncentred, for the probe fits
    y_A: np.ndarray
    X_Ac: np.ndarray
    y_Ac: np.ndarray
    mean_X: np.ndarray
    mean_y: float
    ax_c: np.ndarray
    op: Any
    B: np.ndarray
    cs: Dict[str, Any]
    Bdec: np.ndarray
    P2: np.ndarray
    h: np.ndarray
    cal: np.ndarray  # calibration rows with a finite label
    S_cal: Any
    S_conf: Any  # all confirmation rows (finiteness is a confirmation-label fact, decided in confirm)
    K_conf: Any


def frames(J: np.ndarray) -> np.ndarray:
    """Orthonormal tangent frames: np.linalg.qr(J), the same call as local_fit._ii_on, so B and decoder_basis share
    the frame and its signs (plan ruling R3)."""
    Q, _ = np.linalg.qr(J)
    return np.asarray(Q)


def label_operator(X: np.ndarray, y: np.ndarray, pr: Dict[str, Any], Q: np.ndarray, basis: np.ndarray, cfg: Config,
                   name: str) -> LabelOp:  # fmt: skip
    from curvyprobes.geometry import witness_operator as wo

    A = pr["disc"][np.isfinite(y[pr["disc"]])]
    X_A, y_A = X[A], y[A]
    mean_X, mean_y = X_A.mean(0), float(y_A.mean())
    X_Ac, y_Ac = X_A - mean_X, y_A - mean_y
    ax_c = X[pr["anchor_idx"]] - mean_X
    r = pr["radii"]
    cal = pr["cal"][np.isfinite(y[pr["cal"]])]
    S_cal = wo.membership(X[cal] - mean_X, ax_c, r)
    extra_ok = np.asarray(S_cal.sum(1)).ravel() >= cfg.min_cal
    op = wo.build_operator(X_Ac, ax_c, Q, r, extra_ok, cfg.cond_max, cfg.min_rows, cfg.design)
    B = wo.stacked(wo.apply(op, X_Ac))
    cs = wo.column_space(B)
    m = op.G2.shape[1]
    Bdec = (np.sqrt(op.pi)[:, None, None] * basis.transpose(0, 2, 1)).reshape(-1, X.shape[1])
    P2 = wo.noise_projector(op, cs["Q"])
    h = wo.stacked(wo.apply(op, y_Ac[:, None]))[:, 0]
    Xconf = X[pr["conf"]] - mean_X
    S_conf = wo.membership(Xconf, ax_c, r)
    K_conf = wo.kernel_matrix(op, Xconf, S_conf)
    assert B.shape[0] == len(op.r) * m
    return LabelOp(name, A, X_A, y_A, X_Ac, y_Ac, mean_X, mean_y, ax_c, op, B, cs, Bdec, P2, h, cal, S_cal, S_conf,
                   K_conf)  # fmt: skip


def probes(X_A: np.ndarray, y_A: np.ndarray, cfg: Config) -> Dict[str, Dict[str, Any]]:
    """The tuned ridge (inner CV on discovery), the published alpha = 100 ridge, and a seeded random test weight."""
    from sklearn.linear_model import Ridge

    from curvyprobes.experiments.linear_floor import RIDGE_GRID, ridge_cv

    t = ridge_cv(X_A, y_A, RIDGE_GRID, cfg.ridge_folds, cfg.ridge_seed)
    pub = Ridge(alpha=cfg.alpha_pub).fit(X_A, y_A)
    D = X_A.shape[1]
    w_test = np.random.default_rng(cfg.w_test_seed).normal(0.0, 1.0 / np.sqrt(D), D)
    return {
        "tuned": {"w": t["w"], "b": t["b"], "alpha": t["alpha"]},
        "pub": {"w": pub.coef_.astype(np.float64), "b": float(pub.intercept_), "alpha": cfg.alpha_pub},
        "test": {"w": w_test, "b": 0.0, "alpha": float("nan")},
    }


def fields(lo: LabelOp, w: np.ndarray, h: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    from curvyprobes.geometry import witness_operator as wo

    h = lo.h if h is None else h
    delta = h - lo.B @ w
    p = wo.project(lo.cs["Q"], h, delta)
    return {"h": h, "delta": delta, "delta_orig": h - lo.Bdec @ w, "c_op": (lo.Bdec - lo.B) @ w, **p}


def per_anchor_norm(v: np.ndarray, pi: np.ndarray, m: int) -> np.ndarray:
    """|v_a| without the sqrt(pi_a) factor, 0 for ineligible anchors."""
    n = np.linalg.norm(v.reshape(-1, m), axis=1)
    return np.where(pi > 0, n / np.sqrt(np.where(pi > 0, pi, 1.0)), 0.0)


def anchor_block(lo: LabelOp, fl: Dict[str, np.ndarray], resid_A: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-anchor quantities of one probe: A, C, J, D, |delta_a|, |delta_orig_a|, |c_op_a|, N_a, mean residual,
    |first-order residual coefficient|."""
    from curvyprobes.geometry import witness_operator as wo

    op = lo.op
    m = op.G2.shape[1]
    t = wo.anchor_terms(fl["U"], fl["V"], op.pi, m)
    ebar = np.array([resid_A[rw].mean() if op.eligible[a] else np.nan for a, rw in enumerate(op.rows)])
    g = wo.apply(op, resid_A[:, None], "grad")[:, :, 0]
    gn = np.where(op.pi > 0, np.linalg.norm(g, axis=1) / np.sqrt(np.where(op.pi > 0, op.pi, 1.0)), 0.0)
    return {
        **t,
        "delta_norm": per_anchor_norm(fl["delta"], op.pi, m),
        "delta_orig_norm": per_anchor_norm(fl["delta_orig"], op.pi, m),
        "c_op_norm": per_anchor_norm(fl["c_op"], op.pi, m),
        "N": wo.noise_energy(lo.P2, op.pi, op.n_A, resid_A),
        "ebar": ebar,
        "grad_norm": gn,
    }


def rbar_scores(lo: LabelOp, ebar: np.ndarray, S_rows: Any) -> np.ndarray:
    """The local residual baseline: sum_a omega_a(x) ebar_a / sum_a omega_a(x) over eligible balls; 0 in no ball."""
    elig = lo.op.eligible.astype(np.float64)
    e = np.where(lo.op.eligible, ebar, 0.0)
    num = S_rows.T @ e
    den = S_rows.T @ elig
    return np.asarray(np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0))


def scores(
    lo: LabelOp, U: np.ndarray, delta: np.ndarray, ebar: np.ndarray, X: np.ndarray, pr: Dict[str, Any]
) -> Dict[str, Any]:
    """f_U and f_Delta on calibration and confirmation rows, each divided by its SD over the discovery rows A (rows in
    no ball score 0); r_bar likewise (unscaled). A degenerate score (SD <= 1e-14) keeps scale 1."""
    from curvyprobes.geometry import witness_operator as wo

    op = lo.op
    b, m = op.G2.shape[0], op.G2.shape[1]
    out: Dict[str, Any] = {}
    Xcal = X[pr["cal"]] - lo.mean_X
    S_calall = wo.membership(Xcal, lo.ax_c, op.r)
    for key, C in (("fU", U), ("fD", delta)):
        on_A = wo.evaluate(op, C.reshape(b, m), lo.X_Ac, op.S_A)
        sd = float(np.std(on_A))
        scale = sd if sd > 1e-14 else 1.0
        out[f"{key}_scale"] = scale
        out[f"{key}_degenerate"] = sd <= 1e-14
        out[f"{key}_cal"] = wo.evaluate(op, C.reshape(b, m), Xcal, S_calall) / scale
        out[f"{key}_conf"] = np.asarray(lo.K_conf @ C) / scale
    out["rbar_cal"] = rbar_scores(lo, ebar, S_calall)
    out["rbar_conf"] = rbar_scores(lo, ebar, lo.S_conf)
    elig = lo.op.eligible.astype(np.float64)
    out["outside_conf"] = int(((lo.S_conf.T @ elig) == 0).sum())
    out["outside_cal"] = int(((S_calall.T @ elig) == 0).sum())
    return out


def _check(value: float, tol: float) -> Dict[str, Any]:
    return {"value": float(value), "tol": float(tol), "ok": bool(np.isfinite(value) and value <= tol)}


def identities(lo: LabelOp, pb: Dict[str, Dict[str, Any]], seed: int) -> Dict[str, Dict[str, Any]]:
    """The spec's algebraic identities on the real data (plan review I5), each against 100 eps (scale) kappa_max."""
    from curvyprobes.geometry import witness_operator as wo

    op = lo.op
    b, m = op.G2.shape[0], op.G2.shape[1]
    kap = float(op.cond[op.eligible].max())
    rng = np.random.default_rng(seed)
    out: Dict[str, Dict[str, Any]] = {}
    sgn = rng.choice([-1.0, 1.0], op.n_A)
    T1 = np.linalg.norm(wo.stacked(wo.apply(op, np.ones((op.n_A, 1)))))
    out["T_A 1 = 0"] = _check(T1, 100 * EPS * kap * np.linalg.norm(wo.stacked(wo.apply(op, sgn[:, None]))))
    rows = np.sort(rng.choice(op.n_A, min(2000, op.n_A), replace=False))
    E = np.zeros((op.n_A, rows.size))
    E[rows, np.arange(rows.size)] = 1.0
    T = wo.stacked(wo.apply(op, E))
    C = rng.standard_normal((b, m))
    f = wo.evaluate(op, C, lo.X_Ac[rows], op.S_A[:, rows])
    ref = op.n_A * T.T @ C.ravel()
    out["adjoint n_A factor"] = _check(np.abs(f - ref).max(), 1e-8 * max(np.abs(ref).max(), 1e-300))
    Q = lo.cs["Q"]
    U0 = None
    for k, p in pb.items():
        fl = fields(lo, p["w"])
        scale = np.linalg.norm(fl["h"]) + np.linalg.norm(lo.B @ p["w"])
        out[f"(4) projection {k}"] = _check(
            np.linalg.norm(fl["delta"] - Q @ (Q.T @ fl["delta"]) - fl["U"]), 1e3 * EPS * kap * scale
        )
        nd = np.linalg.norm(fl["delta"]) ** 2
        out[f"(4) energy {k}"] = _check(
            abs(nd - np.linalg.norm(fl["U"]) ** 2 - np.linalg.norm(fl["V"]) ** 2), 1e-10 * max(nd, 1e-300)
        )
        sc5 = np.linalg.norm(fl["h"]) + np.linalg.norm(lo.Bdec @ p["w"]) + np.linalg.norm(lo.B @ p["w"])
        out[f"(5) decoder correction {k}"] = _check(
            np.linalg.norm(fl["delta"] - fl["delta_orig"] - fl["c_op"]), 1e3 * EPS * sc5
        )
        t = wo.anchor_terms(fl["U"], fl["V"], op.pi, m)
        sD = float((op.pi * t["D"]).sum())
        out[f"(11) D = A + C + J {k}"] = _check(
            np.abs(t["D"] - t["A"] - t["C"] - t["J"]).max(), 1e-10 * max(t["D"].max(), 1e-300)
        )
        out[f"(11) sum pi J = 0 {k}"] = _check(abs(float((op.pi * t["J"]).sum())), 1e-8 * max(sD, 1e-300))
        U0 = fl["U"] if U0 is None else U0
        out[f"U invariance {k}"] = _check(np.linalg.norm(fl["U"] - U0), 1e3 * EPS * kap * np.linalg.norm(fl["h"]))
    out["SVD vs pivoted QR rank"] = _check(abs(lo.cs["rank"] - lo.cs["qr_rank"]), 0.0)
    gap = lo.cs["qr_subspace_gap"]
    out["SVD vs pivoted QR subspace"] = _check(gap if np.isfinite(gap) else float("inf"), 1e-6)
    return out


def control_a(lo: LabelOp, X: np.ndarray, w_tuned_mag: np.ndarray, cfg: Config) -> Dict[str, Any]:
    """Exact affine targets y0 = 0.3 + X w0 on the actual features (w0: the tuned mag_r weight, the weakest numerically
    retained direction of the discovery features, a seeded random direction): U must vanish to 100 eps kappa_max
    |T_A |y0c||, whatever probe is tested (U does not depend on it; (4) is checked with w = 0 and ridge 1e3).
    delta_orig is reported as the decoder-estimator discrepancy; |U| / |U| of a centred s1^2 target of equal norm too."""
    from sklearn.linear_model import Ridge

    from curvyprobes.geometry import witness_operator as wo

    op = lo.op
    kap = float(op.cond[op.eligible].max())
    _, sv, Vt = np.linalg.svd(lo.X_Ac, full_matrices=False)
    keep = sv > max(lo.X_Ac.shape) * EPS * sv[0]
    D = X.shape[1]
    targets = {
        "tuned_mag_r": w_tuned_mag,
        "weak_direction": Vt[int(np.flatnonzero(keep)[-1])],
        "random": np.random.default_rng(cfg.w0_seed).normal(0.0, 1.0 / np.sqrt(D), D),
    }
    s1 = lo.X_Ac @ Vt[0]
    quad = s1**2 - (s1**2).mean()
    hq = wo.stacked(wo.apply(op, quad[:, None]))[:, 0]
    Uq = np.linalg.norm(hq - lo.cs["Q"] @ (lo.cs["Q"].T @ hq))
    out: Dict[str, Any] = {"targets": {}}
    ok = True
    for k, w0 in targets.items():
        y0 = 0.3 + lo.X_A @ w0
        y0c = y0 - y0.mean()
        h0 = wo.stacked(wo.apply(op, y0c[:, None]))[:, 0]
        tol = 100 * EPS * kap * float(np.linalg.norm(wo.stacked(wo.apply(op, np.abs(y0c)[:, None]))))
        U = np.linalg.norm(h0 - lo.cs["Q"] @ (lo.cs["Q"].T @ h0))
        probes_ = {"w0": w0, "zero": np.zeros(D), "ridge1e3": Ridge(alpha=1e3).fit(lo.X_A, y0).coef_}
        proj = {
            pk: float(np.linalg.norm((h0 - lo.B @ w) - lo.cs["Q"] @ (lo.cs["Q"].T @ (h0 - lo.B @ w))))
            for pk, w in probes_.items()
        }
        rec = {
            "U": float(U),
            "tol": tol,
            "U_over_quadratic": float(U / max(Uq * np.linalg.norm(y0c) / max(np.linalg.norm(quad), 1e-300), 1e-300)),
            "projected_delta_by_probe": proj,
            "delta_orig_rel": float(np.linalg.norm(h0 - lo.Bdec @ w0) / max(np.linalg.norm(h0), 1e-300)),
        }
        rec_ok = bool(U <= tol and all(v <= tol for v in proj.values()))
        rec["ok"] = rec_ok
        ok = ok and rec_ok
        out["targets"][k] = rec
    out["ok"] = ok
    return out


@dataclass
class Context:
    """Everything the controls share: the mag_r operator, its probes, confirmation affine space, PC1 scores."""

    X: np.ndarray
    pr: Dict[str, Any]
    lo: LabelOp
    pb: Dict[str, Dict[str, Any]]
    aff_conf: Any
    aff_cal: Any
    z_pc1: np.ndarray  # standardised first discovery PC score, all rows
    s1: np.ndarray  # first discovery PC score (centred), all rows
    sigma: float
    Z_fixed: np.ndarray  # log multiscale distances
    conf_count: np.ndarray
    S_cal_all: Any  # membership of every calibration row (synthetic calibration labels are all finite)


def control_context(X: np.ndarray, labels: Dict[str, np.ndarray], cfg: Config, out: Path,
                    lo: Optional[LabelOp] = None, pb: Optional[Dict[str, Dict[str, Any]]] = None) -> Context:  # fmt: skip
    from curvyprobes.experiments.witness_inference import affine_space
    from curvyprobes.geometry.local_fit import decoder_basis

    pr = load_prepared(out)
    if lo is None:
        lo = label_operator(X, labels["mag_r"], pr, frames(pr["J"]), decoder_basis(pr["J"], pr["Hess"]), cfg, "mag_r")
    if pb is None:
        pb = probes(lo.X_A, lo.y_A, cfg)
    _, _, Vt = np.linalg.svd(lo.X_Ac, full_matrices=False)
    s1 = (X - lo.mean_X) @ Vt[0]
    z = s1 / float(np.std(s1[lo.A]))
    resid = lo.y_A - lo.X_A @ pb["tuned"]["w"] - pb["tuned"]["b"]
    from curvyprobes.geometry import witness_operator as wo

    S_cal_all = wo.membership(X[pr["cal"]] - lo.mean_X, lo.ax_c, lo.op.r)
    return Context(X, pr, lo, pb, affine_space(X[pr["conf"]]), affine_space(X[pr["cal"]]), z, s1,
                   float(np.std(resid)), np.log(pr["multiscale"]), np.asarray(lo.S_conf.sum(1)).ravel(),
                   S_cal_all)  # fmt: skip


def _noise(ctx: Context, condition: str, rng: np.random.Generator, n: int, rows: np.ndarray,
           fu: Optional[np.ndarray] = None) -> np.ndarray:  # fmt: skip
    eps = rng.standard_normal(n)
    if condition == "homoskedastic":
        return ctx.sigma * eps
    if condition == "pc1":
        w = np.exp(0.5 * ctx.z_pc1[rows])
        return np.asarray(ctx.sigma * eps * w / np.sqrt(np.mean(np.exp(ctx.z_pc1[ctx.lo.A]))))
    assert fu is not None
    v = fu**2 + 1e-3 * np.mean(fu**2) + 1e-300
    return np.asarray(ctx.sigma * eps * np.sqrt(v / np.mean(v)))


def _null_labels(ctx: Context, condition: str, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """One noisy affine null realisation y0 + eps on A, calibration and confirmation rows (fu2: f_U from the
    homoskedastic discovery draw first, then calibration/confirmation noise variance ~ f_U^2)."""
    from curvyprobes.geometry import witness_operator as wo

    lo, pr = ctx.lo, ctx.pr
    w0 = ctx.pb["tuned"]["w"]
    y0 = ctx.X @ w0
    A, cal, conf = lo.A, pr["cal"], pr["conf"]
    out = {"A": y0[A] + _noise(ctx, "homoskedastic" if condition == "fu2" else condition, rng, A.size, A)}
    fu_conf = fu_cal = None
    if condition == "fu2":
        yc = out["A"] - out["A"].mean()
        h = wo.stacked(wo.apply(lo.op, yc[:, None]))[:, 0]
        U = h - lo.cs["Q"] @ (lo.cs["Q"].T @ h)
        fu_conf = np.asarray(lo.K_conf @ U)
        b, m = lo.op.G2.shape[0], lo.op.G2.shape[1]
        Xcal = ctx.X[cal] - lo.mean_X
        fu_cal = wo.evaluate(lo.op, U.reshape(b, m), Xcal, wo.membership(Xcal, lo.ax_c, lo.op.r))
    out["cal"] = y0[cal] + _noise(ctx, condition, rng, cal.size, cal, fu_cal)
    out["conf"] = y0[conf] + _noise(ctx, condition, rng, conf.size, conf, fu_conf)
    return out


def test_a_once(
    ctx: Context, yA: np.ndarray, yconf: np.ndarray, level: Tuple[float, float] = (0.00625, 0.00625)
) -> Dict[str, Any]:
    """h, U, f_U on confirmation rows and the held-out test for one target (factorisations reused)."""
    from curvyprobes.geometry import witness_operator as wo

    lo = ctx.lo
    yc = yA - yA.mean()
    h = wo.stacked(wo.apply(lo.op, yc[:, None]))[:, 0]
    U = h - lo.cs["Q"] @ (lo.cs["Q"].T @ h)
    f = np.asarray(lo.K_conf @ U)
    t = witness_test(ctx.aff_conf, f, yconf, level[0], level[1], check_lstsq=False)
    t["U2"] = float(U @ U)
    return t


def primary_controls(ctx_Z: np.ndarray, calvar: np.ndarray, count: np.ndarray, blk: Dict[str, np.ndarray],
                     with_N: bool = True) -> np.ndarray:  # fmt: skip
    cols = [ctx_Z, calvar[:, None], count[:, None], blk["C"][:, None], blk["J"][:, None], blk["c_op_norm"][:, None]]
    if with_N:
        cols.append(blk["N"][:, None])
    return np.concatenate(cols, axis=1)


def test_b_once(ctx: Context, labs: Dict[str, np.ndarray], cfg: Config, seed: int, n_boot: int) -> Dict[str, Any]:
    """Test B on synthetic labels: refit the tuned probe on the synthetic discovery labels, per-anchor terms from it,
    calibration label variance from the synthetic calibration labels, the bootstrap decision on confirmation rows."""
    from curvyprobes.experiments.linear_floor import RIDGE_GRID, ridge_cv
    from curvyprobes.experiments.witness_inference import bootstrap_association, local_outcomes
    from curvyprobes.geometry import witness_operator as wo

    lo = ctx.lo
    t = ridge_cv(lo.X_A, labs["A"], RIDGE_GRID, cfg.ridge_folds, cfg.ridge_seed)
    yc = labs["A"] - labs["A"].mean()
    h = wo.stacked(wo.apply(lo.op, yc[:, None]))[:, 0]
    fl = fields(lo, t["w"], h)
    resid = labs["A"] - lo.X_A @ t["w"] - t["b"]
    blk = anchor_block(lo, fl, resid)
    calvar = local_outcomes(ctx.S_cal_all, np.zeros(ctx.pr["cal"].size), labs["cal"])["var"]
    e_conf = labs["conf"] - ctx.X[ctx.pr["conf"]] @ t["w"] - t["b"]
    keep = lo.op.eligible & (ctx.conf_count >= cfg.min_conf)
    Z = primary_controls(ctx.Z_fixed, calvar, ctx.conf_count, blk)
    r = bootstrap_association(lo.S_conf, e_conf, labs["conf"], blk["A"], Z, keep, n_boot, seed, 0.0125)
    return {"rho": r["rho"], "upper": r["upper"], "reject": bool(np.isfinite(r["upper"]) and r["upper"] < 0)}


def control_b(ctx: Context, cfg: Config) -> Dict[str, Any]:
    """Noisy affine null (handoff 7B) for test A (cfg.n_null_a per condition) and test B (cfg.n_null_b per condition)."""
    zc = float(norm_ppf(0.975))
    out: Dict[str, Any] = {"test_a": {}, "test_b": {}, "sigma": ctx.sigma}
    flag_a = flag_b = False
    U2_homo: List[float] = []
    for ci, cond in enumerate(CONDITIONS):
        rej05 = rejp = 0
        U2s = []
        for r in range(cfg.n_null_a):
            labs = _null_labels(ctx, cond, rng_b(cfg, ci, 0, r))
            t = test_a_once(ctx, labs["A"], labs["conf"])
            rej05 += int(abs(t["alpha"]) > zc * t["se_hc3"])
            rejp += int(t["L_lo"] > 0)
            U2s.append(t["U2"])
        f05 = binomial_flag(rej05, cfg.n_null_a, 0.05)
        fp = binomial_flag(rejp, cfg.n_null_a, 0.00625)
        out["test_a"][cond] = {"rate05": f05, "rate_primary": fp, "mean_U2": float(np.mean(U2s)),
                               "U2_p95": float(np.quantile(U2s, 0.95))}  # fmt: skip
        if cond == "homoskedastic":
            U2_homo = U2s
        flag_a = flag_a or f05["flag"] or fp["flag"]
        print(f"[witness] control B test A {cond}: rate05 {f05['rate']:.3f} primary {fp['rate']:.4f}", flush=True)
        rejb = 0
        for r in range(cfg.n_null_b):
            labs = _null_labels(ctx, cond, rng_b(cfg, ci, 1, r))
            rejb += int(test_b_once(ctx, labs, cfg, cfg.seed_boot_b + 1000 * ci + r, cfg.n_boot)["reject"])
        fb = binomial_flag(rejb, cfg.n_null_b, 0.0125)
        out["test_b"][cond] = fb
        flag_b = flag_b or fb["flag"]
        print(f"[witness] control B test B {cond}: rate {fb['rate']:.3f}", flush=True)
    out["flag_a"], out["flag_b"] = bool(flag_a), bool(flag_b)
    out["U2_homoskedastic_p95"] = float(np.quantile(U2_homo, 0.95)) if U2_homo else float("nan")
    return out


def norm_ppf(p: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(p))


def control_c(ctx: Context, cfg: Config, levels: Optional[Tuple[float, ...]] = None) -> Dict[str, Any]:
    """Positive control (handoff 7C): m = c (s1^2 - mean), c set on discovery so the oracle affine floor is level x the
    control-B noise variance; (12) and the noiseless efficiency L_hat / G on confirmation; detection rate of L_lo > 0
    over cfg.n_pos noisy realisations. Pass: (12) holds and efficiency > 0 at every level."""
    lo, pr = ctx.lo, ctx.pr
    levels = cfg.pos_levels if levels is None else levels
    q0 = ctx.s1**2

    def oracle(rows: np.ndarray, m: np.ndarray) -> float:
        Phi = np.column_stack([np.ones(rows.size), ctx.X[rows]])
        return float(np.mean((m - Phi @ np.linalg.lstsq(Phi, m, rcond=None)[0]) ** 2))

    G1 = oracle(lo.A, q0[lo.A] - q0[lo.A].mean())
    out: Dict[str, Any] = {"levels": []}
    ok = True
    for li, lv in enumerate(levels):
        c = float(np.sqrt(lv * ctx.sigma**2 / G1))
        m = c * (q0 - q0[lo.A].mean())
        orc = {k: oracle(rows, m[rows]) for k, rows in (("disc", lo.A), ("cal", pr["cal"]), ("conf", pr["conf"]))}
        t = test_a_once(ctx, m[lo.A], m[pr["conf"]])
        eq12 = bool(t["L_hat"] <= orc["conf"] * (1 + 1e-10) + 1e-300)
        eff = t["L_hat"] / orc["conf"] if orc["conf"] > 0 else 0.0
        det = 0
        for r in range(cfg.n_pos):
            rg = rng_c(cfg, li, r)
            yA = m[lo.A] + ctx.sigma * rg.standard_normal(lo.A.size)
            yconf = m[pr["conf"]] + ctx.sigma * rg.standard_normal(pr["conf"].size)
            det += int(test_a_once(ctx, yA, yconf)["L_lo"] > 0)
        fl = binomial_flag(det, cfg.n_pos, 0.5)
        lvl = {"floor_target": lv, "c": c, "oracle_by_split": orc, "eq12_ok": eq12, "efficiency": eff,
               "detect_rate": det / cfg.n_pos, "cp": (fl["cp_lo"], fl["cp_hi"])}  # fmt: skip
        ok = ok and eq12 and eff > 0
        out["levels"].append(lvl)
        print(f"[witness] control C level {lv}: efficiency {eff:.3f} detect {det}/{cfg.n_pos}", flush=True)
    out["pass"] = bool(ok)
    out["power_poor_at"] = [lv["floor_target"] for lv in out["levels"] if lv["detect_rate"] < cfg.power_threshold]
    return out


def rank_sensitivity(lo: LabelOp, X: np.ndarray, pr: Dict[str, Any], cfg: Config, fU_cal: np.ndarray) -> Dict[str, Any]:
    """Per rank-tolerance multiplier: rank, |U|, f_U on calibration and confirmation rows, and the correlation of the
    calibration f_U with the primary one (handoff section 3: report whether rank ambiguity matters)."""
    from curvyprobes.geometry import witness_operator as wo

    op = lo.op
    b, m = op.G2.shape[0], op.G2.shape[1]
    Xcal = X[pr["cal"]] - lo.mean_X
    S = wo.membership(Xcal, lo.ax_c, op.r)
    out: Dict[str, Any] = {}
    for mult in cfg.tol_multipliers:
        cs = wo.column_space(lo.B, mult)
        U = lo.h - cs["Q"] @ (cs["Q"].T @ lo.h)
        fc = wo.evaluate(op, U.reshape(b, m), Xcal, S)
        corr = float(np.corrcoef(fc, fU_cal)[0, 1]) if np.std(fc) > 0 and np.std(fU_cal) > 0 else float("nan")
        out[str(mult)] = {"rank": cs["rank"], "U_norm": float(np.linalg.norm(U)), "corr_fU_cal": corr,
                          "fU_cal": fc, "fU_conf": np.asarray(lo.K_conf @ U)}  # fmt: skip
    return out


def controls_stage(X: np.ndarray, labels: Dict[str, np.ndarray], cfg: Config, out: Path) -> Dict[str, Any]:
    """Stage ``controls``: per label the operator, probes, fields, scores and identities; control A on both labels;
    controls B and C on mag_r; the calibration rehearsal; controls.json and scores_pre.npz. A failed identity, control
    A, a control-B test-A flag or a control-C failure writes controls_ok = false and raises SystemExit."""
    from curvyprobes.experiments.witness_inference import affine_space, witness_tests
    from curvyprobes.geometry.local_fit import decoder_basis

    t0 = time.monotonic()
    pr = load_prepared(out)
    conf = pr["conf"]
    for k, v in labels.items():
        if np.isfinite(v[conf]).any():
            raise SystemExit(f"label {k}: confirmation values are visible to the controls stage")
    Q = frames(pr["J"])
    basis = decoder_basis(pr["J"], pr["Hess"])
    rec: Dict[str, Any] = {"prepare_files": pr["files"], "labels": {}, "identities": {}, "control_a": {},
                           "rehearsal": {}, "rank_sensitivity": {}, "controls_ok": False, "timing_keys": list(TIMING_KEYS)}  # fmt: skip
    arrays: Dict[str, np.ndarray] = {}
    los: Dict[str, LabelOp] = {}
    pbs: Dict[str, Dict[str, Dict[str, Any]]] = {}

    def stop(msg: str) -> None:
        rec["stop"] = msg
        rec["wall_s"] = time.monotonic() - t0
        write_json(out / "controls.json", rec)
        raise SystemExit(msg)

    for lab in cfg.labels:
        lo = label_operator(X, labels[lab], pr, Q, basis, cfg, lab)
        pb = probes(lo.X_A, lo.y_A, cfg)
        los[lab], pbs[lab] = lo, pb
        op = lo.op
        rec["labels"][lab] = {
            "n_A": op.n_A,
            "eligible": int(op.eligible.sum()),
            "excluded": np.flatnonzero(~op.eligible).tolist(),
            "count_disc": op.count,
            "count_cal": np.asarray(lo.S_cal.sum(1)).ravel(),
            "cond": op.cond,
            "rank": lo.cs["rank"],
            "tol": lo.cs["tol"],
            "spectrum_head_tail": (lo.cs["s"][:3], lo.cs["s"][-3:]),
            "probe_alpha": {k: p["alpha"] for k, p in pb.items()},
            "resid_var_tuned": float(np.var(lo.y_A - lo.X_A @ pb["tuned"]["w"] - pb["tuned"]["b"])),
        }
        rec["identities"][lab] = identities(lo, pb, cfg.w0_seed + 1)
        bad = [k for k, v in rec["identities"][lab].items() if not v["ok"]]
        print(f"[witness] {lab}: n_A {op.n_A} eligible {int(op.eligible.sum())} rank {lo.cs['rank']} identities "
              f"{'ok' if not bad else bad}", flush=True)  # fmt: skip
        if bad:
            stop(f"identity check failed for {lab}: {bad}")
        for pk in ("tuned", "pub"):
            p = pb[pk]
            fl = fields(lo, p["w"])
            resid = lo.y_A - lo.X_A @ p["w"] - p["b"]
            blk = anchor_block(lo, fl, resid)
            for k, v in blk.items():
                arrays[f"{lab}.{pk}.{k}"] = v
            if pk == "tuned":
                sc = scores(lo, fl["U"], fl["delta"], blk["ebar"], X, pr)
                for k in ("fU_cal", "fU_conf", "fD_cal", "fD_conf", "rbar_cal", "rbar_conf"):
                    arrays[f"{lab}.{k}"] = sc[k]
                rec["labels"][lab].update({k: sc[k] for k in ("fU_scale", "fD_scale", "fU_degenerate",
                                                               "fD_degenerate", "outside_conf", "outside_cal")})  # fmt: skip
                arrays[f"{lab}.U"], arrays[f"{lab}.V"], arrays[f"{lab}.h"] = fl["U"], fl["V"], fl["h"]
            arrays[f"{lab}.{pk}.w"], arrays[f"{lab}.{pk}.b"] = p["w"], np.array([p["b"]])
        arrays[f"{lab}.spectrum"] = lo.cs["s"]
        arrays[f"{lab}.pi"], arrays[f"{lab}.eligible"] = op.pi, op.eligible
        arrays[f"{lab}.cal_var"] = _calvar(lo, labels[lab], pr)
        arrays[f"{lab}.mean_X"], arrays[f"{lab}.mean_y"] = lo.mean_X, np.array([lo.mean_y])
        rs = rank_sensitivity(lo, X, pr, cfg, arrays[f"{lab}.fU_cal"] * rec["labels"][lab]["fU_scale"])
        for mult, v in rs.items():
            arrays[f"{lab}.fU_conf_mult{mult}"] = v.pop("fU_conf")
            v.pop("fU_cal")
        rec["rank_sensitivity"][lab] = rs
        cal = lo.cal
        y_cal = labels[lab][pr["cal"]]
        fin = np.isfinite(y_cal)
        rec["rehearsal"][lab] = witness_tests(affine_space(X[pr["cal"]][fin]), arrays[f"{lab}.fU_cal"][fin], y_cal[fin])
        assert cal.size == int(fin.sum())
    for lab in cfg.labels:
        rec["control_a"][lab] = control_a(los[lab], X, pbs["mag_r"]["tuned"]["w"], cfg)
        print(f"[witness] control A {lab}: {'ok' if rec['control_a'][lab]['ok'] else 'FAILED'}", flush=True)
        if not rec["control_a"][lab]["ok"]:
            stop(f"control A failed for {lab}")
    ctx = control_context(X, labels, cfg, out, los["mag_r"], pbs["mag_r"])
    rec["control_b"] = control_b(ctx, cfg)
    if rec["control_b"]["flag_a"]:
        stop("control B test A inflation: the noisy affine null rejects too often")
    rec["control_c"] = control_c(ctx, cfg)
    if not rec["control_c"]["pass"]:
        stop("control C failed its pass rule")
    rec["test_b"] = "removed" if rec["control_b"]["flag_b"] else "primary"
    np.savez(str(out / "scores_pre.npz"), allow_pickle=False, **arrays)

    rec["scores_pre_sha256"] = file_digest(out / "scores_pre.npz")
    rec["controls_ok"] = True
    rec["wall_s"] = time.monotonic() - t0
    write_json(out / "controls.json", rec)
    print(f"[witness] controls ok, test B {rec['test_b']} ({rec['wall_s']:.0f}s); CONTROLS_DONE", flush=True)
    return rec


def _calvar(lo: LabelOp, y: np.ndarray, pr: Dict[str, Any]) -> np.ndarray:
    """Local label variance from the calibration rows with a finite label, per ball."""
    from curvyprobes.experiments.witness_inference import local_outcomes

    yc = y[lo.cal]
    return np.asarray(local_outcomes(lo.S_cal, np.zeros(yc.size), yc)["var"])


# ---------------------------------------------------------------- stages freeze and confirm (Task 5)

NPZ_FILES = ("split.npz", "instrument.npz", "decoder_state.pt", "scores_pre.npz")
JSON_FILES = ("prepare.json", "controls.json")


def json_digest(path: Path) -> str:
    """sha256 of a stage JSON without its timing keys (wall times differ between identical runs)."""
    rec = json.loads(path.read_text())
    keep = {k: v for k, v in rec.items() if k not in set(rec.get("timing_keys", []))}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()


def _digests(out: Path) -> Dict[str, str]:
    files = _stage_files(out, NPZ_FILES + JSON_FILES)
    return {**{f: files[f] for f in NPZ_FILES}, **{f: json_digest(out / f) for f in JSON_FILES}}


def freeze_stage(out: Path, cfg: Config) -> Dict[str, Any]:
    """Stage ``freeze``: refuses unless controls.json says controls_ok and every predecessor file still matches;
    writes frozen_config.json (no timing keys) and its sha to frozen_config.sha256."""
    from curvyprobes.storage.records import sha256_file

    if (out / "controls.json").exists() and json.loads((out / "controls.json").read_text()).get("protocol"):
        raise SystemExit("controls.json follows amendment1: its freeze and confirm (spec A4) are not implemented yet")
    dig = _digests(out)
    ctl = json.loads((out / "controls.json").read_text())
    if ctl.get("controls_ok") is not True:
        raise SystemExit(f"controls.json in {out} does not say controls_ok: refusing to freeze")
    pr = load_prepared(out)
    if ctl["prepare_files"] != pr["files"] or ctl["scores_pre_sha256"] != dig["scores_pre.npz"]:
        raise SystemExit("controls.json was written for other prepare or score files")
    cb, cc = ctl["control_b"], ctl["control_c"]
    frozen = {
        "config": cfg.frozen_dict(),
        "files": dig,
        "test_b": ctl["test_b"],
        "score_scales": {lab: {k: ctl["labels"][lab][k] for k in ("fU_scale", "fD_scale")} for lab in cfg.labels},
        "allocation": {
            "per_question": 0.0125,
            "test_a": {"coef_two_sided": 0.00625, "var_one_sided": 0.00625},
            "fraction": {"coef": 0.00625, "var": 0.003125, "varY": 0.003125},
            "test_b_upper_quantile": 1 - 0.0125,
        },  # fmt: skip
        "decision_booleans": {
            "train_norm_large_ref_U2_p95": cb["U2_homoskedastic_p95"],
            "train_norm_large_ref_sigma": cb["sigma"],
            "null_inflated": bool(cb["flag_a"] or cb["flag_b"]),
            "power_poor": cfg.power_level in cc["power_poor_at"],
        },
        "confirm_identity_tol": {"alpha_lstsq_diff": 1e-8, "orth_max": 1e-8},
    }
    write_json(out / "frozen_config.json", frozen)
    sha = sha256_file(out / "frozen_config.json")
    (out / "frozen_config.sha256").write_text(sha + "\n")
    print(f"[witness] FROZEN {sha}", flush=True)
    return frozen


def _csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    import csv

    cols: List[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: jsonable(v) for k, v in r.items()})


def _test_row(label: str, score: str, t: Dict[str, Any]) -> Dict[str, Any]:
    p, fr = t["primary"], t.get("fraction", {})
    return {
        "label": label, "score": score, "n": p["n"], "alpha": p["alpha"], "se_hc3": p["se_hc3"], "ci_lo": p["ci"][0],
        "ci_hi": p["ci"][1], "sign": p["sign"], "v_hat": p["v_hat"], "v_lo": p["v_lo"], "L_hat": p["L_hat"],
        "L_lo": p["L_lo"], "frac_hat": fr.get("frac_hat"), "frac_lo": fr.get("frac_lo"), "var_y": p["var_y"],
        "ci95_lo": t["descriptive95"]["ci"][0] if "descriptive95" in t else None,
        "ci95_hi": t["descriptive95"]["ci"][1] if "descriptive95" in t else None,
        "rank_over_n": p["rank_over_n"], "lev_p99": p["lev_q"][1], "lev_max": p["lev_q"][2], "orth_max": p["orth_max"],
        "share_left": p["share_left"], "degenerate": p["degenerate"],
    }  # fmt: skip


def _assoc(r: Dict[str, Any]) -> Dict[str, Any]:
    return {k: r[k] for k in ("rho", "upper", "lower", "ci95", "n_nan")}


def sensitivity_bootstrap(X_E: np.ndarray, f: np.ndarray, y: np.ndarray, n_boot: int, seed: int) -> Dict[str, Any]:
    """Row bootstrap of L_hat and L_hat / Var(Y) that refits the affine projection each replicate (sensitivity)."""
    from curvyprobes.experiments.witness_inference import affine_space

    rng = np.random.default_rng(seed)
    n = len(y)
    L, Fr = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        t = witness_test(affine_space(X_E[i]), f[i], y[i], 0.05, 0.05, check_lstsq=False)
        L[b], Fr[b] = t["L_hat"], t["L_hat"] / t["var_y"] if t["var_y"] > 0 else 0.0
    q = [0.003125, 0.025, 0.5, 0.975]
    return {"quantiles": q, "L_hat": np.quantile(L, q), "frac": np.quantile(Fr, q)}


def confirm_stage(X: np.ndarray, labels: Dict[str, np.ndarray], cfg: Config, out: Path) -> Dict[str, Any]:
    """Stage ``confirm``: the only code that reads confirmation label values. Test A per label on f_U (primary), f_D
    and r_bar (comparators), f_U after r_bar (specificity), f_U at each rank-tolerance multiplier, and the refitting
    bootstrap (sensitivity); test B per label (reproduction, primary with and without N_a, MSE, published-probe
    outcomes, secondary); decision rows (plan ruling R9)."""
    from curvyprobes.experiments.witness_inference import (
        affine_space,
        bootstrap_association,
        decision_rows,
        local_outcomes,
        vif,
        witness_tests,
    )
    from curvyprobes.geometry import witness_operator as wo
    from curvyprobes.storage.records import sha256_file

    t0 = time.monotonic()
    fz_path, sha_path = out / "frozen_config.json", out / "frozen_config.sha256"
    if not fz_path.exists() or not sha_path.exists():
        raise SystemExit(f"no frozen_config in {out}: run the freeze stage first")
    if sha256_file(fz_path) != sha_path.read_text().strip():
        raise SystemExit("frozen_config.json does not match frozen_config.sha256")
    fz = json.loads(fz_path.read_text())
    if fz["files"] != _digests(out):
        raise SystemExit("stage files changed since the frozen_config was written")
    pr = load_prepared(out)
    ctl = json.loads((out / "controls.json").read_text())
    z = np.load(out / "scores_pre.npz")
    conf = pr["conf"]
    test_b_on = fz["test_b"] == "primary"
    res: Dict[str, Any] = {"frozen_sha256": sha_path.read_text().strip(), "labels": {}, "test_b_status": fz["test_b"]}
    grows: List[Dict[str, Any]] = []
    arows: List[Dict[str, Any]] = []
    Zms = np.log(pr["multiscale"])
    for lab in cfg.labels:
        y_all = labels[lab][conf]
        fin = np.isfinite(y_all)
        y, XE = y_all[fin], X[conf][fin]
        aff = affine_space(XE)

        def g(k: str, lab: str = lab) -> np.ndarray:
            return np.asarray(z[f"{lab}.{k}"])

        L: Dict[str, Any] = {"n_conf": int(fin.sum())}
        ta = witness_tests(aff, g("fU_conf")[fin], y)
        L["test_a"] = ta
        grows.append(_test_row(lab, "f_U", ta))
        for sc, key in (("f_D", "fD_conf"), ("rbar", "rbar_conf")):
            t = witness_tests(aff, g(key)[fin], y)
            L[f"test_a_{sc}"] = t
            grows.append(_test_row(lab, sc, t))
        spec = witness_tests(affine_space(np.column_stack([XE, g("rbar_conf")[fin]])), g("fU_conf")[fin], y)
        L["test_a_fU_after_rbar"] = spec
        grows.append(_test_row(lab, "f_U | rbar", spec))
        L["test_a_rank_tolerance"] = {}
        for mult in cfg.tol_multipliers:
            t = witness_tests(aff, g(f"fU_conf_mult{mult}")[fin], y, check_lstsq=False)
            L["test_a_rank_tolerance"][str(mult)] = t["primary"]
            grows.append(_test_row(lab, f"f_U tol x{mult}", t))
        L["test_a_bootstrap"] = sensitivity_bootstrap(XE, g("fU_conf")[fin], y, cfg.n_boot_a_sens, cfg.seed_boot_a)
        p = ta["primary"]
        L["identities"] = {
            "alpha_lstsq_diff": _check(p["alpha_lstsq_diff"], fz["confirm_identity_tol"]["alpha_lstsq_diff"]),
            "orth_max": _check(p["orth_max"], fz["confirm_identity_tol"]["orth_max"]),
        }
        print(f"[witness] {lab} test A: alpha {p['alpha']:+.4g} (sign {p['sign']}) L_hat {p['L_hat']:.4g} "
              f"L_lo {p['L_lo']:.4g} frac {ta['fraction']['frac_hat']:.4g} [{ta['fraction']['frac_lo']:.4g}]",
              flush=True)  # fmt: skip
        # test B
        mean_X = g("mean_X")
        ax_c = X[pr["anchor_idx"]] - mean_X
        S = wo.membership(XE - mean_X, ax_c, pr["radii"])
        count = np.asarray(S.sum(1)).ravel()
        elig = g("eligible").astype(bool)
        keep = elig & (count >= cfg.min_conf)
        calvar = g("cal_var")
        e = {pk: y - XE @ g(f"{pk}.w") - g(f"{pk}.b")[0] for pk in ("tuned", "pub")}
        blk = {pk: {k: g(f"{pk}.{k}") for k in ("A", "C", "J", "D", "delta_norm", "delta_orig_norm", "c_op_norm", "N",
                                                  "ebar", "grad_norm")} for pk in ("tuned", "pub")}  # fmt: skip
        Zrep = np.column_stack([Zms, calvar, count])
        sb = cfg.seed_boot_b + 100 * cfg.labels.index(lab)
        tb: Dict[str, Any] = {"kept": int(keep.sum()), "reproduction": {}}
        for pk in ("pub", "tuned"):
            for stat in ("delta_norm", "delta_orig_norm"):
                r = bootstrap_association(S, e[pk], y, blk[pk][stat], Zrep, keep, cfg.n_boot, sb, 0.0125)
                tb["reproduction"][f"{pk}.{stat}"] = _assoc(r)
        Zp = primary_controls(Zms, calvar, count, blk["tuned"])
        tb["primary"] = _assoc(
            bootstrap_association(S, e["tuned"], y, blk["tuned"]["A"], Zp, keep, cfg.n_boot, sb + 1, 0.0125)
        )
        Zn = primary_controls(Zms, calvar, count, blk["tuned"], with_N=False)
        tb["without_N"] = _assoc(
            bootstrap_association(S, e["tuned"], y, blk["tuned"]["A"], Zn, keep, cfg.n_boot, sb + 2, 0.0125)
        )
        tb["mse"] = _assoc(
            bootstrap_association(S, e["tuned"], y, blk["tuned"]["A"], Zp, keep, cfg.n_boot, sb + 3, 0.0125, "mse")
        )
        Zpub = primary_controls(Zms, calvar, count, blk["pub"])
        tb["published_probe"] = _assoc(
            bootstrap_association(S, e["pub"], y, blk["pub"]["A"], Zpub, keep, cfg.n_boot, sb + 4, 0.0125)
        )
        Zs = np.column_stack([Zp, blk["tuned"]["ebar"], blk["tuned"]["grad_norm"]])
        tb["secondary"] = _assoc(
            bootstrap_association(S, e["tuned"], y, blk["tuned"]["A"], Zs, keep, cfg.n_boot, sb + 5, 0.0125)
        )
        Zk = np.column_stack([blk["tuned"]["A"], Zp])[keep]
        v = vif(Zk) if keep.sum() > Zk.shape[1] + 1 else np.full(Zk.shape[1], np.inf)
        R = np.column_stack(
            [np.ones(int(keep.sum()))] + [np.argsort(np.argsort(Zp[keep][:, j])) for j in range(Zp.shape[1])]
        )
        tb["vif_A"], tb["vif_all"], tb["control_cond"] = float(v[0]), v, float(np.linalg.cond(R))
        tb["inconclusive_collinear"] = bool(v[0] > cfg.vif_max)
        tb["reliable_negative"] = bool(test_b_on and not tb["inconclusive_collinear"] and tb["primary"]["upper"] < 0)
        L["test_b"] = tb
        print(f"[witness] {lab} test B: rho {tb['primary']['rho']:+.3f} upper {tb['primary']['upper']:+.3f} "
              f"vif_A {tb['vif_A']:.1f} kept {tb['kept']} status {fz['test_b']}", flush=True)  # fmt: skip
        out_t = local_outcomes(S, e["tuned"], y)
        out_p = local_outcomes(S, e["pub"], y)
        for a in range(len(elig)):
            arows.append({"label": lab, "anchor": a, "anchor_row": int(pr["anchor_idx"][a]), "eligible": bool(elig[a]),
                          "kept": bool(keep[a]), "radius": float(pr["radii"][a]), "count_conf": int(count[a]),
                          **{f"{k}": float(blk["tuned"][k][a]) for k in blk["tuned"]}, "cal_var": float(calvar[a]),
                          "mse_tuned": float(out_t["mse"][a]), "r2_tuned": float(out_t["r2"][a]),
                          "mse_pub": float(out_p["mse"][a]), "r2_pub": float(out_p["r2"][a])})  # fmt: skip
        U2 = float((g("U") ** 2).sum())
        dbo = fz["decision_booleans"]
        ref_U2 = dbo["train_norm_large_ref_U2_p95"] / dbo["train_norm_large_ref_sigma"] ** 2
        rep_pub_d = tb["reproduction"]["pub.delta_norm"]["upper"] < 0
        rep_pub_o = tb["reproduction"]["pub.delta_orig_norm"]["upper"] < 0
        d95 = ta["descriptive95"]["ci"]
        L["booleans"] = {
            "floor_pos": bool(p["L_lo"] > 0),
            "assoc_neg": tb["reliable_negative"],
            "controls_ok": bool(ctl["controls_ok"]),
            "train_norm_large": bool(U2 / float(ctl["labels"][lab]["resid_var_tuned"]) > ref_U2),
            "held_out_signal": bool(p["L_lo"] > 0 or not (d95[0] <= 0 <= d95[1])),
            "assoc_gone_after_common": bool(rep_pub_o and not rep_pub_d),
            "alpha_negative": bool(p["alpha"] < 0 and not (p["ci"][0] <= 0 <= p["ci"][1])),
            "null_inflated": bool(fz["decision_booleans"]["null_inflated"]),
            "power_poor": bool(fz["decision_booleans"]["power_poor"]),
        }
        res["labels"][lab] = L
    labs = list(cfg.labels)
    differs = len(labs) == 2 and any(
        res["labels"][labs[0]]["booleans"][k] != res["labels"][labs[1]]["booleans"][k]
        for k in ("floor_pos", "assoc_neg")
    )
    for lab in labs:
        res["labels"][lab]["booleans"]["other_label_differs"] = bool(differs)
        res["labels"][lab]["decision_rows"] = decision_rows(res["labels"][lab]["booleans"])
        print(f"[witness] {lab} decision rows {res['labels'][lab]['decision_rows']}", flush=True)
    bad = [(lab, k) for lab in labs for k, v in res["labels"][lab]["identities"].items() if not v["ok"]]
    res["confirm_identities_ok"] = not bad
    _csv(out / "global_results.csv", grows)
    _csv(out / "anchor_results.csv", arows)
    write_json(out / "control_results.json", {k: ctl[k] for k in ("identities", "control_a", "control_b", "control_c",
                                                                   "rehearsal", "rank_sensitivity", "test_b")})  # fmt: skip
    np.savez(str(out / "spectrum.npz"), allow_pickle=False, **{lab: np.asarray(z[f"{lab}.spectrum"]) for lab in labs})
    res["wall_s"] = time.monotonic() - t0
    write_json(out / "witness.json", res)
    if bad:
        raise SystemExit(f"confirmation identity checks failed: {bad}")
    print(f"[witness] CONFIRM_DONE ({res['wall_s']:.0f}s)", flush=True)
    return res


def stage(name: str, X: np.ndarray, labels: Dict[str, np.ndarray], cfg: Config, out: Path,
          manifest: Dict[str, Any], a1: Optional[Any] = None) -> Dict[str, Any]:  # fmt: skip
    """Run one stage. Every stage before ``confirm`` sees the labels with confirmation entries hidden. ``controls`` runs
    the Amendment 1 stage (witness_controls; ``a1`` its A1Config)."""
    from curvyprobes.experiments import witness_controls

    out = Path(out)
    if name == "prepare":
        return prepare(X, labels, cfg, out, manifest)
    if name == "controls":
        conf = load_prepared(out)["conf"]
        return witness_controls.controls_stage(X, masked_labels(labels, conf), cfg, out, a1)
    if name == "freeze":
        return freeze_stage(out, cfg)
    if name == "confirm":
        return confirm_stage(X, labels, cfg, out)
    raise SystemExit(f"unknown stage {name}")


def file_digest(path: Path) -> str:
    """sha256 of a file; for .npz, of its arrays (name, dtype, shape, bytes in key order), since the zip container
    carries write times."""
    from curvyprobes.storage.records import sha256_file

    if path.suffix != ".npz":
        return sha256_file(path)
    h = hashlib.sha256()
    with np.load(path) as z:
        for k in sorted(z.files):
            a = np.ascontiguousarray(z[k])
            h.update(f"{k}|{a.dtype.str}|{a.shape}|".encode())
            h.update(a.tobytes())
    return h.hexdigest()


def _stage_files(out: Path, names: Sequence[str]) -> Dict[str, str]:
    missing = [n for n in names if not (out / n).exists()]
    if missing:
        raise SystemExit(f"missing stage inputs in {out}: {missing}")
    return {n: file_digest(out / n) for n in names}


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--stage", required=True, choices=("prepare", "controls", "freeze", "confirm"))
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--encoder", default="vit_base", choices=tuple(ENCODERS))
    p.add_argument("--parquet-path", default=None)
    p.add_argument("--embedding-column", default=None)
    p.add_argument("--label-table", default="/path/to/data/effdim/labels_Smith42_galaxies_v2.0_test.parquet")
    p.add_argument("--split-seed", type=int, default=20261020)
    p.add_argument("--pilot", type=int, default=0, help="controls: N realisations per block, timing to pilot.json only")
    p.add_argument("--n-null-b", type=int, default=500, choices=(500, 300), help="controls: test-B nulls per condition")
    if prog is not None:
        p.prog = prog
    a = p.parse_args(argv)
    a.parquet_path = a.parquet_path or ENCODERS[a.encoder][0]
    a.embedding_column = a.embedding_column or ENCODERS[a.encoder][1]
    cfg = Config(split_seed=a.split_seed)
    out = Path(a.out)
    run_stage(a.stage, a, cfg, out)


def run_stage(name: str, a: argparse.Namespace, cfg: Config, out: Path) -> Dict[str, Any]:
    from curvyprobes.experiments.witness_controls import A1Config

    if name == "freeze":
        return freeze_stage(out, cfg)
    inp = load_inputs(a)
    print(f"[witness] inputs checked: X {inp['manifest']['X_shape']} sha {inp['manifest']['X_content_sha256'][:12]}",
          flush=True)  # fmt: skip
    a1 = A1Config(n_null_b=a.n_null_b, pilot=a.pilot)
    return stage(name, inp["X"], inp["labels"], cfg, out, inp["manifest"], a1)


__all__: List[str] = [
    "Config",
    "three_way_split",
    "masked_labels",
    "fit_instrument",
    "prepare",
    "controls_stage",
    "freeze_stage",
    "confirm_stage",
    "stage",
    "main",
]
