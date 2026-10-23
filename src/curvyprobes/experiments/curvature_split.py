"""Curvature split: what no linear readout reaches, and what the fitted weights leave.

docs/superpowers/specs/2026-10-16-curvature-split-design.md. For a label y and a ridge probe w, the probe residual's
curvature along the data manifold splits as H - B w = (H - B w_curv) + B (w_curv - w): U, the share no linear map
removes, L, the share between the two maps, and X, their cross term, all as cross-fitted energies over a point
partition (weights on one part, norms on the other), so label noise cancels. B_a is the data's local quadratic fit
of the 768 coordinates in the decoder's tangent frame. One label per run; a calibration on planted fields, Haar and
anchor-permutation nulls, a 32-block bootstrap. Unblinded and exploratory. No torch.
"""

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np

from curvyprobes.experiments.curvature_capacity import Inputs, sha256_bytes
from curvyprobes.geometry.ii_spectrum import sym_flatten
from curvyprobes.geometry.local_fit import anchor_fits, haar_matrices, haar_rotate
from curvyprobes.stats import (
    balanced_halvings,
    block_weights,
    curv_fit,
    lambda_grid,
    overlap_blocks,
    overlap_matrix,
    split_energies,
)


SEED = 20261016
OFFSETS = {
    "partition": 0,
    "halves": 1,
    "halvings": 2,
    "lambda_folds": 3,
    "calibration": 4,
    "haar": 5,
    "permutations": 6,
    "bootstrap": 7,
    "ring_folds": 8,
}  # ring_folds unused: the ring is scored out of fold
LOWER_Q, UPPER_Q = 1.25, 98.75  # Bonferroni over the two labels
VARIANTS = ("full", "traceless")


@dataclass
class Config:
    n_splits: int = 5
    n_halvings: int = 10
    balance: float = 0.10
    n_folds: int = 4
    lam_exps: Tuple[int, ...] = tuple(range(-8, 3))
    ts: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5)
    n_haar: int = 200
    n_perm: int = 200
    n_radius_bins: int = 8
    n_boot: int = 1000
    n_boot_cal: int = 100
    n_blocks: int = 32
    k_ring: int = 4096
    min_rows: int = 32  # prereg_stats.MIN_FINITE_NEIGHBOURS; the fit needs max(min_rows, n_coef + 8) rows
    sec_ridge: float = 1.0
    calibration_rule: str = "spec"  # "spec": share gate, t scales the planted field; "revised": review C2 + I1
    allow_monotone_correction: bool = False  # correct a monotone, stable calibration bias above the gate (flagged)
    seed: int = SEED


def freeze_split(X: np.ndarray, anchor_idx: np.ndarray, panel: Dict[str, np.ndarray], cfg: Config) -> Dict[str, Any]:
    """The new frozen arrays: the point partition (n,) 0/1, the evaluation halves (2 parts, S, b, 2, k) with -1 padding
    (each anchor's panel neighbours in a part, split in two halves of equal size per split), the rings (b, k_ring -
    k_panel) (neighbours k_panel + 1 to k_ring), the overlap blocks of the panel and their balanced halvings."""
    from curvyprobes.probes.panels import knn_panel

    n = X.shape[0]
    idx = panel["indices"]
    b, k_panel = idx.shape
    part = np.zeros(n, dtype=np.int64)
    part[np.random.default_rng(cfg.seed + OFFSETS["partition"]).permutation(n)[n // 2 :]] = 1
    rng = np.random.default_rng(cfg.seed + OFFSETS["halves"])
    per = [[idx[a][part[idx[a]] == p] for a in range(b)] for p in (0, 1)]
    kmax = max(len(nb) // 2 for p in (0, 1) for nb in per[p])
    halves = -np.ones((2, cfg.n_splits, b, 2, kmax), dtype=np.int64)
    for p in (0, 1):
        for s in range(cfg.n_splits):
            for a, nb in enumerate(per[p]):
                h = len(nb) // 2
                perm = rng.permutation(len(nb))
                halves[p, s, a, 0, :h] = nb[perm[:h]]
                halves[p, s, a, 1, :h] = nb[perm[h : 2 * h]]
    knn = knn_panel(X, anchor_idx, cfg.k_ring)["indices"]
    same = sum(set(knn[a, :k_panel].tolist()) == set(idx[a].tolist()) for a in range(b))
    blocks = overlap_blocks(overlap_matrix(idx), cfg.n_blocks)
    return {
        "part": part,
        "halves": halves,
        "rings": knn[:, k_panel:],
        "ring_panel_mismatch": np.array(b - same),
        "blocks": blocks,
        "halvings": balanced_halvings(blocks, cfg.n_halvings, cfg.balance, cfg.seed + OFFSETS["halvings"]),
        "anchor_idx": np.asarray(anchor_idx),
        "x_sha256": np.array(sha256_bytes(X)),
    }


def label_fits(
    X: np.ndarray, y: np.ndarray, ok: np.ndarray, anchor_idx: np.ndarray, Q: np.ndarray, halves: np.ndarray, cfg: Config
) -> np.ndarray:
    """(S, 2, b, m): the fitted Hessians of y on both halves of every split of one part (halves (S, b, 2, k))."""
    S, b = halves.shape[:2]
    m = Q.shape[2] * (Q.shape[2] + 1) // 2
    out = np.full((S, 2, b, m), np.nan)
    for a in range(b):
        f = anchor_fits(X, y[:, None], ok, int(anchor_idx[a]), Q[a], halves[:, a].reshape(2 * S, -1), cfg.min_rows)
        out[:, :, a] = f[:, 0].reshape(S, 2, m)
    return out


def projectors(d: int) -> np.ndarray:
    """(2, m, m): the identity (full Hessians) and the traceless projection P0, in sym_flatten coordinates."""
    e = sym_flatten(np.eye(d)) / np.sqrt(d)
    return np.stack([np.eye(e.size), np.eye(e.size) - np.outer(e, e)])


def _rotate(h: np.ndarray, R: np.ndarray) -> np.ndarray:
    """(K, S, 2, m): one anchor's half fits h (S, 2, m) rotated by each of its K Haar rotations R (K, d, d), through
    haar_rotate with the draws in its anchor axis."""
    S, _, m = h.shape
    hk = np.broadcast_to(h[:, :, None, None, :], (S, 2, R.shape[0], 1, m))
    return np.moveaxis(haar_rotate(hk, R)[:, :, :, 0], 2, 0)


def part_sums(
    X: np.ndarray,
    ok: np.ndarray,
    anchor_idx: np.ndarray,
    Q: np.ndarray,
    halves: np.ndarray,
    valid: np.ndarray,
    blocks: np.ndarray,
    h: np.ndarray,
    cfg: Config,
    haar: Optional[np.ndarray] = None,
    perm: Optional[np.ndarray] = None,
    signs: Optional[np.ndarray] = None,
    T: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """One point part's per-block sums, for the full and the traceless Hessians (leading axis 2). The fits B (S, 2, D, m)
    of the D coordinates at each valid anchor are made once, used and dropped. With xf(z1, z2) = (1/2S) sum_s
    (<F^A z1, F^B z2> + <F^B z1, F^A z2>), nv the same with A-A and B-B (naive), and bars the means over the 2S half
    fits: G = xf(B, B), r = xf(B, y), s = xf(y, y); Gn, rn, sn naive; Gm = Bbar Bbar^T, rm = Bbar ybar, sm = |ybar|^2.
    With ``signs`` (b, S, 2), the calibration noise N^{A,s} = sign D^s, N^{B,s} = sign' D^{s+1}, D^s the label's half
    difference (F^A(y) - F^B(y)) / sqrt(2) of split s (a half fit's own noise variance): rN = xf(B, N), sN = xf(N, N), BN = Bbar Nbar, hN = <ybar, Nbar>,
    Nbar = (1/2S) sum_s (N^A + N^B). With ``haar`` (K, b, d, d): r_haar (2, K, nb, D) = xf(B, R h R^T). With ``perm``
    (K, b), the anchor whose label Hessian is paired with each anchor's B: r_perm = xf(B_a, h_perm(a)), s_perm. ``T``
    replaces X as the targets of the B fits (the chart stays X; the tests pass noisy copies)."""
    S, b = halves.shape[:2]
    D, d = X.shape[1], Q.shape[2]
    m = d * (d + 1) // 2
    P = projectors(d)
    nb = cfg.n_blocks
    z: Dict[str, np.ndarray] = {k: np.zeros((2, nb, D, D)) for k in ("G", "Gn", "Gm")}
    z.update({k: np.zeros((2, nb, D)) for k in ("r", "rn", "rm", "rN", "BN")})
    z.update({k: np.zeros((2, nb)) for k in ("s", "sn", "sm", "sN", "hN")})
    if haar is not None:
        z["r_haar"] = np.zeros((2, haar.shape[0], nb, D))
    if perm is not None:
        z["r_perm"] = np.zeros((2, perm.shape[0], nb, D))
        z["s_perm"] = np.zeros((2, perm.shape[0], nb))
    c = 1.0 / (2 * S)
    for a in np.flatnonzero(valid):
        F = anchor_fits(
            X, X if T is None else T, ok, int(anchor_idx[a]), Q[a], halves[:, a].reshape(2 * S, -1), cfg.min_rows
        )
        F = F.reshape(S, 2, D, m)
        j = blocks[a]
        rot = _rotate(h[:, :, a], haar[:, a]) if haar is not None else None  # (K, S, 2, m)
        hp = np.moveaxis(h[:, :, perm[:, a]], 2, 0) if perm is not None else None  # (K, S, 2, m)
        for v in (0, 1):
            B = F @ P[v]
            y = h[:, :, a] @ P[v]
            BA = B[:, 0].transpose(1, 0, 2).reshape(D, S * m)
            BB = B[:, 1].transpose(1, 0, 2).reshape(D, S * m)
            yA, yB = y[:, 0].reshape(-1), y[:, 1].reshape(-1)
            C = BA @ BB.T
            z["G"][v, j] += c * (C + C.T)
            z["Gn"][v, j] += c * (BA @ BA.T + BB @ BB.T)
            z["r"][v, j] += c * (BA @ yB + BB @ yA)
            z["rn"][v, j] += c * (BA @ yA + BB @ yB)
            z["s"][v, j] += c * 2.0 * (yA @ yB)
            z["sn"][v, j] += c * (yA @ yA + yB @ yB)
            Bbar = B.mean(axis=(0, 1))  # (D, m)
            ybar = y.mean(axis=(0, 1))
            z["Gm"][v, j] += Bbar @ Bbar.T
            z["rm"][v, j] += Bbar @ ybar
            z["sm"][v, j] += ybar @ ybar
            if signs is not None:
                Dn = (y[:, 0] - y[:, 1]) / np.sqrt(2.0)  # (S, m): the variance of one half fit's noise
                NA = signs[a, :, 0, None] * Dn
                NB = signs[a, :, 1, None] * np.roll(Dn, -1, axis=0)
                z["rN"][v, j] += c * (BA @ NB.reshape(-1) + BB @ NA.reshape(-1))
                z["sN"][v, j] += c * 2.0 * (NA.reshape(-1) @ NB.reshape(-1))
                Nbar = c * (NA + NB).sum(axis=0)
                z["BN"][v, j] += Bbar @ Nbar
                z["hN"][v, j] += ybar @ Nbar
            if rot is not None:
                ry = rot @ P[v]
                z["r_haar"][v, :, j] += (
                    c * (BA @ ry[:, :, 1].reshape(len(ry), -1).T + BB @ ry[:, :, 0].reshape(len(ry), -1).T).T
                )
            if hp is not None:
                py = hp @ P[v]
                pA, pB = py[:, :, 0].reshape(len(py), -1), py[:, :, 1].reshape(len(py), -1)
                z["r_perm"][v, :, j] += c * (BA @ pB.T + BB @ pA.T).T
                z["s_perm"][v, :, j] += c * 2.0 * np.einsum("ki,ki->k", pA, pB)
    return z


def combos(cfg: Config) -> List[Tuple[int, int, int]]:
    """(halving, estimation part, training half) of every cross-fit: 2 parts x 2 block halves x n_halvings."""
    return [(hv, e, half) for hv in range(cfg.n_halvings) for e in (0, 1) for half in (0, 1)]


def combo_folds(halvings: np.ndarray, cfg: Config) -> Dict[Tuple[int, int], np.ndarray]:
    """The lambda folds of each (halving, training half): its training blocks in a seeded order, dealt into n_folds."""
    rng = np.random.default_rng(cfg.seed + OFFSETS["lambda_folds"])
    out = {}
    for hv in range(cfg.n_halvings):
        for half in (0, 1):
            train = np.flatnonzero(halvings[hv] == half)
            folds = np.zeros(train.size, dtype=np.int64)
            folds[rng.permutation(train.size)] = np.arange(train.size) % cfg.n_folds
            out[(hv, half)] = folds
    return out


def split_over_combos(
    G: np.ndarray, r: np.ndarray, s: np.ndarray, W: np.ndarray, halvings: np.ndarray, cfg: Config
) -> Dict[str, np.ndarray]:
    """The split over every cross-fit, for K right-hand sides at once. G (2 parts, nb, D, D) per-block xf(B, B) of one
    variant; r (2, K, nb, D), s (2, K, nb) per-block xf(B, y), xf(y, y); W (2, A, D) the probes fitted on each part.
    w_curv is fitted on the training blocks of the estimation part (lambda by the rule) and the energies are summed
    on the test blocks of the other part. Returns E, U, L, X (n_combo, K, A), lam and k (n_combo, K), wc
    (n_combo, K, D)."""
    folds = combo_folds(halvings, cfg)
    out: Dict[str, List[np.ndarray]] = {k: [] for k in ("E", "U", "L", "X", "lam", "k", "wc")}
    for hv, e, half in combos(cfg):
        train, test = np.flatnonzero(halvings[hv] == half), np.flatnonzero(halvings[hv] != half)
        fit = curv_fit(G[e], r[e], s[e], train, folds[(hv, half)], cfg.lam_exps)
        en = split_energies(
            G[1 - e][test].sum(axis=0),
            r[1 - e][:, test].sum(axis=1)[:, None, :],
            s[1 - e][:, test].sum(axis=1)[:, None],
            W[e][None],
            fit["v"][:, None, :],
        )
        for k in ("E", "U", "L", "X"):
            out[k].append(en[k])
        out["lam"].append(fit["lam"])
        out["k"].append(fit["k"])
        out["wc"].append(fit["v"])
    return {k: np.stack(v) for k, v in out.items()}


def shares(res: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """U, L, X as ratios of sums over the cross-fits (axis 0) to E, R = 1 - U; E the summed energy."""
    E = res["E"].sum(axis=0)
    U, L, X = (res[k].sum(axis=0) / E for k in ("U", "L", "X"))
    return {"E": E, "U": U, "L": L, "X": X, "R": 1.0 - U}


def full_fit(G: np.ndarray, r: np.ndarray, s: np.ndarray, cfg: Config, seed_offset: int = 0) -> Dict[str, np.ndarray]:
    """w_curv on all blocks of the parts summed in G (nb, D, D), r (K, nb, D), s (K, nb), lambda by the rule over
    n_folds seeded folds of all blocks."""
    nb = G.shape[0]
    folds = np.zeros(nb, dtype=np.int64)
    rng = np.random.default_rng(cfg.seed + OFFSETS["lambda_folds"] + 1000 + seed_offset)
    folds[rng.permutation(nb)] = np.arange(nb) % cfg.n_folds
    return curv_fit(G, r, s, np.arange(nb), folds, cfg.lam_exps)


def eval_overlap(frozen: Dict[str, Any], valid: np.ndarray, n: int, cfg: Config) -> Dict[str, float]:
    """Mean over the cross-fits of the share of evaluation-neighbourhood points (test blocks, evaluation part) that
    lie in an estimation neighbourhood (training blocks) of the same part (what the partition protects against) and of
    the estimation part (0 by construction)."""

    def points(p: int, sel: np.ndarray) -> np.ndarray:
        mask = np.zeros(n, dtype=bool)
        idx = frozen["halves"][p][:, sel].reshape(-1)
        mask[idx[idx >= 0]] = True
        return mask

    same, cross = [], []
    for hv, e, half in combos(cfg):
        on_train = frozen["halvings"][hv][frozen["blocks"]] == half
        ev = points(1 - e, valid & ~on_train)
        same.append(float((ev & points(1 - e, valid & on_train)).sum() / ev.sum()))
        cross.append(float((ev & points(e, valid & on_train)).sum() / ev.sum()))
    return {"same_part": float(np.mean(same)), "cross_part": float(np.mean(cross))}


def null_draws(valid: np.ndarray, radius: np.ndarray, d: int, cfg: Config) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The seeded draws of the nulls and the calibration: n_haar rotations per anchor (n_haar, b, d, d); n_perm
    permutations (n_perm, b) of the valid anchors within n_radius_bins quantile bins of the patch radius (invalid
    anchors map to themselves); the calibration noise signs (2 parts, b, S, 2)."""
    b = valid.size
    rng = np.random.default_rng(cfg.seed + OFFSETS["haar"])
    haar = np.stack([haar_matrices(rng, b, d) for _ in range(cfg.n_haar)])
    edges = np.quantile(radius[valid], np.linspace(0, 1, cfg.n_radius_bins + 1)[1:-1])
    bins = np.searchsorted(edges, radius)
    rng = np.random.default_rng(cfg.seed + OFFSETS["permutations"])
    perm = np.tile(np.arange(b), (cfg.n_perm, 1))
    for k in range(cfg.n_perm):
        for j in range(cfg.n_radius_bins):
            idx = np.flatnonzero(valid & (bins == j))
            perm[k, idx] = idx[rng.permutation(idx.size)]
    signs = np.random.default_rng(cfg.seed + OFFSETS["calibration"]).choice([-1.0, 1.0], (2, b, cfg.n_splits, 2))
    return haar, perm, signs


def bootstrap(
    G: np.ndarray,
    r: np.ndarray,
    s: np.ndarray,
    W: np.ndarray,
    halvings: np.ndarray,
    lam: np.ndarray,
    Wb: np.ndarray,
    cfg: Config,
    chunk: int = 50,
) -> Dict[str, np.ndarray]:
    """The block bootstrap of the split: every block sum weighted by its count in the replicate (Wb (n_rep, nb)), in
    training and in evaluation alike; w_curv refitted in each replicate and cross-fit with lam (n_combo, K) fixed at
    its full-data value. G, r, s, W as in split_over_combos. Returns E, U, L, X summed over the cross-fits
    (n_rep, K, A) and n_indefinite (K,): the replicate cross-fits whose G_train + lam I is not positive definite (the
    reweighted blocks can make it so; solved by LU, counted)."""
    from scipy.linalg import LinAlgError, cho_factor, cho_solve

    D = G.shape[-1]
    n_rep, K, A = Wb.shape[0], r.shape[1], W.shape[1]
    out = {k: np.zeros((n_rep, K, A)) for k in ("E", "U", "L", "X")}
    n_indef = np.zeros(K, dtype=np.int64)
    eye = np.eye(D)
    for ci, (hv, e, half) in enumerate(combos(cfg)):
        train, test = np.flatnonzero(halvings[hv] == half), np.flatnonzero(halvings[hv] != half)
        Gtr_b = G[e][train].reshape(train.size, -1)
        Gev_b = G[1 - e][test].reshape(test.size, -1)
        for lo in range(0, n_rep, chunk):
            w = Wb[lo : lo + chunk]
            R = w.shape[0]
            Gtr = (w[:, train] @ Gtr_b).reshape(R, D, D)
            Gev = (w[:, test] @ Gev_b).reshape(R, D, D)
            rtr = np.einsum("rb,kbd->rkd", w[:, train], r[e][:, train])
            rev = np.einsum("rb,kbd->rkd", w[:, test], r[1 - e][:, test])
            sev = w[:, test] @ s[1 - e][:, test].T  # (R, K)
            for k in range(K):
                wc = np.zeros((R, D))
                for i in range(R):
                    A_i = Gtr[i] + lam[ci, k] * eye
                    try:
                        wc[i] = cho_solve(cho_factor(A_i, lower=True, check_finite=False), rtr[i, k])
                    except LinAlgError:
                        n_indef[k] += 1
                        wc[i] = np.linalg.solve(A_i, rtr[i, k])
                en = split_energies(Gev[:, None], rev[:, k, None], sev[:, k, None], W[e][None], wc[:, None])
                for key in out:
                    out[key][lo : lo + R, k] += en[key]
    return {**out, "n_indefinite": n_indef}


def calibration_sums(
    z: List[Dict[str, np.ndarray]], v: int, c: np.ndarray, c_part: np.ndarray, ts: Tuple[float, ...]
) -> Dict[str, np.ndarray]:
    """Per-block sums of the planted fields H_pl = B c + t U^(p) + N on part p, for each t, from part_sums' sums z (one
    dict per part) in variant v: c the full-data w_curv, U^(p) = ybar - Bbar c_part[1 - p] the label's residual
    Hessian off the span fitted on the other part, N the calibration noise. Returns r (2, T, nb, D), s (2, T, nb) and
    the oracle sums for U_true: xBU = xf(B, U) (2, nb, D), UU = xf(U, U) (2, nb)."""
    r, s, xBU, UU = [], [], [], []
    for p in (0, 1):
        q = {k: x[v] for k, x in z[p].items()}
        cp = c_part[1 - p]
        bu = q["rm"] - q["Gm"] @ cp  # (nb, D)
        uu = q["sm"] - 2.0 * q["rm"] @ cp + np.einsum("d,bde,e->b", cp, q["Gm"], cp)
        un = q["hN"] - q["BN"] @ cp
        Gc = q["G"] @ c
        r.append(np.stack([Gc + t * bu + q["rN"] for t in ts]))
        s.append(
            np.stack([Gc @ c + t * t * uu + q["sN"] + 2 * t * (bu @ c) + 2 * (q["rN"] @ c) + 2 * t * un for t in ts])
        )
        xBU.append(bu)
        UU.append(uu)
    return {"r": np.stack(r), "s": np.stack(s), "xBU": np.stack(xBU), "UU": np.stack(UU)}


def u_true(
    G: np.ndarray,
    cal: Dict[str, np.ndarray],
    w: np.ndarray,
    c: np.ndarray,
    halvings: np.ndarray,
    cfg: Config,
    ts: Optional[np.ndarray] = None,
) -> np.ndarray:
    """(T,) the planted unreachable share t^2 xf(U, U) / xf(B (c - w) + t U) on the evaluation blocks, summed over the
    cross-fits like the estimate: the noise-free truth for the probe w (2, D) of each estimation part, at the planted
    amplitudes ts (default cfg.ts)."""
    ts = np.asarray(cfg.ts if ts is None else ts, dtype=np.float64)
    num, den = np.zeros(ts.size), np.zeros(ts.size)
    for hv, e, half in combos(cfg):
        test, v = np.flatnonzero(halvings[hv] != half), 1 - e
        dc = c - w[e]
        uu = cal["UU"][v][test].sum()
        num += ts**2 * uu
        den += dc @ G[v][test].sum(axis=0) @ dc + 2 * ts * (dc @ cal["xBU"][v][test].sum(axis=0)) + ts**2 * uu
    return cast(np.ndarray, num / den)


def eval_sum(x: np.ndarray, halvings: np.ndarray, cfg: Config) -> np.ndarray:
    """A per-block sum x (2 parts, nb, ...) summed over the evaluation blocks of every cross-fit."""
    out = np.zeros(x.shape[2:])
    for hv, e, half in combos(cfg):
        out = out + x[1 - e][halvings[hv] != half].sum(axis=0)
    return out


def calibrate(
    z: List[Dict[str, np.ndarray]],
    v: int,
    G: np.ndarray,
    W: np.ndarray,
    halvings: np.ndarray,
    cfg: Config,
    c: np.ndarray,
    c_part: np.ndarray,
    lam_part: np.ndarray,
    E_real: float,
    UE_real: float,
) -> Dict[str, Any]:
    """The calibration of variant v under cfg.calibration_rule. "spec": the planted field B c + t U + N at t in cfg.ts
    and the share bias U_hat - U_true. "revised" (plan review C2 and I1, pending the user's approval): t rescaled so
    that the planted unreachable energy at t = 1 equals the real label's cross-fitted unreachable energy UE_real, and
    the bias measured in energy units against the larger scale, (U_hat - U_true) E_pl / max(E_pl, E_real). E_real and
    UE_real are the real label's E and U energies at alpha = 100 summed over the cross-fits. Also returns
    E_pl / E_real per t and the planted U field's reachable fraction per part, xBU^T (G_p + lam_p I)^-1 xBU / UU
    over all blocks of part p (a check that U_true is a truth)."""
    if cfg.calibration_rule not in ("spec", "revised"):
        raise ValueError(f"calibration_rule {cfg.calibration_rule!r} is neither 'spec' nor 'revised'")
    ts = np.asarray(cfg.ts, dtype=np.float64)
    base = calibration_sums(z, v, c, c_part, (1.0,))
    uu = float(eval_sum(base["UU"], halvings, cfg))
    scale = 1.0
    if cfg.calibration_rule == "revised":
        scale = float(np.sqrt(max(UE_real, 0.0) / uu)) if uu > 0 else 0.0
    cal = calibration_sums(z, v, c, c_part, tuple((scale * ts).tolist()))
    res = split_over_combos(G, cal["r"], cal["s"], W[:, :1], halvings, cfg)
    sh = shares(res)
    U_hat, E_pl = sh["U"][:, 0], sh["E"][:, 0]
    U_tr = u_true(G, cal, W[:, 0], c, halvings, cfg, scale * ts)
    share_bias = U_hat - U_tr
    bias = share_bias * E_pl / np.maximum(E_pl, E_real) if cfg.calibration_rule == "revised" else share_bias
    reach = []
    for p in (0, 1):
        xbu = cal["xBU"][p].sum(axis=0)
        A_p = G[p].sum(axis=0) + lam_part[p] * np.eye(G.shape[-1])
        reach.append(float(xbu @ np.linalg.solve(A_p, xbu) / cal["UU"][p].sum()))
    return {
        "res": res,
        "cal": cal,
        "U_hat": U_hat,
        "U_true": U_tr,
        "share_bias": share_bias,
        "bias": bias,
        "E_pl_over_E_real": E_pl / E_real,
        "t_scale": scale,
        "reachable_fraction": reach,
    }


def bias_correct(u: np.ndarray, est: np.ndarray, true: np.ndarray) -> np.ndarray:
    """U mapped through the calibration curve (est -> true, est increasing): piecewise linear, the end segments
    extended, clipped to [0, 1]."""
    shape = np.shape(u)
    u = np.atleast_1d(np.asarray(u, dtype=np.float64))
    out = np.interp(u, est, true)
    lo, hi = u < est[0], u > est[-1]
    out[lo] = true[0] + (u[lo] - est[0]) * (true[1] - true[0]) / (est[1] - est[0])
    out[hi] = true[-1] + (u[hi] - est[-1]) * (true[-1] - true[-2]) / (est[-1] - est[-2])
    return cast(np.ndarray, np.clip(out, 0.0, 1.0).reshape(shape))


def decoder_sums(
    Dan: np.ndarray, h: List[np.ndarray], valid: np.ndarray, blocks: np.ndarray, cfg: Config
) -> Dict[str, np.ndarray]:
    """Per-block sums with the decoder's analytic Hessians D_a = <e_j, II> (Dan (b, D, m)) in place of B: G (2, nb, D,
    D) = D D^T (noise-free, so no cross-fit) and r (2 parts, 2, nb, D) = D ybar, ybar the mean of the label's 2S half
    fits on that part."""
    d = int(round((np.sqrt(8 * Dan.shape[2] + 1) - 1) / 2))
    P = projectors(d)
    D = Dan.shape[1]
    G = np.zeros((2, cfg.n_blocks, D, D))
    r = np.zeros((2, 2, cfg.n_blocks, D))
    for a in np.flatnonzero(valid):
        for v in (0, 1):
            Dv = Dan[a] @ P[v]
            G[v, blocks[a]] += Dv @ Dv.T
            for p in (0, 1):
                r[p, v, blocks[a]] += Dv @ (h[p][:, :, a].mean(axis=(0, 1)) @ P[v])
    return {"G": G, "r": r}


def _rank(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    return cast(np.ndarray, (rankdata(x, axis=0) - 0.5) / x.shape[0])


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = _rank(a), _rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def rank_ridge_score(Ftr: np.ndarray, ytr: np.ndarray, Fte: np.ndarray, yte: np.ndarray, alpha: float) -> float:
    """Held-out Spearman correlation of a ridge fit of the training target's ranks on rank features (columns already
    rank-transformed), scored on the test anchors."""
    mu = Ftr.mean(axis=0)
    Z = Ftr - mu
    t = _rank(ytr)
    coef = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (t - t.mean()))
    return _spearman((Fte - mu) @ coef, yte)


SEC_FEATURES = (
    "local_label_var",
    "log_patch_radius",
    "count",
    "curv_unreachable",
    "curv_left",
    "probe_curv",
    "inner_resid_var",
)
SEC_MODELS = {"baseline": 3, "baseline+curvature": 6, "upper_reference": 7}  # the first n features


def secondary_features(
    inp: Inputs,
    Q: np.ndarray,
    frozen: Dict[str, Any],
    panel: Dict[str, np.ndarray],
    valid: np.ndarray,
    w: np.ndarray,
    b0: np.ndarray,
    wc: np.ndarray,
    cfg: Config,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per estimation part e (2, b, 7) features in SEC_FEATURES order from the anchor's panel neighbours in part e
    (the curvature parts cross-fitted on part e's halves, full Hessians: sqrt xf(r_c, r_c), sqrt xf((wc - w).x, .),
    |K| = sqrt xf(w.x, w.x), each clipped at 0) and the target (2, b): the probe's mean squared error on the anchor's
    ring in the other part (the probe w (2, D), b0 (2,) of part e never saw those points)."""
    S = cfg.n_splits
    rows = np.isfinite(inp.y)
    part = frozen["part"]
    feats = np.full((2, valid.size, len(SEC_FEATURES)), np.nan)
    target = np.full((2, valid.size), np.nan)
    for e in (0, 1):
        res = inp.y - inp.X @ w[e] - b0[e]
        T = np.stack([inp.y, inp.X @ w[e], inp.X @ wc[e]], axis=1)
        for a in np.flatnonzero(valid):
            F = anchor_fits(
                inp.X, T, rows, int(inp.anchor_idx[a]), Q[a], frozen["halves"][e][:, a].reshape(2 * S, -1), cfg.min_rows
            ).reshape(S, 2, 3, -1)
            C = np.einsum("sim,sjm->ij", F[:, 0], F[:, 1]) / (2 * S)
            C = C + C.T
            nb = panel["indices"][a]
            nb = nb[(part[nb] == e) & rows[nb]]
            ring = frozen["rings"][a]
            ring = ring[(part[ring] == 1 - e) & rows[ring]]
            feats[e, a] = [
                np.var(inp.y[nb]),
                np.log(panel["distances"][a, -1]),
                nb.size,
                np.sqrt(max(C[0, 0] - 2 * C[0, 2] + C[2, 2], 0.0)),
                np.sqrt(max(C[2, 2] - 2 * C[1, 2] + C[1, 1], 0.0)),
                np.sqrt(max(C[1, 1], 0.0)),
                np.var(res[nb]),
            ]
            target[e, a] = np.mean(res[ring] ** 2)
    return feats, target


def secondary(
    feats: np.ndarray, target: np.ndarray, valid: np.ndarray, frozen: Dict[str, Any], Wb: np.ndarray, cfg: Config
) -> Dict[str, Any]:
    """The pre-registered secondary metric: held-out Spearman of predicted against observed ring error, ridge on rank
    features fitted on one block half and scored on the other, for each model; the difference baseline + curvature
    minus baseline averaged over the cross-fits (2 parts x 2 halves x n_halvings), with its block-bootstrap interval."""
    blocks, halvings = frozen["blocks"], frozen["halvings"]
    ranked = np.full(feats.shape, np.nan)
    for e in (0, 1):
        ranked[e][valid] = _rank(feats[e][valid])

    def scores(weights: np.ndarray) -> np.ndarray:
        rho = np.zeros((len(combos(cfg)), len(SEC_MODELS)))
        for ci, (hv, e, half) in enumerate(combos(cfg)):
            side = halvings[hv][blocks]
            tr = np.repeat(np.flatnonzero(valid & (side == half)), weights[valid & (side == half)].astype(np.int64))
            te = np.repeat(np.flatnonzero(valid & (side != half)), weights[valid & (side != half)].astype(np.int64))
            for mi, nf in enumerate(SEC_MODELS.values()):
                rho[ci, mi] = rank_ridge_score(
                    ranked[e][tr, :nf], target[e][tr], ranked[e][te, :nf], target[e][te], cfg.sec_ridge
                )
        return rho

    rho = scores(np.ones(valid.size))
    diff = rho[:, 1] - rho[:, 0]
    boot = np.array([(lambda r: (r[:, 1] - r[:, 0]).mean())(scores(wb[blocks])) for wb in Wb])
    return {
        "rho_mean": dict(zip(SEC_MODELS, rho.mean(axis=0).tolist())),
        "diff_curvature_minus_baseline": float(diff.mean()),
        "diff_interval": [float(v) for v in np.percentile(boot, [LOWER_Q, UPPER_Q])],
        "diff_excludes_0": bool(np.percentile(boot, LOWER_Q) > 0 or np.percentile(boot, UPPER_Q) < 0),
        "n_boot": int(Wb.shape[0]),
    }


def match_cost(inp: Inputs, part: np.ndarray, w: np.ndarray, b0: np.ndarray, wc: np.ndarray) -> Dict[str, float]:
    """Global R^2 and MSE on the other part of w_curv.x (intercept refitted on its own part) against the ridge probe,
    averaged over the two estimation parts."""
    rows = np.isfinite(inp.y)
    out = {"r2_curv": 0.0, "r2_probe": 0.0, "mse_curv": 0.0, "mse_probe": 0.0}
    for e in (0, 1):
        re, rv = rows & (part == e), rows & (part != e)
        yv = inp.y[rv]
        bc = float(np.mean(inp.y[re] - inp.X[re] @ wc[e]))
        for name, pred in (("curv", inp.X[rv] @ wc[e] + bc), ("probe", inp.X[rv] @ w[e] + b0[e])):
            mse = float(np.mean((yv - pred) ** 2))
            out[f"mse_{name}"] += 0.5 * mse
            out[f"r2_{name}"] += 0.5 * (1.0 - mse / float(np.var(yv)))
    return out


COST_R2_DROP = 0.10  # "w_curv predicts much worse": its R^2 at least this far below the probe's


def variant_reading(v: Dict[str, Any]) -> str:
    """The spec's reading for one variant (full or traceless) at alpha = 100."""
    beyond = bool(v["gate"].get("corrected_beyond_gate", False))
    if not v["gate"]["ok"] and not beyond:
        return "not interpretable: " + ", ".join(v["gate"]["causes"])
    lo, hi = v["R_interval"]
    U, (h_lo, h_med, h_hi) = v["U"], v["haar"]["U_p1.25_p50_p98.75"]
    if lo >= 0.5:
        out = "mostly reachable: the mismatch is mostly curvature that least-squares weights leave"
        out += (
            "; preferentially reachable" if U < h_lo else "; not preferentially reachable (U not below the Haar band)"
        )
    elif hi < 0.5:
        out = "mostly unreachable"
        if U < h_med:
            out += "; specific to the label"
        elif U <= h_hi:
            out += "; generic for a curved field of this size"
        else:
            out += "; less reachable than an unaligned field of this size"
    else:
        out = "mixed"
    c = v["cost"]
    if c["r2_curv"] < c["r2_probe"] - COST_R2_DROP:
        out += (
            f"; w_curv predicts much worse than the probe (R2 {c['r2_curv']:.2f} against {c['r2_probe']:.2f}): "
            "least squares had a reason to leave that curvature"
        )
    if beyond:
        out += "; corrected beyond the gate (" + ", ".join(v["gate"]["causes"]) + ")"
    return out


GATE_BIAS, GATE_X = 0.10, 0.15
PROBES = ("alpha100", "alpha_star", "near_ols")


def fit_probes(inp: Inputs, part: np.ndarray, alpha_star: float) -> Tuple[np.ndarray, np.ndarray]:
    """W (2 parts, 3, D) and intercepts (2, 3): Ridge(100), Ridge(alpha_star) and near-OLS fitted on each part's
    finite rows, in PROBES order."""
    from curvyprobes.config.prereg_stats import ALPHA_RIDGE
    from curvyprobes.data.surrogates import near_ols
    from curvyprobes.probes.ridge import global_probe

    rows = np.isfinite(inp.y)
    W = np.zeros((2, 3, inp.X.shape[1]))
    b0 = np.zeros((2, 3))
    for p in (0, 1):
        rp = rows & (part == p)
        for j, alpha in enumerate((ALPHA_RIDGE, alpha_star)):
            W[p, j], b0[p, j] = global_probe(inp.X[rp], inp.y[rp], alpha)
        ols = near_ols(inp.X, inp.y[:, None], rp)
        W[p, 2], b0[p, 2] = ols["beta"][:, 0], float(ols["intercept"][0])
    return W, b0


def _split_record(sh: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    return {name: {k: float(sh[k][0, j]) for k in ("E", "U", "L", "X", "R")} for j, name in enumerate(PROBES)}


def _pct(x: np.ndarray) -> List[float]:
    return [float(v) for v in np.percentile(x, [LOWER_Q, 50, UPPER_Q])]


def run(
    inp: Inputs,
    cfg: Config,
    label: str,
    panel: Dict[str, np.ndarray],
    frozen: Dict[str, Any],
    alpha_star: float,
    partial: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The curvature split for one label: the record row and the per-anchor and replicate arrays. ``partial`` is
    called with the record so far after each variant (main writes it to disk, so a late crash loses no variant)."""
    from curvyprobes.geometry.local_fit import decoder_basis, local_pca_frames

    t0 = time.monotonic()
    timings: Dict[str, float] = {}

    def lap(name: str) -> None:
        timings[name] = round(time.monotonic() - t0 - sum(timings.values()), 1)
        print(f"[ksplit] {label} {name} done at {time.monotonic() - t0:.0f}s", flush=True)

    if cfg.calibration_rule not in ("spec", "revised"):
        raise ValueError(f"calibration_rule {cfg.calibration_rule!r} is neither 'spec' nor 'revised'")
    blocks, halvings, part = frozen["blocks"], frozen["halvings"], frozen["part"]
    n_found = int(np.unique(blocks).size)
    if n_found != cfg.n_blocks:
        raise SystemExit(
            f"overlap_blocks found {n_found} blocks, not {cfg.n_blocks}: the bootstrap would be degenerate"
        )
    Q = np.linalg.qr(np.asarray(inp.J, dtype=np.float64))[0]  # ii_frames' Q, without the II
    d = Q.shape[2]
    rows = np.isfinite(inp.y)
    W, b0 = fit_probes(inp, part, alpha_star)
    lap("probes")
    h = [label_fits(inp.X, inp.y, rows, inp.anchor_idx, Q, frozen["halves"][p], cfg) for p in (0, 1)]
    valid = rows[inp.anchor_idx] & np.isfinite(h[0]).all(axis=(0, 1, 3)) & np.isfinite(h[1]).all(axis=(0, 1, 3))
    haar, perm, signs = null_draws(valid, panel["distances"][:, -1], d, cfg)
    lap("label fits")
    z = [
        part_sums(inp.X, rows, inp.anchor_idx, Q, frozen["halves"][p], valid, blocks, h[p], cfg, haar, perm, signs[p])
        for p in (0, 1)
    ]
    del haar
    lap("B pass")
    Qp = local_pca_frames(inp.X, panel["indices"], d)
    hp = [label_fits(inp.X, inp.y, rows, inp.anchor_idx, Qp, frozen["halves"][p], cfg) for p in (0, 1)]
    vp = valid & np.isfinite(hp[0]).all(axis=(0, 1, 3)) & np.isfinite(hp[1]).all(axis=(0, 1, 3))
    zp = []
    for p in (0, 1):
        q = part_sums(inp.X, rows, inp.anchor_idx, Qp, frozen["halves"][p], vp, blocks, hp[p], cfg)
        zp.append({k: q[k] for k in ("G", "r", "s")})
        del q
    lap("local-PCA pass")
    dz = decoder_sums(decoder_basis(inp.J, inp.Hess), h, valid, blocks, cfg)
    lap("decoder basis")
    Wb = block_weights(np.arange(cfg.n_blocks), cfg.n_boot, cfg.seed + OFFSETS["bootstrap"])
    variants: Dict[str, Any] = {}
    head = {
        "experiment": "curvature-split",
        "label": label,
        "n_rows_finite": int(rows.sum()),
        "n_anchors_finite": int(rows[inp.anchor_idx].sum()),
        "n_anchors_used": int(valid.sum()),
        "n_anchors_used_local_pca": int(vp.sum()),
        "n_blocks_found": n_found,
        "y_sha256": sha256_bytes(inp.y),
        "partition": {"n_per_part": np.bincount(part).tolist(), **eval_overlap(frozen, valid, inp.X.shape[0], cfg)},
        "ring_panel_mismatch": int(frozen["ring_panel_mismatch"]),
        "alpha_star": alpha_star,
        "probe_norms": {name: [float(np.linalg.norm(W[p, j])) for p in (0, 1)] for j, name in enumerate(PROBES)},
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()},
    }
    arrays: Dict[str, Any] = {"anchor_idx": inp.anchor_idx, "blocks": blocks, "valid": valid, "halvings": halvings}
    c_parts = {}
    for v, name in enumerate(VARIANTS):
        G = np.stack([z[p]["G"][v] for p in (0, 1)])
        r = np.stack([z[p]["r"][v] for p in (0, 1)])[:, None]
        s = np.stack([z[p]["s"][v] for p in (0, 1)])[:, None]
        real = split_over_combos(G, r, s, W, halvings, cfg)
        sh = shares(real)
        ident = float(np.abs((real["U"] + real["L"] + real["X"]) / real["E"] - 1.0).max())
        naive = shares(
            split_over_combos(
                np.stack([z[p]["Gn"][v] for p in (0, 1)]),
                np.stack([z[p]["rn"][v] for p in (0, 1)])[:, None],
                np.stack([z[p]["sn"][v] for p in (0, 1)])[:, None],
                W[:, :1],
                halvings,
                cfg,
            )
        )
        c_full = full_fit(G.sum(axis=0), r[:, 0].sum(axis=0)[None], s[:, 0].sum(axis=0)[None], cfg)
        fits = [full_fit(G[p], r[p], s[p], cfg, 1 + p) for p in (0, 1)]
        c_part = np.stack([f["v"][0] for f in fits])
        c_parts[name] = c_part
        cb = calibrate(
            z,
            v,
            G,
            W,
            halvings,
            cfg,
            c_full["v"][0],
            c_part,
            np.array([f["lam"][0] for f in fits]),
            float(sh["E"][0, 0]),
            float(real["U"][:, 0, 0].sum()),
        )
        cal, cal_res, U_hat, U_tr, bias = cb["cal"], cb["res"], cb["U_hat"], cb["U_true"], cb["bias"]
        cal_boot = bootstrap(G, cal["r"], cal["s"], W[:, :1], halvings, cal_res["lam"], Wb[: cfg.n_boot_cal], cfg)
        U_hat_b = cal_boot["U"][:, :, 0] / cal_boot["E"][:, :, 0]
        lap(f"{name} calibration")
        haar_U = shares(
            split_over_combos(
                G,
                np.stack([z[p]["r_haar"][v] for p in (0, 1)]),
                np.broadcast_to(s, (2, cfg.n_haar, s.shape[2])),
                W[:, :1],
                halvings,
                cfg,
            )
        )["U"][:, 0]
        perm_U = shares(
            split_over_combos(
                G,
                np.stack([z[p]["r_perm"][v] for p in (0, 1)]),
                np.stack([z[p]["s_perm"][v] for p in (0, 1)]),
                W[:, :1],
                halvings,
                cfg,
            )
        )["U"][:, 0]
        lap(f"{name} nulls")
        boot = bootstrap(G, r, s, W[:, :1], halvings, real["lam"][:, :1], Wb, cfg)
        U_b = boot["U"][:, 0, 0] / boot["E"][:, 0, 0]
        lap(f"{name} bootstrap")
        monotone = bool(np.all(np.diff(U_hat) > 0))
        U = float(sh["U"][0, 0])
        U_c = float(bias_correct(np.array(U), U_hat, U_tr)) if monotone else U
        R_b = 1.0 - (bias_correct(U_b, U_hat, U_tr) if monotone else U_b)
        causes = [] if sh["E"][0, 0] > 0 else ["no detectable residual curvature (E <= 0)"]
        if abs(sh["X"][0, 0]) > GATE_X:
            causes.append(f"|X| {abs(sh['X'][0, 0]):.2f} > {GATE_X}")
        if cfg.calibration_rule == "revised" and cb["t_scale"] == 0.0:
            causes.append("no unreachable energy to plant (U E <= 0): the revised calibration is undefined")
        worst = int(np.argmax(np.abs(bias)))
        bias_fails = bool(abs(bias[worst]) > GATE_BIAS)
        if bias_fails:
            causes.append(f"calibration bias {abs(bias[worst]):.2f} > {GATE_BIAS} at t = {cfg.ts[worst]}")
        stable = bool(bias.max() - bias.min() <= GATE_BIAS)
        beyond = bool(cfg.allow_monotone_correction and bias_fails and len(causes) == 1 and monotone and stable)
        e_all = np.linalg.eigvalsh(G.sum(axis=(0, 1)))
        pos = e_all[e_all > 0]
        Gd = dz["G"][v]
        dec = shares(split_over_combos(np.stack([Gd, Gd]), dz["r"][:, v][:, None], s, W[:, :1], halvings, cfg))
        pca = shares(
            split_over_combos(
                np.stack([zp[p]["G"][v] for p in (0, 1)]),
                np.stack([zp[p]["r"][v] for p in (0, 1)])[:, None],
                np.stack([zp[p]["s"][v] for p in (0, 1)])[:, None],
                W,
                halvings,
                cfg,
            )
        )
        rec: Dict[str, Any] = {
            "split": _split_record(sh),
            "identity_max_abs": ident,
            "lambda": {
                "k_per_cross_fit": real["k"][:, 0].tolist(),
                "lam_per_cross_fit": real["lam"][:, 0].tolist(),
                "at_grid_edge": int(np.isin(real["k"][:, 0], [0, len(cfg.lam_exps) - 1]).sum()),
                "full_data_k": int(c_full["k"][0]),
            },
            "naive": {k: float(naive[k][0, 0]) for k in ("U", "L", "X")},
            "noise_share": float(1.0 - s.sum() / np.stack([z[p]["sn"][v] for p in (0, 1)]).sum()),
            "calibration": {
                "t": list(cfg.ts),
                "U_true": U_tr.tolist(),
                "U_hat": U_hat.tolist(),
                "rule": cfg.calibration_rule,
                "bias": bias.tolist(),
                "share_bias": cb["share_bias"].tolist(),
                "E_pl_over_E_real": cb["E_pl_over_E_real"].tolist(),
                "t_scale": cb["t_scale"],
                "reachable_fraction_per_part": cb["reachable_fraction"],
                "U_hat_boot_sd": U_hat_b.std(axis=0).tolist(),
                "boot_indefinite": int(cal_boot["n_indefinite"].sum()),
                "max_abs_bias": float(np.abs(bias).max()),
                "bias_spread": float(bias.max() - bias.min()),
                "monotone": monotone,
                "stable": stable,
            },
            "U": U,
            "U_corrected": U_c,
            "R": 1.0 - U_c,
            "R_interval": [float(v) for v in np.percentile(R_b, [LOWER_Q, UPPER_Q])],
            "boot_indefinite": int(boot["n_indefinite"].sum()),
            "haar": {"U_p1.25_p50_p98.75": _pct(haar_U), "percentile_of_U": float(100 * np.mean(haar_U < U))},
            "perm": {"U_p1.25_p50_p98.75": _pct(perm_U), "percentile_of_U": float(100 * np.mean(perm_U < U))},
            "span": {
                "participation_ratio": float(pos.sum() ** 2 / (pos**2).sum()),
                "n_negative_eigenvalues": int((e_all < 0).sum()),
                "dof_by_lambda": [
                    float((pos / (pos + lam)).sum()) for lam in lambda_grid(G.sum(axis=(0, 1)), cfg.lam_exps)
                ],
            },
            "local_pca": _split_record(pca),
            "decoder": {k: float(dec[k][0, 0]) for k in ("E", "U", "L", "X", "R")},
            "cost": match_cost(inp, part, W[:, 0], b0[:, 0], c_part),
            "gate": {"ok": not causes, "causes": causes, "corrected_beyond_gate": beyond},
        }
        rec["reading"] = variant_reading(rec)
        variants[name] = rec
        if partial is not None:
            partial({**head, **variants, "partial": True, "timings_s": timings})
        arrays.update(
            {
                f"{name}_haar_U": haar_U,
                f"{name}_perm_U": perm_U,
                f"{name}_boot_U": U_b,
                f"{name}_cal_U_hat_boot": U_hat_b,
                f"{name}_E": real["E"][:, 0],
                f"{name}_U": real["U"][:, 0],
                f"{name}_L": real["L"][:, 0],
                f"{name}_X": real["X"][:, 0],
            }
        )
    del z, zp
    sec: Dict[str, Any]
    try:
        feats, target = secondary_features(inp, Q, frozen, panel, valid, W[:, 0], b0[:, 0], c_parts["full"], cfg)
        sec = secondary(feats, target, valid, frozen, Wb, cfg)
        arrays.update({"sec_features": feats, "sec_target": target})
    except Exception as err:  # the primary is complete: a failure here is recorded, not fatal
        sec = {"error": f"{type(err).__name__}: {err}"}
    lap("secondary")
    row = {
        **head,
        **{name: variants[name] for name in VARIANTS},
        "secondary": sec,
        "reading": {name: variants[name]["reading"] for name in VARIANTS},
        "seed_offsets": OFFSETS,
        "provenance": inp.provenance,
        "timings_s": timings,
        "wall_s": time.monotonic() - t0,
    }
    return row, arrays


PANEL = "/path/to/data/EffDim/curvyprobes-capacity/out/frozen_panel.npz"
PANEL_SHA = "4426c6598f4230e0751711fc614daf2d1b5fc8490cc7f3ee9e6699e58a74046d"  # Test 1's frozen panel
ALPHA_STAR = {"mag_r": 0.1, "photo_z": 0.001}  # the review-robustness tuned records


def load_test1_panel(path: Path, inp: Inputs, want_sha: str = PANEL_SHA) -> Tuple[Dict[str, np.ndarray], str]:
    """Test 1's frozen panel, read only: refused unless its sha, anchors, X and k_panel are Test 1's."""
    from curvyprobes.storage.records import sha256_file

    got = sha256_file(str(path))
    if got != want_sha:
        raise SystemExit(f"sha256 {got} != expected {want_sha}: {path}")
    z = np.load(path)
    panel = {k: z[k] for k in z.files}
    if not np.array_equal(panel["anchor_idx"], inp.anchor_idx) or str(panel["x_sha256"]) != sha256_bytes(inp.X):
        raise SystemExit(f"{path}: Test 1's panel belongs to other anchors or another X")
    if int(panel["k_panel"]) != 2048:
        raise SystemExit(f"{path}: k_panel {int(panel['k_panel'])} != 2048")
    return panel, got


def load_or_freeze_split(
    path: Path, inp: Inputs, panel: Dict[str, np.ndarray], panel_sha: str, cfg: Config
) -> Tuple[Dict[str, Any], str]:
    """The new frozen arrays (partition, halves, rings, blocks, halvings): computed and written once through a
    temporary file, then only read, after checking that they belong to these anchors, this X and Test 1's panel."""
    from curvyprobes.storage.records import sha256_file

    if not path.exists():
        f: Dict[str, Any] = {**freeze_split(inp.X, inp.anchor_idx, panel, cfg), "panel_sha256": np.array(panel_sha)}
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, **f)
        os.replace(tmp, path)
    z = np.load(path)
    frozen = {k: z[k] for k in z.files}
    if not np.array_equal(frozen["anchor_idx"], inp.anchor_idx):
        raise SystemExit(f"{path}: frozen for other anchors")
    if str(frozen["x_sha256"]) != sha256_bytes(inp.X):
        raise SystemExit(f"{path}: frozen for another X")
    if str(frozen["panel_sha256"]) != panel_sha:
        raise SystemExit(f"{path}: frozen from another Test 1 panel")
    return frozen, sha256_file(str(path))


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    from curvyprobes.experiments.curvature_capacity import (
        COLUMN,
        GEOMETRY,
        LABEL_TABLE,
        LABELS,
        PARQUET,
        SPECTRA,
        load_inputs,
    )

    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--label", required=True, choices=LABELS)
    p.add_argument("--out", required=True, help="output directory (records, arrays, the frozen split)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--panel", default=PANEL, help="Test 1's frozen panel (read only)")
    p.add_argument(
        "--calibration-rule",
        default="spec",
        choices=("spec", "revised"),
        help="spec: the spec's share gate; revised: plan review C2 + I1 (needs the user's approval)",
    )
    p.add_argument(
        "--allow-monotone-correction",
        action="store_true",
        help="correct a monotone, stable calibration bias above the gate, flagged in the reading",
    )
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
    cfg = Config(calibration_rule=a.calibration_rule, allow_monotone_correction=a.allow_monotone_correction)
    inp = load_inputs(a)
    panel, panel_sha = load_test1_panel(Path(a.panel), inp)
    frozen, frozen_sha = load_or_freeze_split(out / "frozen_split.npz", inp, panel, panel_sha, cfg)
    inp.provenance.update({"panel_sha256": panel_sha, "frozen_split_sha256": frozen_sha, "threads": a.threads})
    part_path = out / f"ksplit_{a.label}_partial.json"

    def partial(rec: Dict[str, Any]) -> None:
        part_path.write_text(json.dumps({**rec, "provenance": inp.provenance}, indent=1) + "\n")

    row, arrays = run(inp, cfg, a.label, panel, frozen, ALPHA_STAR[a.label], partial)
    (out / f"ksplit_{a.label}.json").write_text(json.dumps(row, indent=1) + "\n")
    with open(out / "ksplit.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    np.savez_compressed(out / f"ksplit_{a.label}_arrays.npz", **arrays)
    for name in VARIANTS:
        v = row[name]
        sp = v["split"]["alpha100"]
        print(
            f"{a.label} {name}: U {sp['U']:.3f} L {sp['L']:.3f} X {sp['X']:.3f} | R {v['R']:.3f} "
            f"[{v['R_interval'][0]:.3f}, {v['R_interval'][1]:.3f}] | cal bias {v['calibration']['max_abs_bias']:.3f} | "
            f"Haar {v['haar']['U_p1.25_p50_p98.75']} | {v['reading']}",
            flush=True,
        )
    sec = row["secondary"]
    if "error" in sec:
        print(f"{a.label} secondary FAILED: {sec['error']} ({row['wall_s']:.0f}s)", flush=True)
    else:
        print(
            f"{a.label} secondary: diff {sec['diff_curvature_minus_baseline']:+.3f} {sec['diff_interval']} "
            f"({row['wall_s']:.0f}s)",
            flush=True,
        )
    print("KSPLIT_DONE", flush=True)
