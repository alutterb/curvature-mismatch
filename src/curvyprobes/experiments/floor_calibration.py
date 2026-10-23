"""The linear-floor calibration (docs/superpowers/specs/2026-10-17-linear-floor-split-design.md, Calibration): the
handoff's arc F_kappa(t) = (sin(kappa t) / kappa, (1 - cos(kappa t)) / kappa), T ~ Uniform[-1, 1], embedded in R^768 by a
fixed random isometry, Y = T + label noise of known variance, at the paper's sample size; the global split of
linear_floor must recover the truth: without noise in X the closed-form floor of the span {1, sin kappa t,
cos kappa t}; with isotropic noise in X, m = E[T | X] and R_Bayes = sigma^2 + E[Var(T | X)] by quadrature over the
latent, and the best affine readout by population OLS on a 10^6 sample. A version with kappa varying along t checks
that the local floor is larger where the arc bends more; a whitening check closes it."""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np

from curvyprobes.experiments import linear_floor as lf


KAPPAS = (0.0, 0.5, 1.0, 2.0, 3.0)
KAPPA_MAX = 3.0  # the varying arc: curvature kappa(t) = KAPPA_MAX (1 + t) / 2
SIGMA_Y = 0.1  # label noise sd: R_Bayes = 0.01 without noise in X
N_POINTS = 86_471  # the paper's sample size
D = 768
N_TRUTH = 1_000_000
N_GRID = 4001  # the latent grid of the quadrature
SEED = 20261020
WHITEN_K = 20  # the whitening check's residual kNN: a fixed k (the check is of invariance, not of accuracy)


def arc(kappa: float) -> Callable[[np.ndarray], np.ndarray]:
    """t -> F_kappa(t) (n, 2), unit speed; F_0(t) = (t, 0)."""
    if kappa == 0.0:
        return lambda t: np.stack([t, np.zeros_like(t)], axis=1)
    return lambda t: np.stack([np.sin(kappa * t) / kappa, (1.0 - np.cos(kappa * t)) / kappa], axis=1)


def varying_arc() -> Callable[[np.ndarray], np.ndarray]:
    """The unit-speed plane curve with curvature KAPPA_MAX (1 + t) / 2 at arc length t in [-1, 1] (turning angle
    KAPPA_MAX (1 + t)^2 / 4), integrated on a fine grid and interpolated."""
    g = np.linspace(-1.0, 1.0, 200_001)
    th = KAPPA_MAX * (1.0 + g) ** 2 / 4.0
    dt = g[1] - g[0]
    xy = np.stack([np.cumsum(np.cos(th)) * dt, np.cumsum(np.sin(th)) * dt], axis=1)
    return lambda t: np.stack([np.interp(t, g, xy[:, 0]), np.interp(t, g, xy[:, 1])], axis=1)


def closed_form_floor(F: Callable[[np.ndarray], np.ndarray], n_nodes: int = 400) -> float:
    """G = min over affine readouts of E[(T - a - b . F(T))^2], T ~ Uniform[-1, 1], by Gauss-Legendre quadrature."""
    t, wq = np.polynomial.legendre.leggauss(n_nodes)
    wq = wq / 2.0
    B = np.column_stack([np.ones_like(t), F(t)])
    coef, *_ = np.linalg.lstsq(B * np.sqrt(wq)[:, None], t * np.sqrt(wq), rcond=None)
    return float(wq @ (t - B @ coef) ** 2)


def posterior(z: np.ndarray, F: Callable[[np.ndarray], np.ndarray], sigma_x: float) -> Dict[str, np.ndarray]:
    """E[T | z] and Var(T | z) for z = F(T) + sigma_x N(0, I_2) (the in-plane coordinates; the other 766 noise
    coordinates are independent of T), T uniform: quadrature over N_GRID latent points, in chunks."""
    g = np.linspace(-1.0, 1.0, N_GRID)
    Fg = F(g)
    m, v = np.empty(z.shape[0]), np.empty(z.shape[0])
    f2 = (Fg**2).sum(axis=1)
    for lo in range(0, z.shape[0], 2000):
        zz = z[lo : lo + 2000]
        lw = (zz @ Fg.T - 0.5 * f2[None, :]) / sigma_x**2  # -|z - F|^2 / (2 sigma^2) up to a per-row constant
        w = np.exp(lw - lw.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        m[lo : lo + 2000] = w @ g
        v[lo : lo + 2000] = w @ g**2 - m[lo : lo + 2000] ** 2
    return {"m": m, "var": v}


def noisy_truth(F: Callable[[np.ndarray], np.ndarray], sigma_x: float, seed: int) -> Dict[str, float]:
    """R_Bayes = SIGMA_Y^2 + E[Var(T | X)], the population best affine readout of Y on X (OLS of m on [1, z] over
    N_TRUTH draws: the 766 noise coordinates orthogonal to the plane are independent of everything and get weight 0)
    and its floor G = E[(m - f*)^2]; R_lin* = R_Bayes + G."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(-1.0, 1.0, N_TRUTH)
    z = F(t) + sigma_x * rng.standard_normal((N_TRUTH, 2))
    post = posterior(z, F, sigma_x)
    B = np.column_stack([np.ones(N_TRUTH), z])
    coef, *_ = np.linalg.lstsq(B, post["m"], rcond=None)
    G = float(np.mean((post["m"] - B @ coef) ** 2))
    rb = SIGMA_Y**2 + float(np.mean(post["var"]))
    return {"R_Bayes": rb, "G": G, "R_lin": rb + G}


def sample(
    F: Callable[[np.ndarray], np.ndarray], U: np.ndarray, sigma_x: float, n: int, seed: int
) -> Dict[str, np.ndarray]:
    """n draws: t, X = F(t) U^T + sigma_x N(0, I_D), Y = t + SIGMA_Y N(0, 1)."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(-1.0, 1.0, n)
    X = F(t) @ U.T
    if sigma_x > 0:
        X = X + sigma_x * rng.standard_normal(X.shape)
    return {"t": t, "X": X, "y": t + SIGMA_Y * rng.standard_normal(n)}


def isometry(seed: int, d: int = D) -> np.ndarray:
    """(d, 2) orthonormal columns (QR of a seeded Gaussian)."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, 2)))
    return q


def offmanifold_sigma(
    X: np.ndarray, panel_idx: np.ndarray, F: Callable[[np.ndarray], np.ndarray], d_local: int = 16
) -> Dict[str, float]:
    """The real data's off-manifold scale carried to the arc: q = v_off / (tr Sigma - v_off), v_off the median over
    the anchors of the mean squared residual of their panel points outside the panel's top d_local principal
    directions (centred at the panel mean); the arc's isotropic noise sigma_x has total variance D sigma_x^2 = q V_arc,
    V_arc = E|F(T) - E F(T)|^2."""
    tot = float(np.trace(np.cov(X, rowvar=False, bias=True)))
    v = []
    for idx in panel_idx:
        P = X[idx] - X[idx].mean(axis=0)
        s = np.linalg.svd(P, compute_uv=False) ** 2 / P.shape[0]
        v.append(float(s[d_local:].sum()))
    v_off = float(np.median(v))
    q = v_off / (tot - v_off)
    t, wq = np.polynomial.legendre.leggauss(400)
    Ft = F(t)
    wq = wq / 2.0
    V_arc = float(wq @ ((Ft - wq @ Ft) ** 2).sum(axis=1))
    return {"v_off": v_off, "trace": tot, "q": q, "V_arc": V_arc, "sigma_x": float(np.sqrt(q * V_arc / D))}


def calibration_config(budget: str = "spec") -> lf.Config:
    """The calibration's settings: the global split without the learning curve and the pure readouts (they enter no
    recovery check). "spec": every readout of the bound, as linear_floor's spec budget; "reduced" (runtime ruling
    R6): the residual models' choices made in fold 0 and reused, kNN only (no kernel ridge)."""
    if budget == "reduced":
        return lf.Config(choose="first_fold", pure=False, kernel=False)
    return lf.Config(pure=False)


def recovery(rec: Dict[str, Any], truth: Dict[str, float]) -> Dict[str, Any]:
    """Whether the global split recovers the truth: R_Bayes inside R_flex's interval, G inside G^'s interval, R_lin*
    inside the best affine readout's interval (its excess over the truth about 0)."""
    iv = rec["interval"]
    s = rec["split"]
    return {
        "truth": truth,
        "R_flex": s["R_flex"],
        "G_hat": s["G_hat"],
        "R_lin": s["R_lin"],
        "R_Bayes_in_R_flex_interval": bool(iv["R_flex"][0] <= truth["R_Bayes"] <= iv["R_flex"][1]),
        "G_in_G_hat_interval": bool(iv["G_hat"][0] <= truth["G"] <= iv["G_hat"][1]),
        "R_lin_in_interval": bool(iv["R_lin"][0] <= truth["R_lin"] <= iv["R_lin"][1]),
        "best_affine_excess_over_truth": s["R_lin"] - truth["R_lin"],
    }


def local_check(
    smp: Dict[str, np.ndarray], cfg: lf.Config, seed: int, n_anchors: int = 512, k: int = 2048
) -> Dict[str, Any]:
    """The varying arc: anchors (seeded), their k-neighbour panels, a seeded half partition, the local floor G^_a of
    each side (lf.side_readouts, lf.local_terms) averaged over the sides, and its Spearman with the curvature at the
    anchor, KAPPA_MAX (1 + t_a) / 2."""
    from curvyprobes.experiments.curvature_split import _spearman
    from curvyprobes.probes.panels import knn_panel

    rng = np.random.default_rng(seed)
    n = smp["y"].size
    anchors = np.sort(rng.choice(n, n_anchors, replace=False))
    panel = knn_panel(smp["X"], anchors, k)
    part = np.zeros(n, dtype=np.int64)
    part[rng.permutation(n)[n // 2 :]] = 1
    terms = [
        lf.local_terms(lf.side_readouts(smp["X"], smp["y"], part, s, 0.1, cfg, seed + 100 * (s + 1)), panel["indices"])
        for s in (0, 1)
    ]
    G = (terms[0]["G"] + terms[1]["G"]) / 2
    kappa_a = KAPPA_MAX * (1.0 + smp["t"][anchors]) / 2.0
    ok = np.isfinite(G)
    return {
        "rho_G_kappa": _spearman(G[ok], kappa_a[ok]),
        "n_anchors": int(ok.sum()),
        "G_mean_by_kappa_tercile": [float(np.mean(G[ok][q])) for q in np.array_split(np.argsort(kappa_a[ok]), 3)],
    }


def whitening_check(smp: Dict[str, np.ndarray], cfg: lf.Config, seed: int, kappa: float) -> Dict[str, Any]:
    """The affine invariance of the floor: out-of-fold OLS predictions (near_ols with its ridge set to 0) and
    G^_OLS = MSE(OLS) - MSE(OLS + kNN of its residual, the kNN fitted in the raw coordinates) on X and on its whitening
    A (X - mean), which must agree to 1e-8; the same for near-OLS (its numerical ridge 1e-8 x trace is not affine
    invariant, so its difference is reported, not tested); and the arc's ||II|| at 64 points (the analytic decoder
    J = U F', d2F = U F'') before and after whitening."""
    from curvyprobes.data.surrogates import REL_RIDGE, near_ols
    from curvyprobes.experiments.linear_floor import whitened_geometry
    from curvyprobes.geometry.decoder import geometry_from_arrays
    from curvyprobes.geometry.whitening import whitening
    from curvyprobes.probes import knn_regress

    X, y = smp["X"], smp["y"]
    wh = whitening(X)
    Xw = (X - wh["mean"]) @ wh["A"]
    folds = lf.row_folds(np.ones(y.size, dtype=bool), cfg.n_folds, seed)
    out: Dict[str, Any] = {"condition_number": float(wh["cond"])}
    for tag, rel in (("ols", 0.0), ("near_ols", REL_RIDGE)):
        preds, ghat = [], []
        for Z in (X, Xw):
            p = np.empty(y.size)
            g = np.empty(y.size)
            for f in range(cfg.n_folds):
                tr, te = folds != f, folds == f
                o = near_ols(Z, y[:, None], tr, rel_ridge=rel)
                p[te] = Z[te] @ o["beta"][:, 0] + o["intercept"][0]
                res = y[tr] - Z[tr] @ o["beta"][:, 0] - o["intercept"][0]
                kn = knn_regress.fit_predict(X[tr], res, X[te], "euclidean", cfg.n_folds, seed, k_fixed=[WHITEN_K])
                g[te] = p[te] + kn["pred"][:, 0]
            preds.append(p)
            ghat.append(float(np.mean((p - y) ** 2) - np.mean((g - y) ** 2)))
        out[f"{tag}_max_abs_diff"] = float(np.max(np.abs(preds[0] - preds[1])))
        out[f"G_hat_{tag}"] = ghat
        out[f"G_hat_{tag}_abs_diff"] = abs(ghat[0] - ghat[1])
    U = smp["U"]
    t = np.linspace(-0.9, 0.9, 64)
    dF = np.stack([np.cos(kappa * t), np.sin(kappa * t)], axis=1)
    d2F = np.stack([-kappa * np.sin(kappa * t), kappa * np.cos(kappa * t)], axis=1)
    J, H = (dF @ U.T)[:, :, None], (d2F @ U.T)[:, :, None, None]
    img = arc(kappa)(t) @ U.T
    norms = []
    for geo in (geometry_from_arrays(J, H, img), whitened_geometry(J, H, img, wh)):
        norms.append(np.linalg.norm(geo["II"][:, :, 0, 0], axis=1) / geo["g"][:, 0, 0])
    out["II_norm_raw_median"] = float(np.median(norms[0]))
    out["II_norm_whitened_median"] = float(np.median(norms[1]))
    return out


def run_calibration(X: np.ndarray, panel_idx: np.ndarray, cfg: lf.Config) -> Dict[str, Any]:
    """The calibration: the real data's off-manifold scale (X and its published panel, label-free), the arcs at every
    kappa without and with noise in X against their truth, the varying arc's local check and the whitening check."""
    t0 = time.monotonic()
    scale = offmanifold_sigma(X, panel_idx, arc(0.0))
    print(f"[calibration] off-manifold scale q {scale['q']:.4f} sigma_x {scale['sigma_x']:.5f}", flush=True)
    U = isometry(SEED)
    cases: Dict[str, Any] = {}
    for i, kappa in enumerate(KAPPAS):
        F = arc(kappa)
        for noisy in (False, True):
            sx = scale["sigma_x"] if noisy else 0.0
            smp = sample(F, U, sx, N_POINTS, SEED + 10 * i + noisy)
            G0 = closed_form_floor(F)
            truth = (
                noisy_truth(F, sx, SEED + 100 + i)
                if noisy
                else {"R_Bayes": SIGMA_Y**2, "G": G0, "R_lin": SIGMA_Y**2 + G0}
            )
            rec, _ = lf.global_split(smp["X"], smp["y"], 0.1, cfg, SEED + 1000 * (i + 1), curve=False)
            name = f"kappa{kappa:g}_{'noisy' if noisy else 'clean'}"
            cases[name] = {**recovery(rec, truth), "split": rec["split"], "interval": rec["interval"]}
            print(
                f"[calibration] {name}: G {truth['G']:.5f} G^ {rec['split']['G_hat']:.5f} R_flex "
                f"{rec['split']['R_flex']:.5f} R_Bayes {truth['R_Bayes']:.5f} at {time.monotonic() - t0:.0f}s",
                flush=True,
            )
    local = local_check(sample(varying_arc(), U, scale["sigma_x"], N_POINTS, SEED + 77), cfg, SEED + 78)
    print(
        f"[calibration] varying arc: rho(G_a, kappa_a) {local['rho_G_kappa']:+.3f} at {time.monotonic() - t0:.0f}s",
        flush=True,
    )
    white = whitening_check({**sample(arc(2.0), U, scale["sigma_x"], N_POINTS, SEED + 88), "U": U}, cfg, SEED + 89, 2.0)
    print(
        f"[calibration] whitening: OLS max diff {white['ols_max_abs_diff']:.2e}, G^_OLS diff "
        f"{white['G_hat_ols_abs_diff']:.2e}, near-OLS max diff {white['near_ols_max_abs_diff']:.2e}, ||II|| "
        f"{white['II_norm_raw_median']:.3f} -> {white['II_norm_whitened_median']:.3f} at {time.monotonic() - t0:.0f}s",
        flush=True,
    )
    return {
        "experiment": "linear-floor-calibration",
        "scale": scale,
        "cases": cases,
        "varying_arc": local,
        "whitening": white,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()},
        "sigma_y": SIGMA_Y,
        "n": N_POINTS,
        "wall_s": time.monotonic() - t0,
    }


def main_calibration(a: argparse.Namespace, out: Path) -> None:
    """The calibration job: X as the published job read it (sha-checked by split_reliability.load_inputs) and the
    published panel; writes floor_calibration.json."""
    from curvyprobes.config import prereg_stats
    from curvyprobes.data.sampling import anchor_indices
    from curvyprobes.experiments import split_reliability as sr
    from curvyprobes.probes.panels import knn_panel

    a.label = "mag_r"  # X is the same for every label; only X and the published panel are used
    inp, _ = sr.load_inputs(a)
    anchors = anchor_indices(
        inp.X.shape[0],
        prereg_stats.SPLIT_SEED,
        prereg_stats.HOLDOUT_FRACTION,
        prereg_stats.N_ANCHORS,
        prereg_stats.ANCHOR_DRAW_SEED,
    )["anchor_idx"]
    row = run_calibration(inp.X, knn_panel(inp.X, anchors, 2048)["indices"], calibration_config(a.budget))
    row["budget"] = a.budget
    (out / "floor_calibration.json").write_text(json.dumps(row, indent=1) + "\n")
    print("FLOOR_DONE", flush=True)
