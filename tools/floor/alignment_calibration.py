"""Theory-alignment check (user decision 2026-10-19, "Add all five (Recommended)"): Theorem 4 / eq. (19) of the white
paper "Geometric limits of affine probes" (2026-10-18). The quadratic graph F_theta(u) = (u_1, u_2, u^T Q_theta u / 2),
Q_theta = diag(cos theta, sin theta), U ~ N(0, s^2 I_2), embedded in R^768 by a fixed random isometry; target
y = u_2^2 / 2 plus Gaussian label noise sigma. Truth: G = (s^4 / 2) cos^2 theta, R_Bayes = sigma^2. The manifold's
bending at the origin ||II|| = ||Q_theta||_F = 1 for every theta, while the curvature the population-optimal readout
inherits is ||K*|| = sin theta (the projection of H onto span{Q_theta}). The split is estimated with linear_floor's
global_split (reduced budget: kNN residual model, fold-0 choices). Output: results/floor/alignment_calibration.json."""
import json
from pathlib import Path

import numpy as np

from curvyprobes.experiments import linear_floor as lf

S, SIGMA, N, D, SEED = 1.0, 0.1, 20000, 768, 20261021
THETAS = (0.0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2)
rng = np.random.default_rng(SEED)
U_iso = np.linalg.qr(rng.standard_normal((D, 3)))[0]           # 3 -> 768 isometry
cfg = lf.Config(choose="first_fold", pure=False, kernel=False)
out = {"s": S, "sigma": SIGMA, "n": N, "cases": []}
for i, th in enumerate(THETAS):
    r = np.random.default_rng(SEED + 1 + i)
    u = r.normal(0.0, S, size=(N, 2))
    x3 = np.column_stack([u, 0.5 * (np.cos(th) * u[:, 0] ** 2 + np.sin(th) * u[:, 1] ** 2)])
    X = x3 @ U_iso.T
    y = 0.5 * u[:, 1] ** 2 + r.normal(0.0, SIGMA, size=N)
    rec, _ = lf.global_split(X, y, 0.1, cfg, SEED + 100 * (i + 1), curve=False)
    Z = np.column_stack([X, np.ones(N)])
    w = np.linalg.lstsq(Z, y, rcond=None)[0][:-1]                # in-sample OLS weight, n = 20k >> p
    k_star = abs(float(U_iso[:, 2] @ w))                          # ||<w_N, II>||_F at the origin, ||Q_theta||_F = 1
    case = {"theta": th, "G_true": S**4 / 2 * np.cos(th) ** 2, "R_Bayes_true": SIGMA**2,
            "G_hat": rec["split"]["G_hat"], "G_hat_interval": rec["interval"]["G_hat"],
            "R_flex": rec["split"]["R_flex"], "II_norm": 1.0, "K_star_norm": k_star, "K_star_true": float(np.sin(th))}
    out["cases"].append(case)
    print(f"theta {th:.3f}: G {case['G_true']:.4f} G^ {case['G_hat']:.4f} {np.round(case['G_hat_interval'], 4).tolist()} "
          f"R_flex {case['R_flex']:.4f} | ||II|| 1 | ||K*|| {k_star:.3f} (true {np.sin(th):.3f})", flush=True)
p = Path(__file__).resolve().parents[2] / "results" / "floor"
p.mkdir(parents=True, exist_ok=True)
json.dump(out, open(p / "alignment_calibration.json", "w"), indent=1, default=float)
