"""Bending intervention: does an information-preserving isometric bend damage affine readout of the galaxy labels?

docs/superpowers/specs/2026-10-19-bending-intervention-design.md, from the handoff
docs/superpowers/notes/2026-10-19-bending-intervention-handoff.md (binding; section numbers below are the handoff's).
On the L2-normalised ViT-B embeddings: a frozen 80/20 development / held-out split of the rows with both mag_r and
photo_z, mu and three principal directions v_j from the development rows, doses beta in {0, 0.5, 1, 2} (kappa_j =
beta / sigma_j), the bend T of geometry/bending.py, exact OLS (SVD least squares, minimum norm) and inner-CV ridge.
Known targets s_j on the finite pool (the exact affine floor, section 6); paired held-out loss differences of the real
labels with Bonferroni bounds over the six primary contrasts (sections 7, 10); learning curves (section 9); the section 8
controls on the data before any label outcome; geometry diagnostics at the 512 sealed anchors (section 11); the
section 12 calibration. Exploratory; the readings are fixed in the code before the run.
"""

import argparse
import csv
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from curvyprobes.geometry import bending as bd


SEED = 20261020
LABELS = ("mag_r", "photo_z")
BETAS = (0.0, 0.5, 1.0, 2.0)
PRIMARY_BETA = 1.0
N_DIR = 3
DEV_FRACTION = 0.8
FAMILY = 6  # the primary contrasts: 3 directions x 2 labels at beta = 1
ALPHA_FWER = 0.05
PRACTICAL = 0.01  # of the development OLS MSE at beta = 0, per label (section 10)
NEAR_TIE = 1e-3  # relative eigen-gap below which a direction is flagged as a near tie
LC_FRACTIONS = (0.5, 0.75)
CAL_NODES = 800
CAL_KAPPAS = (0.0, 0.5, 1.0, 2.0)
CAL_WANT = {0.5: 0.0000329886493, 1.0: 0.000343399472, 2.0: 0.002036990718}  # the handoff's quadrature (section 12)
OFFSETS = {"split": 0, "ridge_cv": 1, "fwl": 2, "rotation": 3, "bootstrap": 4, "curve": 5}
GEO_TOL = {"inverse": 1e-12, "metric": 1e-10, "composition": 1e-8, "energy": 1e-8, "unit": 1e-12, "mismatch": 1e-6}
SHRINK = 0.75  # harm "shrinks with n" when full < SHRINK x half (constant floor: ratio 1; pure 1/n estimation: 0.5)
NUM_TOL = 1e3  # prediction controls: NUM_TOL * eps * cond(design) * std(target); floors: its square * var(target)
POSITIVE = 100.0  # a known-target floor is positive above POSITIVE x the floor tolerance
READOUTS = ("ols", "ridge_cv")


@dataclass
class Settings:
    n_boot: int = 20_000
    boot_chunk: int = 250
    lc_draws: int = 3
    fwl_rows: int = 5_000
    ridge_folds: int = 5
    seed: int = SEED


def sha_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def ridge_grid() -> Tuple[float, ...]:
    """The grid linear_floor.ridge_cv chooses alpha from."""
    from curvyprobes.experiments.linear_floor import RIDGE_GRID

    return tuple(RIDGE_GRID)


def num_tol(cond: float) -> float:
    return NUM_TOL * float(np.finfo(np.float64).eps) * max(float(cond), 1.0)


# --- solvers ---------------------------------------------------------------------------------------------------------


def ols_fit(Z: np.ndarray, Y: np.ndarray) -> Dict[str, Any]:
    """Exact OLS with intercept: SVD least squares on [Z, 1] (minimum norm), rcond = max(n, p) eps relative to the
    largest singular value; Y is (n,) or (n, k). The diagnostics name the numerical rank and the dropped directions."""
    A = np.column_stack([np.asarray(Z, dtype=np.float64), np.ones(Z.shape[0])])
    rcond = max(A.shape) * float(np.finfo(np.float64).eps)
    coef, _, rank, sv = np.linalg.lstsq(A, Y, rcond=rcond)
    kept = sv[sv > rcond * sv[0]]
    return {
        "coef": coef,
        "rank": int(rank),
        "n_cols": int(A.shape[1]),
        "n_dropped": int(A.shape[1] - rank),
        "sv_max": float(sv[0]),
        "sv_min_kept": float(kept[-1]),
        "cond": float(sv[0] / kept[-1]),
        "rcond": rcond,
    }


def ols_predict(fit: Dict[str, Any], Z: np.ndarray) -> np.ndarray:
    return np.asarray(np.asarray(Z, dtype=np.float64) @ fit["coef"][:-1] + fit["coef"][-1], dtype=np.float64)


def diagnostics(fit: Dict[str, Any]) -> Dict[str, Any]:
    return {k: fit[k] for k in ("rank", "n_cols", "n_dropped", "sv_max", "sv_min_kept", "cond", "rcond")}


def fwl_predict(Xc_fit: np.ndarray, Y: np.ndarray, Xc_eval: np.ndarray, v: np.ndarray, kappa: float) -> np.ndarray:
    """The same OLS by Frisch-Waugh-Lovell (section 13): the nuisance block N = [1, V_perp^T (x - mu)] factorised once,
    the two changed columns [a(s), b(s)] and Y residualised against it, the two-column least squares, then the nuisance
    coefficients; predictions at Xc_eval. Same rcond rule as ols_fit."""
    D = v.size
    Q, _ = np.linalg.qr(np.column_stack([v, np.eye(D)]))
    Vp = Q[:, 1:D]

    def blocks(Xc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p = bd.profile(Xc @ v, kappa)
        return np.column_stack([np.ones(Xc.shape[0]), Xc @ Vp]), np.column_stack([p["a"], p["b"]])

    N, C = blocks(Xc_fit)
    rcond = max(N.shape[0], N.shape[1] + 2) * float(np.finfo(np.float64).eps)
    U, sv, _ = np.linalg.svd(N, full_matrices=False)
    U = U[:, sv > rcond * sv[0]]
    gamma = np.linalg.lstsq(C - U @ (U.T @ C), Y - U @ (U.T @ Y), rcond=rcond)[0]
    beta = np.linalg.lstsq(N, Y - C @ gamma, rcond=rcond)[0]
    Ne, Ce = blocks(Xc_eval)
    return np.asarray(Ne @ beta + Ce @ gamma, dtype=np.float64)


def ridge_fit(Z: np.ndarray, y: np.ndarray, seed: int, folds: int) -> Dict[str, Any]:
    """Inner-CV ridge on development rows only (linear_floor.ridge_cv: RIDGE_GRID, seeded KFold)."""
    from curvyprobes.experiments.linear_floor import RIDGE_GRID, ridge_cv

    return ridge_cv(Z, y, RIDGE_GRID, folds, seed)


def ridge_predict(fit: Dict[str, Any], Z: np.ndarray) -> np.ndarray:
    return np.asarray(np.asarray(Z, dtype=np.float64) @ fit["w"] + fit["b"], dtype=np.float64)


def haar(p: int, seed: int) -> np.ndarray:
    Q, R = np.linalg.qr(np.random.default_rng(seed).standard_normal((p, p)))
    return Q * np.sign(np.diag(R))[None, :]


# --- freeze (section 5) ----------------------------------------------------------------------------------------------


def freeze(X: np.ndarray, Y: Dict[str, np.ndarray], st: Settings) -> Dict[str, Any]:
    """The cohort (finite features and both labels), the seeded 80/20 split, mu, v_1..v_3 (eigh of the development
    covariance, ddof 0; the largest-|component| entry positive), sigma_j (ddof 0), the eigen-gaps and near ties, the
    kappas, and the practical thresholds (PRACTICAL x the development in-sample OLS MSE at beta = 0, per label)."""
    finite = np.isfinite(X).all(axis=1)
    for lab in LABELS:
        finite &= np.isfinite(Y[lab])
    cohort = np.flatnonzero(finite)
    perm = np.random.default_rng(st.seed + OFFSETS["split"]).permutation(cohort.size)
    n_dev = int(round(DEV_FRACTION * cohort.size))
    dev, test = np.sort(cohort[perm[:n_dev]]), np.sort(cohort[perm[n_dev:]])
    Xd = X[dev]
    mu = Xd.mean(axis=0)
    lam, U = np.linalg.eigh((Xd - mu).T @ (Xd - mu) / dev.size)
    order = np.argsort(lam)[::-1]
    lam, U = lam[order], U[:, order]
    V = U[:, :N_DIR].T.copy()
    for j in range(N_DIR):
        if V[j, np.argmax(np.abs(V[j]))] < 0:
            V[j] = -V[j]
    sigma = ((Xd - mu) @ V.T).std(axis=0)
    gaps = (lam[:N_DIR] - lam[1 : N_DIR + 1]) / lam[:N_DIR]
    base = ols_fit(Xd - mu, np.column_stack([Y[lab][dev] for lab in LABELS]))
    res = np.column_stack([Y[lab][dev] for lab in LABELS]) - ols_predict(base, Xd - mu)
    dev_mse = (res**2).mean(axis=0)
    return {
        "n_rows": int(X.shape[0]),
        "n_cohort": int(cohort.size),
        "excluded": {lab: int((~np.isfinite(Y[lab])).sum()) for lab in LABELS},
        "excluded_nonfinite_features": int((~np.isfinite(X).all(axis=1)).sum()),
        "dev": dev,
        "test": test,
        "n_dev": int(dev.size),
        "n_test": int(test.size),
        "mu": mu,
        "V": V,
        "sigma": sigma,
        "eigvals": lam[: N_DIR + 1],
        "gaps": gaps,
        "near_tie": [bool(g < NEAR_TIE) for g in gaps],
        "kappa": {f"{j}_{beta}": float(beta / sigma[j]) for j in range(N_DIR) for beta in BETAS},
        "betas": list(BETAS),
        "dev_label_var": {lab: float(Y[lab][dev].var()) for lab in LABELS},
        "dev_ols_mse": {lab: float(dev_mse[i]) for i, lab in enumerate(LABELS)},
        "practical": {lab: float(PRACTICAL * dev_mse[i]) for i, lab in enumerate(LABELS)},
        "settings": asdict(st),
        "ridge_grid": list(ridge_grid()),
        "ridge_folds": st.ridge_folds,
        "rcond_rule": "max(n, p) * eps relative to the largest singular value; minimum-norm solution",
        "grouping": "one row = one galaxy, treated as independent (no identifier, position or acquisition field)",
        "tolerances": {"geometry": GEO_TOL, "num_tol_factor": NUM_TOL, "positive_factor": POSITIVE},
        "split_sha256": sha_arrays(dev, test),
    }


def frozen_sha(fz: Dict[str, Any]) -> str:
    scal = {k: v for k, v in fz.items() if not isinstance(v, np.ndarray)}
    return sha_arrays(
        fz["dev"],
        fz["test"],
        fz["mu"],
        fz["V"],
        fz["sigma"],
        np.frombuffer(json.dumps(scal, sort_keys=True, default=float).encode(), dtype=np.uint8),
    )


def kappa_of(fz: Dict[str, Any], j: int, beta: float) -> float:
    return float(beta / fz["sigma"][j])


def design(X: np.ndarray, fz: Dict[str, Any], j: int, beta: float) -> np.ndarray:
    return bd.bend(X, fz["mu"], fz["V"][j], kappa_of(fz, j, beta))


# --- calibration (section 12) ----------------------------------------------------------------------------------------


def calibration() -> Dict[str, Any]:
    """The 1-D arc: t ~ U[-1, 1] by 800-node Gauss-Legendre, the representation bend((t), 0, e_1, kappa) = (a(t), b(t)),
    the floor of the target t over span{1, a, b} and equation (12); the untouched-coordinate null on a 200 x 200 product
    rule, the representation (a(t), u, b(t)) with targets u (floor 0) and t (the 1-D floor)."""
    t, w = np.polynomial.legendre.leggauss(CAL_NODES)
    w = w / 2.0
    rows = []
    for k in CAL_KAPPAS:
        Z = bd.bend(t[:, None], np.zeros(1), np.ones(1), k)
        A = np.column_stack([np.ones_like(t), Z])
        sw = np.sqrt(w)
        coef = np.linalg.lstsq(A * sw[:, None], t * sw, rcond=None)[0]
        G = float(w @ (t - A @ coef) ** 2)
        a = Z[:, 0]
        eq12 = float(w @ t**2 - (w @ (t * a)) ** 2 / (w @ a**2))
        rows.append({"kappa": k, "G": G, "eq12": eq12, "want": CAL_WANT.get(k, 0.0)})
    t2, w2 = np.polynomial.legendre.leggauss(200)
    T, Uu = np.meshgrid(t2, t2, indexing="ij")
    W = np.outer(w2, w2).ravel() / 4.0
    P = np.column_stack([T.ravel(), Uu.ravel()])
    null = []
    for k in CAL_KAPPAS[1:]:
        A = np.column_stack([np.ones(P.shape[0]), bd.bend(P, np.zeros(2), np.array([1.0, 0.0]), k)])
        sw = np.sqrt(W)
        out = {}
        for name, target in (("u", P[:, 1]), ("t", P[:, 0])):
            coef = np.linalg.lstsq(A * sw[:, None], target * sw, rcond=None)[0]
            out[name] = float(W @ (target - A @ coef) ** 2)
        null.append({"kappa": k, "floor_u": out["u"], "floor_t": out["t"]})
    ok = all(abs(r["G"] - r["want"]) <= 1e-9 * max(r["want"], 1e-12) + 1e-14 for r in rows) and all(
        r["floor_u"] < 1e-20 for r in null
    )
    return {"arc": rows, "null": null, "ok": bool(ok)}


# --- on-data controls (section 8) -----------------------------------------------------------------------------------


def controls(
    X: np.ndarray,
    Y: Dict[str, np.ndarray],
    fz: Dict[str, Any],
    geo: Dict[str, np.ndarray],
    st: Settings,
    cache: Optional[Dict[Tuple[int, float], Dict[str, np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Every section 8 control on the frozen cohort, before any label outcome; each against its frozen tolerance.
    Label values enter only as regression targets whose predictions are compared (no held-out loss is computed).
    ``cache`` (if given) receives the per-anchor bent curvature energy and metric discrepancy of every positive dose."""
    from curvyprobes.geometry.decoder import geometry_from_arrays

    dev, test, mu = fz["dev"], fz["test"], fz["mu"]
    cohort = np.sort(np.concatenate([dev, test]))
    Yd = np.column_stack([Y[lab][dev] for lab in LABELS])
    ystd = Yd.std(axis=0)
    out: Dict[str, Any] = {}
    cache = {} if cache is None else cache
    # zero dose: OLS on (x - mu, 0) reproduces OLS on x
    direct = ols_fit(X[dev], Yd)
    zero = ols_fit(design(X[dev], fz, 0, 0.0), Yd)
    tol = num_tol(max(direct["cond"], zero["cond"])) * ystd
    diff = np.abs(ols_predict(direct, X[test]) - ols_predict(zero, design(X[test], fz, 0, 0.0))).max(axis=0)
    out["zero_dose"] = {"max_abs_diff": diff.tolist(), "tol": tol.tolist(), "ok": bool((diff <= tol).all())}
    inv, rescue, rot, fwl, null = [], [], [], [], []
    for j in range(N_DIR):
        for beta in BETAS[1:]:
            k = kappa_of(fz, j, beta)
            Zc = bd.bend(X[cohort], mu, fz["V"][j], k)
            back = bd.unbend(Zc, mu, fz["V"][j], k)
            inv.append(float(np.abs(back - X[cohort]).max()))
            # the inverse-aware readout: p0(T^-1(T(x))) = p0(x)
            got = ols_predict(zero, design(bd.unbend(design(X[test], fz, j, beta), mu, fz["V"][j], k), fz, 0, 0.0))
            want = ols_predict(zero, design(X[test], fz, 0, 0.0))
            d = np.abs(got - want).max(axis=0)
            t_ = num_tol(zero["cond"]) * ystd
            rescue.append(
                {"j": j, "beta": beta, "max_abs_diff": d.tolist(), "tol": t_.tolist(), "ok": bool((d <= t_).all())}
            )
            # the orthogonal target u = v_{(j+1) mod 3} on the same bent representation, finite pool
            u = (j + 1) % N_DIR
            su = (X[cohort] - mu) @ fz["V"][u]
            f = ols_fit(Zc, su)
            fl = float(np.mean((su - ols_predict(f, Zc)) ** 2))
            t_f = num_tol(f["cond"]) ** 2 * float(su.var())
            null.append({"j": j, "beta": beta, "u": u, "floor": fl, "tol": t_f, "ok": bool(fl <= t_f)})
            del Zc, back
            if beta == PRIMARY_BETA:
                Zd, Zt = design(X[dev], fz, j, beta), design(X[test], fz, j, beta)
                R = haar(Zd.shape[1], st.seed + OFFSETS["rotation"] + j)
                fa, fb = ols_fit(Zd, Yd), ols_fit(Zd @ R.T, Yd)
                d = np.abs(ols_predict(fa, Zt) - ols_predict(fb, Zt @ R.T)).max(axis=0)
                t_ = num_tol(max(fa["cond"], fb["cond"])) * ystd
                rot.append({"j": j, "max_abs_diff": d.tolist(), "tol": t_.tolist(), "ok": bool((d <= t_).all())})
                sub = np.sort(
                    np.random.default_rng(st.seed + OFFSETS["fwl"] + j).choice(
                        dev, min(st.fwl_rows, dev.size), replace=False
                    )
                )
                Ysub = np.column_stack([Y[lab][sub] for lab in LABELS])
                fs = ols_fit(design(X[sub], fz, j, beta), Ysub)
                d = np.abs(ols_predict(fs, Zt) - fwl_predict(X[sub] - mu, Ysub, X[test] - mu, fz["V"][j], k)).max(
                    axis=0
                )
                t_ = num_tol(fs["cond"]) * Ysub.std(axis=0)
                fwl.append({"j": j, "max_abs_diff": d.tolist(), "tol": t_.tolist(), "ok": bool((d <= t_).all())})
    out["inverse"] = {"max_abs": max(inv), "tol": GEO_TOL["inverse"], "ok": bool(max(inv) <= GEO_TOL["inverse"])}
    out["rescue"] = rescue
    out["orthogonal_target"] = null
    out["rotation"] = rot
    out["fwl"] = fwl
    # zero dose: the known target's finite-pool floor and its mismatch H - K_0 vanish (no labels involved)
    from curvyprobes.geometry.algebra import metric_norms

    zero_rows = []
    for j in range(N_DIR):
        Z0 = design(X[cohort], fz, j, 0.0)
        sj = (X[cohort] - mu) @ fz["V"][j]
        f = ols_fit(Z0, sj)
        fl = float(np.mean((sj - ols_predict(f, Z0)) ** 2))
        t_f = num_tol(f["cond"]) ** 2 * float(sj.var())
        H = np.einsum("baij,a->bij", geo["II"], fz["V"][j])
        hn = float(metric_norms(H, geo["ginv"])["fro"].max())
        mis = float(
            metric_norms(H - np.einsum("baij,a->bij", geo["II"], f["coef"][: X.shape[1]]), geo["ginv"])["fro"].max()
        )
        zero_rows.append(
            {
                "j": j,
                "floor": fl,
                "floor_tol": t_f,
                "mismatch_rel": mis / max(hn, 1e-300),
                "ok": bool(fl <= t_f and mis <= GEO_TOL["mismatch"] * max(hn, 1e-300)),
            }
        )
        del Z0
    out["zero_dose_known_target"] = zero_rows
    # geometry at the anchors: DT^T DT = I (in chunks), the pulled-back metric, equations (4) and (5); the per-anchor
    # bent energy and metric discrepancy are kept for geometry_rows
    g0 = geo
    e0 = bd.ii_energy(g0["II"], g0["ginv"])
    e0max = max(float(e0.max()), 1e-300)
    geo_rows = []
    for j in range(N_DIR):
        v = fz["V"][j]
        for beta in BETAS[1:]:
            k = kappa_of(fz, j, beta)
            unit = 0.0
            for c in range(0, g0["image"].shape[0], 32):
                DT = bd.jacobian(g0["image"][c : c + 32], mu, v, k)
                unit = max(unit, float(np.abs(DT.transpose(0, 2, 1) @ DT - np.eye(DT.shape[2])[None]).max()))
                del DT
            gk = geometry_from_arrays(**bd.compose_geometry(g0["J"], g0["Hess"], g0["image"], mu, v, k))
            met_a = np.abs(gk["g"] - g0["g"]).reshape(gk["g"].shape[0], -1).max(axis=1)
            met = float(met_a.max() / np.abs(g0["g"]).max())
            form = bd.ii_formula(g0["II"], g0["J"], g0["image"], mu, v, k)
            comp = float(np.abs(gk["II"] - form).max() / np.abs(gk["II"]).max())
            del form
            ek = bd.ii_energy(gk["II"], gk["ginv"])
            del gk
            e_form = bd.added_energy(g0["J"], g0["image"], g0["ginv"], mu, v, k)
            en = float(np.abs(ek - e0 - e_form).max() / e0max)
            cache[(j, beta)] = {"energy_bent": ek, "metric_discrepancy": met_a}
            geo_rows.append(
                {
                    "j": j,
                    "beta": beta,
                    "DTtDT_minus_I": unit,
                    "metric_rel": met,
                    "composition_rel": comp,
                    "energy_rel": en,
                    "ok": bool(
                        unit <= GEO_TOL["unit"]
                        and met <= GEO_TOL["metric"]
                        and comp <= GEO_TOL["composition"]
                        and en <= GEO_TOL["energy"]
                    ),
                }
            )
    out["geometry"] = geo_rows
    flat = [out["zero_dose"]["ok"], out["inverse"]["ok"]] + [
        r["ok"]
        for key in ("rescue", "orthogonal_target", "rotation", "fwl", "zero_dose_known_target", "geometry")
        for r in out[key]
    ]
    out["ok"] = bool(all(flat))
    return out


# --- known targets (section 6) ---------------------------------------------------------------------------------------


def known_targets(X: np.ndarray, fz: Dict[str, Any], st: Settings) -> List[Dict[str, Any]]:
    """Per direction j and dose: the finite-pool OLS floor of s_j = v_j.(x - mu) over all cohort rows (no interval),
    its held-out MSE (fit on development rows), the inverse-rescue MSE, the null target's floor, solver diagnostics,
    and the pool-optimal coefficients (for the mismatch diagnostics)."""
    dev, test, mu = fz["dev"], fz["test"], fz["mu"]
    cohort = np.sort(np.concatenate([dev, test]))
    S_all = (X - mu) @ fz["V"].T
    base = ols_fit(design(X[dev], fz, 0, 0.0), S_all[dev])
    rows = []
    for j in range(N_DIR):
        u = (j + 1) % N_DIR
        for beta in BETAS:
            k = kappa_of(fz, j, beta)
            Zc = design(X[cohort], fz, j, beta)
            pool = ols_fit(Zc, S_all[cohort][:, [j, u]])
            r = S_all[cohort][:, [j, u]] - ols_predict(pool, Zc)
            fl = (r**2).mean(axis=0)
            held = ols_fit(design(X[dev], fz, j, beta), S_all[dev][:, j])
            hmse = float(np.mean((S_all[test][:, j] - ols_predict(held, design(X[test], fz, j, beta))) ** 2))
            back = bd.unbend(design(X[test], fz, j, beta), mu, fz["V"][j], k)
            rescue = float(np.mean((S_all[test][:, j] - ols_predict(base, design(back, fz, 0, 0.0))[:, j]) ** 2))
            var_s = float(S_all[cohort][:, j].var())
            tol = num_tol(pool["cond"]) ** 2 * var_s
            rows.append(
                {
                    "direction": j + 1,
                    "beta": beta,
                    "kappa": k,
                    "n_cohort": int(cohort.size),
                    "var_s": var_s,
                    "pool_floor": float(fl[0]),
                    "pool_floor_rel": float(fl[0] / var_s),
                    "null_target": u + 1,
                    "null_floor": float(fl[1]),
                    "heldout_mse": hmse,
                    "rescue_mse": rescue,
                    "floor_tol": tol,
                    "positive": bool(beta > 0 and fl[0] > POSITIVE * tol),
                    **diagnostics(pool),
                    "w_pool": pool["coef"][:-1, 0],
                }
            )
    return rows


# --- the real labels (sections 7, 9) --------------------------------------------------------------------------------


def label_losses(
    X: np.ndarray,
    Y: Dict[str, np.ndarray],
    fz: Dict[str, Any],
    st: Settings,
    dev: Optional[np.ndarray] = None,
    betas: Tuple[float, ...] = BETAS,
    readouts: Tuple[str, ...] = READOUTS,
) -> Dict[str, Any]:
    """Held-out squared losses on fz's test rows of every condition (j, beta) and readout, fitted on ``dev`` (the
    development rows unless a learning-curve subsample is given): {(readout, j, beta, label): (n_test,)}, the baseline
    under (readout, -1, 0.0, label); with each fit's diagnostics, ridge alphas and the OLS coefficients."""
    dev = fz["dev"] if dev is None else dev
    test = fz["test"]
    Yd = np.column_stack([Y[lab][dev] for lab in LABELS])
    Yt = np.column_stack([Y[lab][test] for lab in LABELS])
    conds = [(-1, 0.0)] + [(j, b) for j in range(N_DIR) for b in betas if b > 0]
    loss: Dict[Tuple[str, int, float, str], np.ndarray] = {}
    info: Dict[str, Any] = {}
    for j, beta in conds:
        jj = max(j, 0)
        Zd, Zt = design(X[dev], fz, jj, beta), design(X[test], fz, jj, beta)
        f = ols_fit(Zd, Yd)
        P = ols_predict(f, Zt)
        info[f"ols_{j}_{beta}"] = {**diagnostics(f), "w": f["coef"][:-1]}
        for i, lab in enumerate(LABELS):
            loss[("ols", j, beta, lab)] = (Yt[:, i] - P[:, i]) ** 2
        if "ridge_cv" in readouts:
            for i, lab in enumerate(LABELS):
                rf = ridge_fit(Zd, Yd[:, i], st.seed + OFFSETS["ridge_cv"], st.ridge_folds)
                loss[("ridge_cv", j, beta, lab)] = (Yt[:, i] - ridge_predict(rf, Zt)) ** 2
                info[f"ridge_cv_{j}_{beta}_{lab}"] = {"alpha": rf["alpha"]}
    return {"loss": loss, "info": info}


def contrasts(loss: Dict[Tuple[str, int, float, str], np.ndarray]) -> Dict[Tuple[str, int, float, str], np.ndarray]:
    """The paired per-galaxy differences (equation 8): bent minus baseline, same readout and label."""
    return {key: l - loss[(key[0], -1, 0.0, key[3])] for key, l in loss.items() if key[1] >= 0}


def bootstrap(diffs: Dict[Any, np.ndarray], st: Settings) -> Dict[Any, np.ndarray]:
    """(n_boot,) bootstrap means of every paired difference, all conditions resampled together (the same held-out rows
    in every replicate; fits fixed); each replicate's row counts times the differences, in chunks of boot_chunk."""
    keys = list(diffs)
    M = np.column_stack([diffs[k] for k in keys])
    n = M.shape[0]
    rng = np.random.default_rng(st.seed + OFFSETS["bootstrap"])
    draws = np.empty((st.n_boot, len(keys)))
    for a in range(0, st.n_boot, st.boot_chunk):
        m = min(st.boot_chunk, st.n_boot - a)
        idx = rng.integers(0, n, size=(m, n))
        counts = np.bincount((idx + n * np.arange(m)[:, None]).ravel(), minlength=m * n).reshape(m, n)
        draws[a : a + m] = counts @ M / n
    return {k: draws[:, i] for i, k in enumerate(keys)}


def learning_curves(X: np.ndarray, Y: Dict[str, np.ndarray], fz: Dict[str, Any], st: Settings) -> List[Dict[str, Any]]:
    """Section 9: nested development subsamples (1/2 and 3/4, lc_draws seeded draws; nested within a draw), the six
    primary contrasts only, OLS and inner-CV ridge refitted on each subsample, evaluated on the same held-out rows."""
    rows = []
    dev = fz["dev"]
    for draw in range(st.lc_draws):
        perm = np.random.default_rng(st.seed + OFFSETS["curve"] + draw).permutation(dev.size)
        for frac in LC_FRACTIONS:
            sub = np.sort(dev[perm[: int(round(frac * dev.size))]])
            ll = label_losses(X, Y, fz, st, dev=sub, betas=(0.0, PRIMARY_BETA))
            for key, d in contrasts(ll["loss"]).items():
                rows.append(
                    {
                        "fraction": frac,
                        "draw": draw,
                        "readout": key[0],
                        "direction": key[1] + 1,
                        "beta": key[2],
                        "label": key[3],
                        "n_dev": int(sub.size),
                        "diff": float(d.mean()),
                        "ridge_alpha": ll["info"]
                        .get(f"ridge_cv_{key[1]}_{key[2]}_{key[3]}", {})
                        .get("alpha", float("nan")),
                        "baseline_ridge_alpha": ll["info"]
                        .get(f"ridge_cv_-1_0.0_{key[3]}", {})
                        .get("alpha", float("nan")),
                    }
                )
    return rows


# --- geometry diagnostics (section 11) ------------------------------------------------------------------------------


def geometry_rows(
    geo: Dict[str, np.ndarray],
    fz: Dict[str, Any],
    kt: List[Dict[str, Any]],
    info: Dict[str, Any],
    anchors: np.ndarray,
    cache: Dict[Tuple[int, float], Dict[str, np.ndarray]],
) -> List[Dict[str, Any]]:
    """Per anchor, direction and dose: the curvature energy before and after (measured in controls), the added energy
    (5), the metric discrepancy, the turning angle arctan(kappa s); the known target's mismatch ||H - K_kappa||_g with
    H = <v_j, II_0> and K_kappa = <w_pool, II_kappa>; per label the probe-curvature change ||K_0 - K_kappa||_g (11).
    II_kappa is equation (4), which the controls matched to the composed derivatives within their tolerance."""
    from curvyprobes.geometry.algebra import metric_norms

    mu = fz["mu"]
    e0 = bd.ii_energy(geo["II"], geo["ginv"])
    w0 = info["ols_-1_0.0"]["w"]  # (D + 1, 2): the baseline's last weight multiplies the zero column
    K0 = np.einsum("baij,ak->bkij", geo["II"], w0[:-1])
    rows = []
    for j in range(N_DIR):
        v = fz["V"][j]
        H = np.einsum("baij,a->bij", geo["II"], v)
        s = (geo["image"] - mu) @ v
        for beta in BETAS:
            k = kappa_of(fz, j, beta)
            IIk = bd.ii_formula(geo["II"], geo["J"], geo["image"], mu, v, k)
            ek = cache[(j, beta)]["energy_bent"] if beta > 0 else e0
            met = cache[(j, beta)]["metric_discrepancy"] if beta > 0 else np.zeros(len(anchors))
            add = bd.added_energy(geo["J"], geo["image"], geo["ginv"], mu, v, k)
            wk = next(r["w_pool"] for r in kt if r["direction"] == j + 1 and r["beta"] == beta)
            mis = metric_norms(H - np.einsum("baij,a->bij", IIk, wk), geo["ginv"])["fro"]
            Kk = np.einsum("baij,ak->bkij", IIk, info[f"ols_{j}_{beta}" if beta > 0 else "ols_-1_0.0"]["w"])
            del IIk
            dk = {lab: metric_norms(K0[:, i] - Kk[:, i], geo["ginv"])["fro"] for i, lab in enumerate(LABELS)}
            for a_ in range(len(anchors)):
                rows.append(
                    {
                        "anchor": int(anchors[a_]),
                        "direction": j + 1,
                        "beta": beta,
                        "energy_original": float(e0[a_]),
                        "energy_bent": float(ek[a_]),
                        "energy_added_formula": float(add[a_]),
                        "metric_discrepancy": float(met[a_]),
                        "turning_angle": float(np.arctan(k * s[a_])),
                        "known_target_mismatch": float(mis[a_]),
                        **{f"K_change_{lab}": float(dk[lab][a_]) for lab in LABELS},
                    }
                )
    return rows


# --- readings (section 10) -------------------------------------------------------------------------------------------


def contrast_reading(
    lo_bonf: float, hi_bonf: float, diff: float, ridge_diff: float, curve: Sequence[float], practical: float
) -> str:
    """One primary contrast (OLS at beta = 1; curve = the OLS mean differences at 1/2 and 3/4 of the development rows):
    "improves" (Bonferroni upper bound below 0); with the Bonferroni lower bound above 0: "small (detectable)" if the
    difference is below the practical reference size, "harm disappears with tuning or sample size" if the inner-CV
    ridge difference is below it or the difference shrinks with n (half > 3/4 > full and full < SHRINK x half), else
    "harm survives"; otherwise "small or uncertain"."""
    if hi_bonf < 0:
        return "improves"
    if lo_bonf > 0:
        if diff < practical:
            return "small (detectable)"
        half, three = curve
        if ridge_diff < practical or (half > three > diff and diff < SHRINK * half):
            return "harm disappears with tuning or sample size"
        return "harm survives"
    return "small or uncertain"


def overall_rows(kt_positive: Dict[int, bool], readings: Dict[Tuple[int, str], str]) -> List[int]:
    """The rows of the section 10 decision table that apply (1-5; row 6 is the controls' stop). Row 1 pairs a harm with
    a positive known-target floor in the same direction."""
    r = list(readings.values())
    out = []
    if any(v == "harm survives" and kt_positive.get(d, False) for (d, _), v in readings.items()):
        out.append(1)
    if any(kt_positive.values()) and all(v in ("small or uncertain", "small (detectable)") for v in r):
        out.append(2)
    if "improves" in r:
        out.append(3)
    if "harm disappears with tuning or sample size" in r:
        out.append(4)
    if not all(kt_positive.values()):
        out.append(5)
    return out


# --- the run ---------------------------------------------------------------------------------------------------------


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def run(
    X: np.ndarray,
    Y: Dict[str, np.ndarray],
    geo: Dict[str, np.ndarray],
    anchors: np.ndarray,
    out: Path,
    st: Settings,
    provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The whole experiment in the section 13 order; writes frozen_config.{json,npz}, controls.json, the three CSVs and
    bending.json under ``out``; SystemExit before any label outcome if the calibration or a control fails."""
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    cal = calibration()
    print(f"[bending] calibration ok={cal['ok']}", flush=True)
    if not cal["ok"]:
        (out / "calibration.json").write_text(json.dumps(jsonable(cal), indent=1) + "\n")
        raise SystemExit("calibration failed (section 12): the bend does not reproduce the closed form")
    fz = freeze(X, Y, st)
    fsha = frozen_sha(fz)
    np.savez(out / "frozen_config.npz", dev=fz["dev"], test=fz["test"], mu=fz["mu"], V=fz["V"], sigma=fz["sigma"])
    (out / "frozen_config.json").write_text(
        json.dumps(
            jsonable({**{k: v for k, v in fz.items() if k not in ("dev", "test")}, "frozen_sha256": fsha}), indent=1
        )
        + "\n"
    )
    print(
        f"[bending] frozen: cohort {fz['n_cohort']} dev {fz['dev'].size} test {fz['test'].size} sha {fsha[:12]} "
        f"({time.monotonic() - t0:.0f}s)",
        flush=True,
    )
    cache: Dict[Tuple[int, float], Dict[str, np.ndarray]] = {}
    ctl = controls(X, Y, fz, geo, st, cache)
    (out / "controls.json").write_text(json.dumps(jsonable(ctl), indent=1) + "\n")
    print(f"[bending] on-data controls ok={ctl['ok']} ({time.monotonic() - t0:.0f}s)", flush=True)
    if not ctl["ok"]:
        raise SystemExit("an on-data section 8 control exceeded its frozen tolerance: see controls.json")
    kt = known_targets(X, fz, st)
    print(f"[bending] known targets done ({time.monotonic() - t0:.0f}s)", flush=True)
    ll = label_losses(X, Y, fz, st)
    diffs = contrasts(ll["loss"])
    draws = bootstrap(diffs, st)
    q = ALPHA_FWER / FAMILY
    print(f"[bending] real labels and bootstrap done ({time.monotonic() - t0:.0f}s)", flush=True)
    curves = learning_curves(X, Y, fz, st)
    print(f"[bending] learning curves done ({time.monotonic() - t0:.0f}s)", flush=True)
    effects = []
    base_mse = {(r, lab): float(ll["loss"][(r, -1, 0.0, lab)].mean()) for r in READOUTS for lab in LABELS}
    for key, d in diffs.items():
        r, j, beta, lab = key
        dr = draws[key]
        primary = bool(r == "ols" and beta == PRIMARY_BETA)
        effects.append(
            {
                "readout": r,
                "direction": j + 1,
                "beta": beta,
                "label": lab,
                "primary": primary,
                "baseline_mse": base_mse[(r, lab)],
                "bent_mse": float(ll["loss"][key].mean()),
                "diff": float(d.mean()),
                "diff_rel_baseline": float(d.mean() / base_mse[(r, lab)]),
                "diff_rel_label_var": float(d.mean() / fz["dev_label_var"][lab]),
                "bonferroni_lower": float(np.quantile(dr, q)) if primary else float("nan"),
                "bonferroni_upper": float(np.quantile(dr, 1 - q)) if primary else float("nan"),
                "ci95_lo": float(np.quantile(dr, 0.025)),
                "ci95_hi": float(np.quantile(dr, 0.975)),
                "below_practical": bool(abs(d.mean()) < fz["practical"][lab]),
                "ridge_alpha": ll["info"].get(f"ridge_cv_{j}_{beta}_{lab}", {}).get("alpha", float("nan")),
                "baseline_ridge_alpha": ll["info"][f"ridge_cv_-1_0.0_{lab}"]["alpha"],
                "reading": "",
            }
        )
    readings: Dict[Tuple[int, str], str] = {}
    for e in effects:
        if not e["primary"]:
            continue
        rd = next(
            x["diff"]
            for x in effects
            if x["readout"] == "ridge_cv"
            and x["direction"] == e["direction"]
            and x["beta"] == PRIMARY_BETA
            and x["label"] == e["label"]
        )
        cm = [
            float(
                np.mean(
                    [
                        c["diff"]
                        for c in curves
                        if c["readout"] == "ols"
                        and c["direction"] == e["direction"]
                        and c["label"] == e["label"]
                        and c["fraction"] == f
                    ]
                )
            )
            for f in LC_FRACTIONS
        ]
        e["reading"] = contrast_reading(
            e["bonferroni_lower"], e["bonferroni_upper"], e["diff"], rd, cm, fz["practical"][e["label"]]
        )
        readings[(e["direction"], e["label"])] = e["reading"]
    kt_pos = {
        j + 1: any(r["positive"] for r in kt if r["direction"] == j + 1 and r["beta"] == PRIMARY_BETA)
        for j in range(N_DIR)
    }
    rows_applying = overall_rows(kt_pos, readings)
    geo_rows = geometry_rows(geo, fz, kt, ll["info"], anchors, cache)
    write_csv(out / "known_target_floor.csv", [{k: v for k, v in r.items() if k != "w_pool"} for r in kt])
    write_csv(out / "real_label_effects.csv", effects)
    write_csv(out / "learning_curves.csv", curves)
    write_csv(out / "geometry_checks.csv", geo_rows)
    rec = {
        "frozen_sha256": fsha,
        "split_sha256": fz["split_sha256"],
        "calibration": cal,
        "controls_ok": ctl["ok"],
        "known_target_positive": kt_pos,
        "readings": {f"{d}_{lab}": v for (d, lab), v in readings.items()},
        "decision_rows": rows_applying,
        "practical": fz["practical"],
        "wall_s": time.monotonic() - t0,
        "provenance": provenance or {},
        "ols_info": {
            k: {kk: vv for kk, vv in v.items() if kk != "w"} for k, v in ll["info"].items() if k.startswith("ols_")
        },
    }
    (out / "bending.json").write_text(json.dumps(jsonable(rec), indent=1) + "\n")
    for e in effects:
        if e["primary"]:
            print(
                f"[bending] {e['label']} v{e['direction']}: diff {e['diff']:+.3g} (rel {e['diff_rel_baseline']:+.3%}) "
                f"bonferroni lower {e['bonferroni_lower']:+.3g}: {e['reading']}",
                flush=True,
            )
    print(f"[bending] decision rows {rows_applying} ({rec['wall_s']:.0f}s)", flush=True)
    return rec


# --- the command -----------------------------------------------------------------------------------------------------


def load_both(
    a: argparse.Namespace,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, Dict[str, Any]]:
    """X, both labels, the sealed geometry's algebra and the anchors, through split_reliability.load_inputs once per
    label (every sha checked each time); SystemExit unless both loads give the same X."""
    from curvyprobes.experiments import split_reliability as sr

    X: Optional[np.ndarray] = None
    Y: Dict[str, np.ndarray] = {}
    geo: Dict[str, np.ndarray] = {}
    anchors = np.zeros(0, dtype=np.int64)
    prov: Dict[str, Any] = {}
    for lab in LABELS:
        inp, g = sr.load_inputs(argparse.Namespace(**{**vars(a), "label": lab}))
        if X is None:
            X, geo, anchors, prov = inp.X, g, inp.anchor_idx, dict(inp.provenance)
        elif not np.array_equal(X, inp.X):
            raise SystemExit("the two labels' loads gave different X")
        Y[lab] = inp.y
    assert X is not None
    return X, Y, geo, anchors, prov


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    from curvyprobes.config.schema import AnchorConfig, ProbeConfig
    from curvyprobes.experiments import split_reliability as sr
    from curvyprobes.experiments.curvature_capacity import COLUMN, LABEL_TABLE, PARQUET
    from curvyprobes.experiments.linear_floor import geometry_check
    from curvyprobes.probes.panels import knn_panel

    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--out", required=True, help="output directory (frozen config, controls, CSVs, bending.json)")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--reference", default=str(sr.REFERENCE), help="the committed stored d = 16 summaries")
    p.add_argument("--geometry", default=sr.GEOMETRY_D16)
    p.add_argument("--parquet-path", default=PARQUET)
    p.add_argument("--embedding-column", default=COLUMN)
    p.add_argument("--label-table", default=LABEL_TABLE)
    if prog is not None:
        p.prog = prog
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    X, Y, geo, anchors, prov = load_both(a)
    probe, anc = ProbeConfig(), AnchorConfig()
    panel = knn_panel(X, anchors, anc.k)
    ks = [kk for kk in anc.multiscale_ks if kk <= anc.k]
    Z_radii = (panel["log_knn_radius"], np.column_stack([np.log(panel["distances"][:, kk - 1]) for kk in ks]))
    checks: Dict[str, Any] = {}
    for lab in LABELS:
        full = sr.label_pass(X, Y[lab], anchors, panel, Z_radii, geo, 16, probe)
        ref = sr.load_reference(Path(a.reference), lab)
        checks[lab] = {
            "reference": sr.reference_check(sr.summaries(full, Z_radii[0], 2000), ref, lab),
            "geometry": geometry_check(geo, full["checks"]),
        }
    print(
        f"[bending] reference and geometry checks passed for {list(LABELS)} at {time.monotonic() - t0:.0f}s", flush=True
    )
    import subprocess

    from curvyprobes.experiments.curvature_capacity import LABEL_TABLE_SHA, PARQUET_SHA

    try:
        commit = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parents[3]), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except OSError, subprocess.CalledProcessError:
        commit = "unknown"
    prov = {
        **prov,
        "commit": commit,
        "parquet_sha256": PARQUET_SHA,
        "label_table_sha256": LABEL_TABLE_SHA,
        "geometry_sha256": sr.GEOMETRY_D16_SHA,
        "record_sha256": sr.RECORD_SHA,
        "threads": a.threads,
        "numpy": np.__version__,
        "checks": checks,
    }
    run(X, Y, geo, anchors, out, Settings(), provenance=prov)
    print("BENDING_DONE", flush=True)
