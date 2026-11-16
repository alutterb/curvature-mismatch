"""Probe-facing curvature columns (spec 5.4 probes/probe_facing.py): the five column functions of the probe-facing
runners, each kept separate (spec 5.2 principle 3): decoder_probe_facing (ppf), split_columns (pfs),
probe_facing_columns (fpf), fixture_split_columns (fpfs split_columns) and probe_facing_tensors (tf)."""

from typing import Any, Dict

import numpy as np

from curvyprobes.geometry.algebra import g_inner, metric_norms
from curvyprobes.stats import spearman_finite, spearman_masked


def decoder_probe_facing(geo: Dict[str, np.ndarray], w: np.ndarray, d: int) -> Dict[str, np.ndarray]:
    J, ginv, II, H, x = geo["J"], geo["ginv"], geo["II"], geo["H"], geo["image"]
    wT = np.einsum("bai,a->bi", J, w)
    w_N = w[None, :] - np.einsum("bai,bij,bj->ba", J, ginv, wT)
    b = np.einsum("baij,ba->bij", II, w_N)
    nm = metric_norms(b, ginv)
    u = x / np.linalg.norm(x, axis=1, keepdims=True)
    H_rad = np.einsum("ba,ba->b", H, u)
    H_tan = H - H_rad[:, None] * u
    return {
        "pf_curv_dec": nm["fro"],
        "pf_trace_dec": nm["tr"],
        "pf_trace_tan_dec": np.einsum("ba,ba->b", w_N, H_tan),
        "pf_trace_rad_dec": H_rad * np.einsum("ba,ba->b", w_N, u),
        "H_tan_norm_from_geo": np.linalg.norm(H_tan, axis=1),
        "H_rad_from_geo": H_rad,
        "w_N_norm": np.linalg.norm(w_N, axis=1),
    }


def split_columns(
    geo: Dict[str, np.ndarray], w: np.ndarray, b0: float, hess_y: np.ndarray, probe_emp: np.ndarray, d: int
) -> Dict[str, Dict[str, Any]]:
    J, ginv, g, II, H, x = geo["J"], geo["ginv"], geo["g"], geo["II"], geo["H"], geo["image"]
    xhat = x / np.linalg.norm(x, axis=1, keepdims=True)
    wT = np.einsum("bai,a->bi", J, w)
    w_N = w[None, :] - np.einsum("bai,bij,bj->ba", J, ginv, wT)
    II_rad = np.einsum("baij,ba->bij", II, xhat)  # <x_hat, II_ij>, expected -g_ij
    II_tan = II - np.einsum("ba,bij->baij", xhat, II_rad)
    pf_full = np.einsum("baij,ba->bij", II, w_N)
    pf_tan = np.einsum("baij,ba->bij", II_tan, w_N)
    w_rad = np.einsum("ba,ba->b", w_N, xhat)  # = w.x_hat (J^T x_hat = 0 on the sphere)
    pf_rad_tensor = w_rad[:, None, None] * II_rad
    H_rad = np.einsum("ba,ba->b", H, xhat)
    H_tan = H - H_rad[:, None] * xhat
    nf = metric_norms(pf_full, ginv)["fro"]
    nt = metric_norms(pf_tan, ginv)["fro"]
    nr = metric_norms(pf_rad_tensor, ginv)["fro"]
    ny = metric_norms(hess_y, ginv)["fro"]
    ne = metric_norms(probe_emp, ginv)["fro"]
    cross_full = g_inner(hess_y, pf_full, ginv)
    cross_tan = g_inner(hess_y, pf_tan, ginv)
    cols = {
        "H_tan_norm": np.linalg.norm(H_tan, axis=1),
        "pf_full": nf,
        "pf_tan": nt,
        "pf_rad": nr,
        "pf_trace_tan": np.einsum("ba,ba->b", w_N, H_tan),
        "hess_label": ny,
        "hess_mismatch_dec": metric_norms(hess_y - pf_full, ginv)["fro"],
        "hess_mismatch_emp": metric_norms(hess_y - probe_emp, ginv)["fro"],
        "probe_emp": ne,
        "align_cos_full": cross_full / np.maximum(ny * nf, 1e-300),
        "align_cos_tan": cross_tan / np.maximum(ny * nt, 1e-300),
        "cross_full": cross_full,
        "cross_tan": cross_tan,
    }
    checks = {
        "II_rad_vs_minus_g_max_rel": float(
            np.max(np.abs(II_rad + g) / np.maximum(np.abs(g).max(axis=(1, 2))[:, None, None], 1e-300))
        ),
        "JT_xhat_max": float(np.max(np.abs(np.einsum("bai,ba->bi", J, xhat)))),
        "H_rad_median": float(np.median(H_rad)),
        "w_N_fraction_median": float(np.median(np.linalg.norm(w_N, axis=1)) / np.linalg.norm(w)),
        "w_rad_median_abs": float(np.median(np.abs(w_rad))),
        "cos_dec_vs_emp_probe_median": float(
            np.nanmedian(g_inner(pf_full, probe_emp, ginv) / np.maximum(nf * ne, 1e-300))
        ),
        "cos_dec_tan_vs_emp_probe_median": float(
            np.nanmedian(g_inner(pf_tan, probe_emp, ginv) / np.maximum(nt * ne, 1e-300))
        ),
        "rank_dec_vs_emp_probe": spearman_finite(nf, ne),
        "rank_dec_tan_vs_emp_probe": spearman_finite(nt, ne),
        "rank_pf_full_vs_pf_tan": spearman_finite(nf, nt),
        "rank_pf_full_vs_pf_rad": spearman_finite(nf, nr),
    }
    return {"cols": cols, "checks": checks, "pf_full": pf_full}


def probe_facing_columns(
    geo: Dict[str, np.ndarray],
    w18: np.ndarray,
    b0: float,
    y_anchor: np.ndarray,
    x18_anchor: np.ndarray,
    lab: Dict[str, np.ndarray],
    r_k: np.ndarray,
    d: int,
) -> Dict[str, np.ndarray]:
    J, ginv, II, Gamma, H, x0 = geo["J"], geo["ginv"], geo["II"], geo["Gamma"], geo["H"], geo["x0"]
    b = J.shape[0]
    # probe: gradient and Hessian on M (chart coordinates)
    w_T_coef = np.einsum("bai,a->bi", J, w18)  # covector J^T w
    w_N = w18[None, :] - np.einsum("bai,bij,bj->ba", J, ginv, w_T_coef)  # P_N w
    hess_probe = np.einsum("baij,ba->bij", II, w_N)  # <w_N, II>
    # label: intrinsic Hessian = chart Hessian - Gamma . grad
    hess_label = lab["hess"] - np.einsum("bkij,bk->bij", Gamma, lab["grad"])
    delta = lab["grad"] - w_T_coef
    Delta = hess_label - hess_probe
    pf = metric_norms(hess_probe, ginv)
    mm = metric_norms(Delta, ginv)
    hl = metric_norms(hess_label, ginv)
    grad_mis2 = np.einsum("bi,bij,bj->b", delta, ginv, delta)
    grad_y2 = np.einsum("bi,bij,bj->b", lab["grad"], ginv, lab["grad"])
    H_rad = np.einsum("ba,ba->b", H, x0)
    H_tan = H - H_rad[:, None] * x0
    pf_trace_tan = np.einsum("ba,ba->b", w_N, H_tan)
    pf_trace_rad = H_rad * np.einsum("ba,ba->b", w_N, x0)  # = -d <w, x0> on the sphere
    c = y_anchor - (x18_anchor @ w18 + b0)
    s2 = r_k**2 / (d + 2)
    pred_resid = c**2 + s2 * grad_mis2 + (s2**2 / 4) * (mm["tr"] ** 2 + 2 * mm["fro"] ** 2)
    pred_var = s2 * grad_y2 + (s2**2 / 4) * (hl["tr"] ** 2 + 2 * hl["fro"] ** 2)
    return {
        "exact_H_tan": np.linalg.norm(H_tan, axis=1),
        "pf_curv": pf["fro"],
        "pf_trace_tan": pf_trace_tan,
        "pf_trace_rad": pf_trace_rad,
        "hess_mismatch": mm["fro"],
        "grad_mismatch": np.sqrt(grad_mis2),
        "bias_sq": c**2,
        "pred_resid": pred_resid,
        "pred_local_r2": 1.0 - pred_resid / np.maximum(pred_var, 1e-300),
        "_s2": s2,
        "_H_rad": H_rad,
    }


def fixture_split_columns(
    geo: Dict[str, np.ndarray],
    w18: np.ndarray,
    b0: float,
    y_anchor: np.ndarray,
    x18_anchor: np.ndarray,
    lab: Dict[str, np.ndarray],
    d: int,
) -> Dict[str, Any]:
    J, ginv, II, Gamma, H, x0 = geo["J"], geo["ginv"], geo["II"], geo["Gamma"], geo["H"], geo["x0"]
    g = np.einsum("bai,baj->bij", J, J)
    w_T_coef = np.einsum("bai,a->bi", J, w18)
    w_N = w18[None, :] - np.einsum("bai,bij,bj->ba", J, ginv, w_T_coef)
    II_rad = np.einsum("baij,ba->bij", II, x0)
    II_tan = II - np.einsum("ba,bij->baij", x0, II_rad)
    hp_full = np.einsum("baij,ba->bij", II, w_N)
    hp_tan = np.einsum("baij,ba->bij", II_tan, w_N)
    w_rad = np.einsum("ba,ba->b", w_N, x0)
    hp_rad = w_rad[:, None, None] * II_rad
    hess_label = lab["hess"] - np.einsum("bkij,bk->bij", Gamma, lab["grad"])
    H_rad = np.einsum("ba,ba->b", H, x0)
    H_tan = H - H_rad[:, None] * x0
    nf = metric_norms(hp_full, ginv)["fro"]
    nt = metric_norms(hp_tan, ginv)["fro"]
    nr = metric_norms(hp_rad, ginv)["fro"]
    ny = metric_norms(hess_label, ginv)["fro"]
    cf = g_inner(hess_label, hp_full, ginv)
    ct = g_inner(hess_label, hp_tan, ginv)
    c = y_anchor - (x18_anchor @ w18 + b0)
    cols = {
        "exact_H_tan": np.linalg.norm(H_tan, axis=1),
        "pf_full": nf,
        "pf_tan": nt,
        "pf_rad": nr,
        "hess_label": ny,
        "hess_mismatch": metric_norms(hess_label - hp_full, ginv)["fro"],
        "align_cos_full": cf / np.maximum(ny * nf, 1e-300),
        "align_cos_tan": ct / np.maximum(ny * nt, 1e-300),
        "cross_full": cf,
        "cross_tan": ct,
        "bias_sq": c**2,
    }
    checks = {
        "II_rad_vs_minus_g_max_rel": float(
            np.max(np.abs(II_rad + g) / np.maximum(np.abs(g).max(axis=(1, 2))[:, None, None], 1e-300))
        ),
        "H_rad_median": float(np.median(H_rad)),
        "w_N_fraction_median": float(np.median(np.linalg.norm(w_N, axis=1)) / np.linalg.norm(w18)),
        "w_rad_median_abs": float(np.median(np.abs(w_rad))),
        "rank_pf_full_vs_pf_tan": spearman_masked(nf, nt),
        "rank_pf_full_vs_pf_rad": spearman_masked(nf, nr),
    }
    return {"cols": cols, "checks": checks}


def probe_facing_tensors(geo: Dict[str, np.ndarray], w: np.ndarray) -> Dict[str, np.ndarray]:
    """The split runner's pf_full / pf_tan formulas (split_columns), returning the tensors, not norms."""
    J, ginv, II, x = geo["J"], geo["ginv"], geo["II"], geo["image"]
    xhat = x / np.linalg.norm(x, axis=1, keepdims=True)
    wT = np.einsum("bai,a->bi", J, w)
    w_N = w[None, :] - np.einsum("bai,bij,bj->ba", J, ginv, wT)
    II_rad = np.einsum("baij,ba->bij", II, xhat)
    II_tan = II - np.einsum("ba,bij->baij", xhat, II_rad)
    return {"w_N": w_N, "pf_full": np.einsum("baij,ba->bij", II, w_N), "pf_tan": np.einsum("baij,ba->bij", II_tan, w_N)}
