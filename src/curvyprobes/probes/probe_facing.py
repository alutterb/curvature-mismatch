"""Probe-facing curvature columns (spec 5.4 probes/probe_facing.py).

The five column functions and the runners they came from: decoder_probe_facing (ppf), split_columns (pfs),
probe_facing_columns (fpf), fixture_split_columns (fpfs split_columns) and probe_facing_tensors (tf).

Every contraction is an np.einsum with the committed subscripts and operand order: the committed records were made
this way and multi-operand reductions change the last bits otherwise.
"""

from typing import Any, Dict, Tuple, cast

import numpy as np

from curvyprobes.geometry.algebra import g_inner, metric_norms
from curvyprobes.stats import spearman_finite, spearman_masked


EPS = 1e-300


def normal_part(J: np.ndarray, ginv: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Tangent coefficients wT = J^T w and the normal part w_N = w - J g^-1 wT."""
    wT = np.einsum("bai,a->bi", J, w)
    return wT, w[None, :] - np.einsum("bai,bij,bj->ba", J, ginv, wT)


def unit_rows(x: np.ndarray) -> np.ndarray:
    """x_hat = x / |x| per row."""
    return cast(np.ndarray, x / np.linalg.norm(x, axis=1, keepdims=True))


def pf_split(geo: Dict[str, np.ndarray], w: np.ndarray, u: np.ndarray) -> Tuple[Any, ...]:
    """(w_N, II_rad = <II, u>, pf_full = <II, w_N>, pf_tan = <II_tan, w_N>) with II_tan = II - u <II, u>."""
    _, w_N = normal_part(geo["J"], geo["ginv"], w)
    II_rad = np.einsum("baij,ba->bij", geo["II"], u)
    II_tan = geo["II"] - np.einsum("ba,bij->baij", u, II_rad)
    return w_N, II_rad, np.einsum("baij,ba->bij", geo["II"], w_N), np.einsum("baij,ba->bij", II_tan, w_N)


def split_H(H: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Radial component <H, u> and the tangential remainder H - <H, u> u."""
    H_rad = np.einsum("ba,ba->b", H, u)
    return H_rad, H - H_rad[:, None] * u


def hess_intrinsic(lab: Dict[str, np.ndarray], Gamma: np.ndarray) -> np.ndarray:
    """Intrinsic label Hessian hess - Gamma^k grad_k."""
    return cast(np.ndarray, lab["hess"] - np.einsum("bkij,bk->bij", Gamma, lab["grad"]))


def fro(T: np.ndarray, ginv: np.ndarray) -> np.ndarray:
    """g-Frobenius norm per anchor."""
    return metric_norms(T, ginv)["fro"]


def cosine(cross: np.ndarray, n_a: np.ndarray, n_b: np.ndarray) -> np.ndarray:
    """g-cosine from the inner product and the two norms, floored denominator."""
    return cast(np.ndarray, cross / np.maximum(n_a * n_b, EPS))


def II_rad_vs_minus_g_max_rel(II_rad: np.ndarray, g: np.ndarray) -> float:
    """max |II_rad + g| relative to max |g| per anchor (II_rad = -g on the unit sphere)."""
    return float(np.max(np.abs(II_rad + g) / np.maximum(np.abs(g).max(axis=(1, 2))[:, None, None], EPS)))


def decoder_probe_facing(geo: Dict[str, np.ndarray], w: np.ndarray, d: int) -> Dict[str, np.ndarray]:
    """Probe-facing norms and trace parts of <II, w_N> on the decoder geometry (ppf); d unused."""
    u = unit_rows(geo["image"])
    _, w_N = normal_part(geo["J"], geo["ginv"], w)
    nm = metric_norms(np.einsum("baij,ba->bij", geo["II"], w_N), geo["ginv"])
    H_rad, H_tan = split_H(geo["H"], u)
    return {
        "pf_curv_dec": nm["fro"], "pf_trace_dec": nm["tr"], "pf_trace_tan_dec": np.einsum("ba,ba->b", w_N, H_tan),
        "pf_trace_rad_dec": H_rad * np.einsum("ba,ba->b", w_N, u), "H_tan_norm_from_geo": np.linalg.norm(H_tan, axis=1),
        "H_rad_from_geo": H_rad, "w_N_norm": np.linalg.norm(w_N, axis=1),
    }


def split_columns(
    geo: Dict[str, np.ndarray], w: np.ndarray, b0: float, hess_y: np.ndarray, probe_emp: np.ndarray, d: int
) -> Dict[str, Dict[str, Any]]:
    """Full / in-sphere / radial split of the probe-facing tensor against hess_y and probe_emp (pfs); b0, d unused."""
    ginv, xhat = geo["ginv"], unit_rows(geo["image"])
    w_N, II_rad, pf_full, pf_tan = pf_split(geo, w, xhat)
    H_rad, H_tan = split_H(geo["H"], xhat)
    w_rad = np.einsum("ba,ba->b", w_N, xhat)
    nf, nt, nr, ny, ne = (fro(T, ginv) for T in (pf_full, pf_tan, w_rad[:, None, None] * II_rad, hess_y, probe_emp))
    cross_full, cross_tan = g_inner(hess_y, pf_full, ginv), g_inner(hess_y, pf_tan, ginv)
    cols = {
        "H_tan_norm": np.linalg.norm(H_tan, axis=1), "pf_full": nf, "pf_tan": nt, "pf_rad": nr,
        "pf_trace_tan": np.einsum("ba,ba->b", w_N, H_tan), "hess_label": ny,
        "hess_mismatch_dec": fro(hess_y - pf_full, ginv), "hess_mismatch_emp": fro(hess_y - probe_emp, ginv),
        "probe_emp": ne, "align_cos_full": cosine(cross_full, ny, nf), "align_cos_tan": cosine(cross_tan, ny, nt),
        "cross_full": cross_full, "cross_tan": cross_tan,
    }
    checks = {
        "II_rad_vs_minus_g_max_rel": II_rad_vs_minus_g_max_rel(II_rad, geo["g"]),
        "JT_xhat_max": float(np.max(np.abs(np.einsum("bai,ba->bi", geo["J"], xhat)))),
        "H_rad_median": float(np.median(H_rad)),
        "w_N_fraction_median": float(np.median(np.linalg.norm(w_N, axis=1)) / np.linalg.norm(w)),
        "w_rad_median_abs": float(np.median(np.abs(w_rad))),
        "cos_dec_vs_emp_probe_median": float(np.nanmedian(cosine(g_inner(pf_full, probe_emp, ginv), nf, ne))),
        "cos_dec_tan_vs_emp_probe_median": float(np.nanmedian(cosine(g_inner(pf_tan, probe_emp, ginv), nt, ne))),
        "rank_dec_vs_emp_probe": spearman_finite(nf, ne), "rank_dec_tan_vs_emp_probe": spearman_finite(nt, ne),
        "rank_pf_full_vs_pf_tan": spearman_finite(nf, nt), "rank_pf_full_vs_pf_rad": spearman_finite(nf, nr),
    }
    return {"cols": cols, "checks": checks, "pf_full": pf_full}


def probe_facing_columns(
    geo: Dict[str, np.ndarray], w18: np.ndarray, b0: float, y_anchor: np.ndarray, x18_anchor: np.ndarray,
    lab: Dict[str, np.ndarray], r_k: np.ndarray, d: int,
) -> Dict[str, np.ndarray]:
    """Probe-facing columns on the fixture with the exact label derivatives and the predicted local R^2 (fpf)."""
    ginv, x0 = geo["ginv"], geo["x0"]
    wT, w_N = normal_part(geo["J"], ginv, w18)
    hess_probe = np.einsum("baij,ba->bij", geo["II"], w_N)
    hess_label = hess_intrinsic(lab, geo["Gamma"])
    delta = lab["grad"] - wT
    pf, mm, hl = (metric_norms(T, ginv) for T in (hess_probe, hess_label - hess_probe, hess_label))
    grad_mis2 = np.einsum("bi,bij,bj->b", delta, ginv, delta)
    grad_y2 = np.einsum("bi,bij,bj->b", lab["grad"], ginv, lab["grad"])
    H_rad, H_tan = split_H(geo["H"], x0)
    pf_trace_rad = H_rad * np.einsum("ba,ba->b", w_N, x0)  # = -d <w, x0> on the sphere
    c = y_anchor - (x18_anchor @ w18 + b0)
    s2 = r_k**2 / (d + 2)
    pred_resid = c**2 + s2 * grad_mis2 + (s2**2 / 4) * (mm["tr"] ** 2 + 2 * mm["fro"] ** 2)
    pred_var = s2 * grad_y2 + (s2**2 / 4) * (hl["tr"] ** 2 + 2 * hl["fro"] ** 2)
    return {
        "exact_H_tan": np.linalg.norm(H_tan, axis=1), "pf_curv": pf["fro"],
        "pf_trace_tan": np.einsum("ba,ba->b", w_N, H_tan), "pf_trace_rad": pf_trace_rad, "hess_mismatch": mm["fro"],
        "grad_mismatch": np.sqrt(grad_mis2), "bias_sq": c**2, "pred_resid": pred_resid,
        "pred_local_r2": 1.0 - pred_resid / np.maximum(pred_var, EPS), "_s2": s2, "_H_rad": H_rad,
    }


def fixture_split_columns(
    geo: Dict[str, np.ndarray], w18: np.ndarray, b0: float, y_anchor: np.ndarray, x18_anchor: np.ndarray,
    lab: Dict[str, np.ndarray], d: int,
) -> Dict[str, Any]:
    """split_columns on the fixture against the exact intrinsic label Hessian (fpfs split_columns); d unused."""
    ginv, x0 = geo["ginv"], geo["x0"]
    w_N, II_rad, hp_full, hp_tan = pf_split(geo, w18, x0)
    H_rad, H_tan = split_H(geo["H"], x0)
    w_rad = np.einsum("ba,ba->b", w_N, x0)
    hess_label = hess_intrinsic(lab, geo["Gamma"])
    nf, nt, nr, ny = (fro(T, ginv) for T in (hp_full, hp_tan, w_rad[:, None, None] * II_rad, hess_label))
    cf, ct = g_inner(hess_label, hp_full, ginv), g_inner(hess_label, hp_tan, ginv)
    cols = {
        "exact_H_tan": np.linalg.norm(H_tan, axis=1), "pf_full": nf, "pf_tan": nt, "pf_rad": nr, "hess_label": ny,
        "hess_mismatch": fro(hess_label - hp_full, ginv), "align_cos_full": cosine(cf, ny, nf),
        "align_cos_tan": cosine(ct, ny, nt), "cross_full": cf, "cross_tan": ct,
        "bias_sq": (y_anchor - (x18_anchor @ w18 + b0)) ** 2,
    }
    checks = {
        "II_rad_vs_minus_g_max_rel": II_rad_vs_minus_g_max_rel(II_rad, np.einsum("bai,baj->bij", geo["J"], geo["J"])),
        "H_rad_median": float(np.median(H_rad)),
        "w_N_fraction_median": float(np.median(np.linalg.norm(w_N, axis=1)) / np.linalg.norm(w18)),
        "w_rad_median_abs": float(np.median(np.abs(w_rad))),
        "rank_pf_full_vs_pf_tan": spearman_masked(nf, nt), "rank_pf_full_vs_pf_rad": spearman_masked(nf, nr),
    }
    return {"cols": cols, "checks": checks}


def probe_facing_tensors(geo: Dict[str, np.ndarray], w: np.ndarray) -> Dict[str, np.ndarray]:
    """The split runner's pf_full / pf_tan formulas (split_columns), returning the tensors, not norms (tf)."""
    w_N, _, pf_full, pf_tan = pf_split(geo, w, unit_rows(geo["image"]))
    return {"w_N": w_N, "pf_full": pf_full, "pf_tan": pf_tan}
