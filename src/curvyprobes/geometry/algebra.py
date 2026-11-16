"""Tensor algebra on stored geometry, numpy only (spec 5.4 geometry/algebra.py): the radial/tangential decomposition of
pu_manifold/physics_curvature_probe.py. The runner-file algebra (metric norms, g-inner, ambient lift, local quadratics)
joins at step 8."""

from typing import Any, Dict, Optional, Tuple, cast

import numpy as np
from numpy.typing import NDArray


def decompose_radial_tangential(H_vec: np.ndarray, image: np.ndarray, min_image_norm: float) -> Dict[str, Any]:
    """Copies ``08_radial_curvature_decomposition_run.py``'s ``decompose()`` formula exactly:
    ``img_norm``, ``u = image / img_norm[:, None]``, ``H_rad = einsum("ij,ij->i", H_vec, u)``,
    ``H_tan = H_vec - H_rad[:, None] * u``. Rows whose ``img_norm`` is below ``min_image_norm``
    are excluded with their count returned as ``n_excluded_low_norm``, never divided by. Returns
    ``{"H_rad", "H_tan_norm", "H_norm", "image_norm", "n_excluded_low_norm"}``."""
    H_vec = np.asarray(H_vec, dtype=np.float64)
    image = np.asarray(image, dtype=np.float64)
    img_norm = np.linalg.norm(image, axis=1)
    keep = img_norm >= min_image_norm
    n_excluded = int((~keep).sum())

    n = H_vec.shape[0]
    H_rad = np.full(n, np.nan, dtype=np.float64)
    H_tan_norm = np.full(n, np.nan, dtype=np.float64)
    H_norm = np.full(n, np.nan, dtype=np.float64)

    if np.any(keep):
        u = image[keep] / img_norm[keep, None]
        H_rad_kept = np.einsum("ij,ij->i", H_vec[keep], u)
        H_tan_kept = H_vec[keep] - H_rad_kept[:, None] * u
        H_rad[keep] = H_rad_kept
        H_tan_norm[keep] = np.linalg.norm(H_tan_kept, axis=1)
        H_norm[keep] = np.linalg.norm(H_vec[keep], axis=1)

    return {
        "H_rad": H_rad,
        "H_tan_norm": H_tan_norm,
        "H_norm": H_norm,
        "image_norm": img_norm,
        "n_excluded_low_norm": n_excluded,
    }


def metric_norms(M: np.ndarray, ginv: np.ndarray) -> Dict[str, np.ndarray]:
    tr = np.einsum("bij,bji->b", ginv, M)
    fro2 = np.einsum("bij,bjk,bkl,bli->b", ginv, M, ginv, M)
    return {"tr": tr, "fro": np.sqrt(np.maximum(fro2, 0.0))}


def quad_design(u: np.ndarray) -> np.ndarray:
    """[1, u, u_i u_i / 2 (i), u_i u_j (i<j)] so the fitted coefficients are (c, grad, B_sym)."""
    n, d = u.shape
    iu, ju = np.triu_indices(d)
    quad = u[:, iu] * u[:, ju]
    quad[:, iu == ju] *= 0.5
    return np.concatenate([np.ones((n, 1)), u, quad], axis=1)


def unpack_sym(coef: np.ndarray, d: int) -> np.ndarray:
    iu, ju = np.triu_indices(d)
    B = np.zeros((d, d))
    B[iu, ju] = coef
    B[ju, iu] = coef
    return B


def chart_coords(
    X: np.ndarray, x0_idx: np.ndarray, neigh: np.ndarray, geo: Dict[str, np.ndarray], i: int
) -> np.ndarray:
    """Anchor i's neighbours in its tangent-projected chart: (X[neigh] - X[x0]) J ginv, shape (k, d)."""
    dx = X[neigh[i]] - X[x0_idx[i]][None, :]
    return cast(np.ndarray, dx @ geo["J"][i] @ geo["ginv"][i])


def local_quadratics(
    X: np.ndarray,
    x0_idx: np.ndarray,
    neigh: np.ndarray,
    geo: Dict[str, np.ndarray],
    targets: Dict[str, np.ndarray],
    min_finite: int,
) -> Dict[str, Any]:
    """Per anchor: tangent coordinates of the neighbours, then one least-squares quadratic per target.
    Returns Hessians (b,d,d) per target, the quadratic-vs-linear R^2 gain, and the coordinate scale."""
    b, d = geo["J"].shape[0], geo["J"].shape[2]
    out = {name: np.full((b, d, d), np.nan) for name in targets}
    r2_lin = {name: np.full(b, np.nan) for name in targets}
    r2_quad = {name: np.full(b, np.nan) for name in targets}
    u_scale = np.full(b, np.nan)
    for i in range(b):
        idx = neigh[i]
        u = chart_coords(X, x0_idx, neigh, geo, i)
        u_scale[i] = float(np.sqrt(np.einsum("ki,ij,kj->k", u, geo["g"][i], u).mean()))
        A = quad_design(u)
        for name, t in targets.items():
            y = t[idx]
            m = np.isfinite(y)
            if m.sum() < max(min_finite, A.shape[1] + 8):
                continue
            coef, *_ = np.linalg.lstsq(A[m], y[m], rcond=None)
            out[name][i] = unpack_sym(coef[1 + d :], d)
            fit = A[m] @ coef
            sst = float(((y[m] - y[m].mean()) ** 2).sum())
            coef_l, *_ = np.linalg.lstsq(A[m, : 1 + d], y[m], rcond=None)
            r2_quad[name][i] = 1.0 - float(((y[m] - fit) ** 2).sum()) / max(sst, 1e-300)
            r2_lin[name][i] = 1.0 - float(((y[m] - A[m, : 1 + d] @ coef_l) ** 2).sum()) / max(sst, 1e-300)
    return {"hess": out, "r2_lin": r2_lin, "r2_quad": r2_quad, "u_scale": u_scale}


def sym_basis(d: int) -> np.ndarray:
    """The q = d(d+1)/2 symmetric basis matrices E_m of ``unpack_sym``'s packing: unpack_sym(h, d) = sum_m h_m E_m."""
    iu, ju = np.triu_indices(d)
    E = np.zeros((iu.size, d, d))
    E[np.arange(iu.size), iu, ju] = 1.0
    E[np.arange(iu.size), ju, iu] = 1.0
    return E


def gnorm_gram(ginv_i: np.ndarray, E: np.ndarray) -> np.ndarray:
    """W (q x q) with ||unpack_sym(h)||_g^2 = h^T W h: the g-norm of ``metric_norms`` as a quadratic form in the packed
    quadratic coefficients of ``quad_design``, W_mn = tr(ginv E_m ginv E_n) with E = ``sym_basis(d)``."""
    q = E.shape[0]
    G = ginv_i @ E @ ginv_i
    return cast(np.ndarray, G.reshape(q, -1) @ E.reshape(q, -1).T)


def floor_correction(A: np.ndarray, y: np.ndarray, coef: np.ndarray, W: np.ndarray, d: int) -> Dict[str, float]:
    """The noise floor of the squared g-norm of a least-squares quadratic coefficient (theory report B, P1; report A,
    Prop. 1 and 3): E||h||_W^2 = ||h_bar||_W^2 + tr(W Sigma_qq), Sigma the coefficient covariance. Homoscedastic:
    sigma_q^2 tau with sigma_q^2 = RSS / (n - p) and tau = tr(W [(A^T A)^-1]_qq), a design quantity; HC2 sandwich:
    sum_i r_i^2 / (1 - l_ii) m_i^T W m_i with m_i the i-th column of the quadratic rows of (A^T A)^-1 A^T and l_ii the
    leverage (HC3, with (1 - l_ii)^2, over-corrects at p/n = 0.075; the unit test checks that, the columns use HC2).
    ``coef`` is the fitted coefficient vector (so the corrected norm uses the same h as the plain column)."""
    n, p = A.shape
    r = y - A @ coef
    CAt = np.linalg.inv(A.T @ A) @ A.T
    M = CAt[1 + d :]
    floor_per_unit_var = np.einsum("qn,qn->n", M, W @ M)
    one_minus = np.maximum(1.0 - np.einsum("ij,ji->i", A, CAt), 1e-12)
    h = coef[1 + d :]
    sigma_q2 = float(r @ r / (n - p))
    tau = float(floor_per_unit_var.sum())
    return {
        "sigma_q2": sigma_q2,
        "tau": tau,
        "hess_sq": float(h @ W @ h),
        "floor_hom": sigma_q2 * tau,
        "floor_hc2": float((r**2 / one_minus * floor_per_unit_var).sum()),
    }


def _rss(B: np.ndarray, t: np.ndarray) -> float:
    c, *_ = np.linalg.lstsq(B, t, rcond=None)
    return float(((t - B @ c) ** 2).sum())


def sse_blocks_from_residuals(
    A: np.ndarray, d: int, y: np.ndarray, yhat: np.ndarray, r_y: np.ndarray, r_yhat: np.ndarray
) -> Dict[str, float]:
    """``sse_blocks`` given the quadratic-fit residuals of y and yhat on A (the residual of y - yhat is their
    difference, so no further quadratic fit is needed; the linear block needs one small fit)."""
    v = y - yhat
    sse = float(v @ v)
    t_ey, t_eh = float(r_y @ r_y), float(r_yhat @ r_yhat)
    rss_quad_v = float(((r_y - r_yhat) ** 2).sum())
    rss_lin_v = _rss(A[:, : 1 + d], v)
    rss_const_v = float(((v - v.mean()) ** 2).sum())
    s = max(sse, 1e-300)
    return {
        "sse": sse,
        "label_resid": t_ey / s,
        "probe_offquad": t_eh / s,
        "cross": (rss_quad_v - t_ey - t_eh) / s,
        "const": (sse - rss_const_v) / s,
        "lin": (rss_const_v - rss_lin_v) / s,
        "quad": (rss_lin_v - rss_quad_v) / s,
        "label_resid_over_sst": t_ey / max(float(((y - y.mean()) ** 2).sum()), 1e-300),
    }


def sse_blocks(A: np.ndarray, d: int, y: np.ndarray, yhat: np.ndarray) -> Dict[str, float]:
    """Theory report B, P2: the probe's local SSE ||y - yhat||^2 split exactly into the label's residual after its
    best local quadratic, the probe's off-quadratic part, their cross term, and the projected mismatch by block
    (constant, linear given constant, quadratic given both). Returned as shares of the SSE (they sum to one) with
    ``label_resid_over_sst`` = RSS/SST, the n-normalised sigma_q^2 share of the patch variance (RSS/n over lv), the
    lower bound on 1 - local R^2 when yhat is locally quadratic."""
    coef, *_ = np.linalg.lstsq(A, np.column_stack([y, yhat]), rcond=None)
    R = np.column_stack([y, yhat]) - A @ coef
    return sse_blocks_from_residuals(A, d, y, yhat, R[:, 0], R[:, 1])


FLOOR_KEYS = ("sigma_q2", "tau", "hess_sq", "floor_hom", "floor_hc2")


SSE_KEYS = ("sse", "label_resid", "probe_offquad", "cross", "const", "lin", "quad", "label_resid_over_sst")


def local_floors(
    X: np.ndarray,
    x0_idx: np.ndarray,
    neigh: np.ndarray,
    geo: Dict[str, np.ndarray],
    pairs: Dict[str, Tuple[np.ndarray, np.ndarray]],
    min_finite: int,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Per anchor and per (label y, out-of-fold prediction yhat) pair, the same chart and quadratic fit as
    ``local_quadratics`` (same mask, same lstsq), then ``floor_correction`` and ``sse_blocks_from_residuals`` on the
    one lstsq of (y, yhat) against the masked design. Anchors that
    ``local_quadratics`` would skip are NaN."""
    b, d = geo["J"].shape[0], geo["J"].shape[2]
    out = {name: {k: np.full(b, np.nan) for k in FLOOR_KEYS + SSE_KEYS} for name in pairs}
    E = sym_basis(d)
    for i in range(b):
        idx = neigh[i]
        A = quad_design(chart_coords(X, x0_idx, neigh, geo, i))
        W = gnorm_gram(geo["ginv"][i], E)
        for name, (y_all, yhat_all) in pairs.items():
            y, yhat = y_all[idx], yhat_all[idx]
            m = np.isfinite(y) & np.isfinite(yhat)
            if m.sum() < max(min_finite, A.shape[1] + 8):
                continue
            Y = np.column_stack([y[m], yhat[m]])
            coef, *_ = np.linalg.lstsq(A[m], Y, rcond=None)
            R = Y - A[m] @ coef
            vals = {
                **floor_correction(A[m], y[m], coef[:, 0], W, d),
                **sse_blocks_from_residuals(A[m], d, y[m], yhat[m], R[:, 0], R[:, 1]),
            }
            for k, v in vals.items():
                out[name][k][i] = v
    return out


def g_inner(A: np.ndarray, B: np.ndarray, ginv: np.ndarray) -> NDArray[np.float64]:
    return cast(NDArray[np.float64], np.einsum("bij,bjk,bkl,bli->b", ginv, A, ginv, B))


def _M(T: np.ndarray, geo: Dict[str, np.ndarray]) -> NDArray[np.float64]:
    return cast(NDArray[np.float64], np.einsum("bij,bjk,bkl->bil", geo["ginv"], T, geo["ginv"]))


def ambient_inner(
    Ta: np.ndarray, geo_a: Dict[str, np.ndarray], Tb: np.ndarray, geo_b: Dict[str, np.ndarray]
) -> NDArray[np.float64]:
    """<J_a M_a J_a^T, J_b M_b J_b^T>_F per anchor, M = ginv T ginv, via C = J_a^T J_b (d x d)."""
    C = np.einsum("bai,baj->bij", geo_a["J"], geo_b["J"])
    return cast(NDArray[np.float64], np.einsum("bij,bjk,bkl,bil->b", _M(Ta, geo_a), C, _M(Tb, geo_b), C))


def tensor_cosine(
    Ta: np.ndarray, geo_a: Dict[str, np.ndarray], Tb: np.ndarray, geo_b: Dict[str, np.ndarray]
) -> np.ndarray:
    ab = ambient_inner(Ta, geo_a, Tb, geo_b)
    aa = ambient_inner(Ta, geo_a, Ta, geo_a)
    bb = ambient_inner(Tb, geo_b, Tb, geo_b)
    return ab / np.sqrt(np.maximum(aa * bb, 1e-300))


def relative_error(
    T_est: np.ndarray,
    geo_est: Dict[str, np.ndarray],
    T_true: np.ndarray,
    geo_true: Dict[str, np.ndarray],
    ref_norm: Optional[NDArray[np.float64]] = None,
) -> np.ndarray:
    """|lift(T_est) - lift(T_true)|_F / ref (default |lift(T_true)|_F). Formed from inner products, so the
    numerical floor is ~sqrt(machine eps) ~ 1e-8, far below any estimation error it is used to measure."""
    ee = ambient_inner(T_est, geo_est, T_est, geo_est)
    tt = ambient_inner(T_true, geo_true, T_true, geo_true)
    et = ambient_inner(T_est, geo_est, T_true, geo_true)
    diff = np.sqrt(np.maximum(ee + tt - 2 * et, 0.0))
    ref = np.sqrt(np.maximum(tt, 0.0)) if ref_norm is None else ref_norm
    return diff / np.maximum(ref, 1e-300)


def _norm(T: np.ndarray, geo: Dict[str, np.ndarray]) -> np.ndarray:
    return np.sqrt(np.maximum(ambient_inner(T, geo, T, geo), 0.0))


def tangential(H_vec: np.ndarray, image: np.ndarray) -> np.ndarray:
    """H_tan vector: H minus its component along the image's own radial unit vector, the vector
    form of the sealed ``decompose_radial_tangential`` formula."""
    u = image / np.linalg.norm(image, axis=1, keepdims=True)
    H_rad = np.einsum("ij,ij->i", H_vec, u)
    return cast(np.ndarray, H_vec - H_rad[:, None] * u)
