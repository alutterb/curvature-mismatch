"""Tensor algebra on stored geometry, numpy only (spec 5.4 geometry/algebra.py): the radial/tangential decomposition of
pu_manifold/physics_curvature_probe.py. The runner-file algebra (metric norms, g-inner, ambient lift, local quadratics)
joins at step 8."""

from typing import Any, Dict, Optional, cast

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
        dx = X[idx] - X[x0_idx[i]][None, :]
        u = dx @ geo["J"][i] @ geo["ginv"][i]  # (k, d) tangent-projected chart coords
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
