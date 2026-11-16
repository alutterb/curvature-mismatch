"""Test 1 geometry, numpy only: the frames of the
in-sphere second fundamental form, the analytic Hessian <v, II> of a linear label, and the batched local quadratic
fit in each anchor's orthonormal tangent frame. Hessians are stored flattened by ``sym_flatten`` (m = d(d+1)/2)."""

from typing import Dict, cast

import numpy as np

from curvyprobes.geometry.algebra import quad_design
from curvyprobes.geometry.ii_spectrum import CHUNK, sym_flatten


def traceless_projector(d: int) -> np.ndarray:
    """(m, m) orthogonal projector onto the traceless symmetric matrices, in sym_flatten coordinates."""
    e = sym_flatten(np.eye(d)) / np.sqrt(d)
    return np.eye(e.size) - np.outer(e, e)


def sym_unflatten(h: np.ndarray, d: int) -> np.ndarray:
    """Inverse of sym_flatten: (..., m) -> (..., d, d)."""
    iu, ju = np.triu_indices(d)
    w = np.where(iu == ju, 1.0, np.sqrt(2.0))
    out = np.zeros(h.shape[:-1] + (d, d))
    out[..., iu, ju] = h / w
    out[..., ju, iu] = h / w
    return out


def _ii_on(J: np.ndarray, Hess: np.ndarray) -> Dict[str, np.ndarray]:
    """ii_spectra's algebra: II = Hess - J ginv J^T Hess, then orthonormal coordinates u = R z from J = QR."""
    J = J.astype(np.float64)
    Hess = Hess.astype(np.float64)
    g = np.einsum("bai,baj->bij", J, J)
    ginv = np.linalg.inv(g)
    JtH = np.einsum("bai,bajk->bijk", J, Hess)
    II = Hess - np.einsum("bai,bij,bjkl->bakl", J, ginv, JtH)
    Q, R = np.linalg.qr(J)
    Rinv = np.linalg.inv(R)
    II_on = np.einsum("baij,bip,bjq->bapq", II, Rinv, Rinv)
    return {"Q": Q, "R": R, "II_on": II_on}


def in_sphere(II_on: np.ndarray, image: np.ndarray) -> np.ndarray:
    """The second fundamental form (b, D, d, d) with its component along each anchor's radial direction, the unit
    image (b, D), removed: the form of the sheet inside the unit sphere."""
    img = image.astype(np.float64)
    xh = img / np.linalg.norm(img, axis=1, keepdims=True)
    rad = np.einsum("ba,bapq->bpq", xh, II_on)
    return cast(np.ndarray, II_on - xh[:, :, None, None] * rad[:, None])


def ii_frames(
    J: np.ndarray, Hess: np.ndarray, image: np.ndarray, radial: bool = True, traceless: bool = True
) -> Dict[str, np.ndarray]:
    """Per anchor: Q (b, D, d), the orthonormal tangent frame of J = QR; s (b, m), the singular values of the in-sphere
    II exactly as ii_spectra computes them; V (b, m, m), the right singular vectors (columns, descending) of the
    in-sphere II, its columns first projected onto the traceless matrices when ``traceless``. ``radial=False`` keeps
    the full II (a manifold that is not on a sphere, such as the Swiss roll)."""
    b, D, d = J.shape
    m = d * (d + 1) // 2
    P0 = traceless_projector(d)
    Q_all = np.zeros((b, D, d))
    s_all = np.zeros((b, m))
    V_all = np.zeros((b, m, m))
    for a in range(0, b, CHUNK):
        sl = slice(a, a + CHUNK)
        geo = _ii_on(J[sl], Hess[sl])
        II_on = in_sphere(geo["II_on"], image[sl]) if radial else geo["II_on"]
        M = sym_flatten(II_on)  # (c, D, m)
        sv = np.linalg.svd(M, compute_uv=False)
        s_all[sl, : sv.shape[1]] = sv  # D < m leaves the last m - D values 0
        _, _, Vt = np.linalg.svd(M @ P0 if traceless else M, full_matrices=D < m)
        V_all[sl] = np.swapaxes(Vt, 1, 2)
        Q_all[sl] = geo["Q"]
    return {"Q": Q_all, "s": s_all, "V": V_all}


def analytic_hessians(J: np.ndarray, Hess: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """(p, b, m): sym_flatten of <v, II> in the orthonormal frame, for each column v of ``vectors`` (D, p). It is the
    Hessian of the linear label v.x on the manifold in the tangent coordinates u = Q^T (x - x0)."""
    b = J.shape[0]
    d = J.shape[2]
    p = vectors.shape[1]
    out = np.zeros((p, b, d * (d + 1) // 2))
    V = np.asarray(vectors, dtype=np.float64)
    for a in range(0, b, CHUNK):
        sl = slice(a, a + CHUNK)
        II_on = _ii_on(J[sl], Hess[sl])["II_on"]
        out[:, sl] = sym_flatten(np.einsum("ap,bauv->pbuv", V, II_on))
    return out


def local_fit(
    X: np.ndarray, anchor_idx: np.ndarray, neigh: np.ndarray, Q: np.ndarray, T: np.ndarray, min_rows: int
) -> Dict[str, np.ndarray]:
    """One least-squares quadratic per anchor for all columns of T (n, t) at once, in the coordinates
    u = Q_a^T (X[neigh] - X[anchor]). Rows used are those where every column of T is finite; an anchor with fewer
    than max(min_rows, n_coef + 8) such rows is NaN (local_quadratics' rule). Returns {"hess": (b, t, m) flattened,
    "grad": (b, t, d)}; equal to local_quadratics after the change of frame R^-T B R^-1."""
    b, _, d = Q.shape
    m = d * (d + 1) // 2
    iu, ju = np.triu_indices(d)
    w = np.where(iu == ju, 1.0, np.sqrt(2.0))
    T = np.asarray(T, dtype=np.float64)
    t = T.shape[1]
    hess = np.full((b, t, m), np.nan)
    grad = np.full((b, t, d), np.nan)
    for i in range(b):
        idx = neigh[i]
        u = (X[idx] - X[anchor_idx[i]][None, :]) @ Q[i]
        A = quad_design(u)
        Y = T[idx]
        rows = np.isfinite(Y).all(axis=1)
        if rows.sum() < max(min_rows, A.shape[1] + 8):
            continue
        coef, *_ = np.linalg.lstsq(A[rows], Y[rows], rcond=None)
        grad[i] = coef[1 : 1 + d].T
        hess[i] = coef[1 + d :].T * w
    return {"hess": hess, "grad": grad}


def haar_rotate(h: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """Q h Q^T per anchor for flattened Hessians h (..., b, t, m) and rotations (b, d, d)."""
    d = rotations.shape[-1]
    H = sym_unflatten(h, d)
    return sym_flatten(np.einsum("bij,...btjk,blk->...btil", rotations, H, rotations))


def haar_matrices(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    """n Haar-distributed orthogonal (d, d) matrices: QR of a Gaussian with the signs of diag(R) fixed."""
    Z = rng.standard_normal((n, d, d))
    Qm, Rm = np.linalg.qr(Z)
    return cast(np.ndarray, Qm * np.sign(np.einsum("bii->bi", Rm))[:, None, :])


def anchor_fits(
    X: np.ndarray, T: np.ndarray, ok: np.ndarray, anchor: int, Q: np.ndarray, halves: np.ndarray, min_rows: int
) -> np.ndarray:
    """(h, t, m) fitted Hessians (sym_flatten) of every column of T (n, t) at one anchor, one least-squares quadratic
    per row of ``halves`` (h, k): indices into X, -1 for padding. The chart is u = Q^T (X[i] - X[anchor]), Q (D, d);
    the rows are the half's indices where ``ok`` (a boolean row mask) holds, the same rows for every column, so the
    fit is linear in T. A half with fewer than max(min_rows, n_coef + 8) rows is NaN (local_fit's rule). Solved by
    QR: equal to local_fit's lstsq for a design of full column rank, three times faster for many columns."""
    from scipy.linalg import solve_triangular

    d = Q.shape[1]
    m = d * (d + 1) // 2
    iu, ju = np.triu_indices(d)
    w = np.where(iu == ju, 1.0, np.sqrt(2.0))
    out = np.full((halves.shape[0], T.shape[1], m), np.nan)
    for j, idx in enumerate(halves):
        idx = idx[idx >= 0]
        idx = idx[ok[idx]]
        A = quad_design((X[idx] - X[anchor]) @ Q)
        if idx.size < max(min_rows, A.shape[1] + 8):
            continue
        q, r = np.linalg.qr(A)
        coef = solve_triangular(r, q.T @ np.asarray(T[idx], dtype=np.float64))
        out[j] = coef[1 + d :].T * w
    return out


def decoder_basis(J: np.ndarray, Hess: np.ndarray) -> np.ndarray:
    """(b, D, m): sym_flatten of II's coordinate components <e_j, II> in the orthonormal frame of J = QR, the
    decoder's analytic Hessians of the D coordinate labels x_j (analytic_hessians at the identity, without the
    D x D product)."""
    b, D, d = J.shape
    out = np.zeros((b, D, d * (d + 1) // 2))
    for a in range(0, b, CHUNK):
        sl = slice(a, a + CHUNK)
        out[sl] = sym_flatten(_ii_on(J[sl], Hess[sl])["II_on"])
    return out


def local_pca_frames(X: np.ndarray, neigh: np.ndarray, d: int) -> np.ndarray:
    """(b, D, d): per anchor the top-d principal directions of its neighbours X[neigh[i]] (centred on their mean)."""
    out = np.zeros((neigh.shape[0], X.shape[1], d))
    for i, idx in enumerate(neigh):
        P = X[idx] - X[idx].mean(axis=0)
        out[i] = np.linalg.svd(P, full_matrices=False)[2][:d].T
    return out
