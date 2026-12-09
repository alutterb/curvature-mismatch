"""Test 1 geometry, numpy only: the frames of the in-sphere second fundamental form, the analytic Hessian <v, II> of a
linear label, and the batched local quadratic fit in each anchor's orthonormal tangent frame. Hessians are stored
flattened by ``sym_flatten`` (m = d(d+1)/2).
"""

import numpy as np

from curvyprobes.geometry.algebra import quad_design
from curvyprobes.geometry.ii_spectrum import CHUNK, _ii_on, in_sphere, sym_flatten, sym_weights


__all__ = ["CHUNK", "_ii_on", "analytic_hessians", "anchor_fits", "decoder_basis", "haar_matrices", "haar_rotate",
           "ii_frames", "in_sphere", "local_fit", "local_pca_frames", "quad_design", "sym_flatten", "sym_unflatten",
           "traceless_projector"]


def traceless_projector(d: int) -> np.ndarray:
    """(m, m) orthogonal projector onto the traceless symmetric matrices in sym_flatten coordinates."""
    e = sym_flatten(np.eye(d)) / np.sqrt(d)
    return np.eye(e.size) - np.outer(e, e)


def sym_unflatten(h: np.ndarray, d: int) -> np.ndarray:
    """Inverse of sym_flatten: (..., m) -> (..., d, d)."""
    iu, ju = np.triu_indices(d)
    w = sym_weights(d)
    out = np.zeros(h.shape[:-1] + (d, d))
    out[..., iu, ju] = h / w
    out[..., ju, iu] = h / w
    return out


def ii_frames(J: np.ndarray, Hess: np.ndarray, image: np.ndarray, radial: bool = True,
              traceless: bool = True) -> dict[str, np.ndarray]:
    """Per anchor: Q (b, D, d) the orthonormal tangent frame of J = QR; s (b, m) the singular values of the in-sphere II
    exactly as ii_spectra computes them; V (b, m, m) its right singular vectors (columns, descending), its columns first
    projected onto the traceless matrices when traceless. radial=False keeps the full II (a manifold not on a sphere,
    e.g. the Swiss roll)."""
    b, D, d = J.shape
    m = d * (d + 1) // 2
    P0 = traceless_projector(d)
    Q, s, V = np.zeros((b, D, d)), np.zeros((b, m)), np.zeros((b, m, m))
    for a in range(0, b, CHUNK):
        sl = slice(a, a + CHUNK)
        geo = _ii_on(J[sl], Hess[sl])
        II_on = in_sphere(geo["II_on"], image[sl]) if radial else geo["II_on"]
        M = sym_flatten(II_on)
        sv = np.linalg.svd(M, compute_uv=False)
        s[sl, :sv.shape[1]] = sv  # D < m leaves the last m - D values 0
        Vt = np.linalg.svd(M @ P0 if traceless else M, full_matrices=D < m)[2]
        V[sl] = np.swapaxes(Vt, 1, 2)
        Q[sl] = geo["Q"]
    return {"Q": Q, "s": s, "V": V}


def analytic_hessians(J: np.ndarray, Hess: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """(p, b, m): <v, II> in the orthonormal frame for each column v of vectors (D, p), the Hessian of the linear label
    v.x on the manifold in tangent coordinates u = Q^T (x - x0)."""
    b, _, d = J.shape
    V = np.asarray(vectors, dtype=np.float64)
    out = np.zeros((V.shape[1], b, d * (d + 1) // 2))
    for a in range(0, b, CHUNK):
        sl = slice(a, a + CHUNK)
        out[:, sl] = sym_flatten(np.einsum("ap,bauv->pbuv", V, _ii_on(J[sl], Hess[sl])["II_on"]))
    return out


def decoder_basis(J: np.ndarray, Hess: np.ndarray) -> np.ndarray:
    """(b, D, m): II's coordinate components in the orthonormal frame (the Hessians of the coordinate labels x_j)."""
    return np.concatenate([sym_flatten(_ii_on(J[a:a + CHUNK], Hess[a:a + CHUNK])["II_on"])
                           for a in range(0, max(J.shape[0], 1), CHUNK)])


def local_fit(X: np.ndarray, anchor_idx: np.ndarray, neigh: np.ndarray, Q: np.ndarray, T: np.ndarray,
              min_rows: int) -> dict[str, np.ndarray]:
    """One least-squares quadratic per anchor for all columns of T (n, t), in u = Q_a^T (X[neigh] - X[anchor]); equal
    to local_quadratics after the change of frame R^-T B R^-1."""
    T = np.asarray(T, dtype=np.float64)
    b, d, t = len(anchor_idx), Q.shape[2], T.shape[1]
    w = sym_weights(d)
    hess, grad = np.full((b, t, w.size), np.nan), np.full((b, t, d), np.nan)
    for i in range(b):
        idx = neigh[i]
        u = (X[idx] - X[anchor_idx[i]][None, :]) @ Q[i]
        A = quad_design(u)
        Y = T[idx]
        rows = np.isfinite(Y).all(axis=1)
        if rows.sum() < max(min_rows, A.shape[1] + 8):
            continue
        coef = np.linalg.lstsq(A[rows], Y[rows], rcond=None)[0]
        grad[i] = coef[1:1 + d].T
        hess[i] = coef[1 + d:].T * w
    return {"hess": hess, "grad": grad}


def haar_rotate(h: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """Q h Q^T per anchor for flattened Hessians h (..., b, t, m) and rotations (b, d, d)."""
    d = rotations.shape[1]
    return sym_flatten(np.einsum("bij,...btjk,blk->...btil", rotations, sym_unflatten(h, d), rotations))


def haar_matrices(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    """n Haar-distributed orthogonal (d, d) matrices."""
    Z = rng.standard_normal((n, d, d))
    Qm, Rm = np.linalg.qr(Z)
    return np.asarray(Qm * np.sign(np.einsum("bii->bi", Rm))[:, None, :])


def anchor_fits(X: np.ndarray, T: np.ndarray, ok: np.ndarray, anchor: int, Q: np.ndarray, halves: np.ndarray,
                min_rows: int) -> np.ndarray:
    """(h, t, m) fitted Hessians of every column of T at one anchor, one least-squares quadratic per row of halves
    (h, k) (indices into X, -1 padding), in the chart u = Q^T (X[i] - X[anchor]). Rows are the half's indices where ok
    holds (the same for every column, so the fit is linear in T); a half with too few rows is NaN. Solved by QR (equal
    to lstsq for a full-rank design, ~3x faster for many columns)."""
    from scipy.linalg import solve_triangular

    d = Q.shape[1]
    w = sym_weights(d)
    out = np.full((len(halves), T.shape[1], w.size), np.nan)
    for j, idx in enumerate(halves):
        idx = idx[idx >= 0]
        idx = idx[ok[idx]]
        A = quad_design((X[idx] - X[anchor]) @ Q)
        if idx.size < max(min_rows, A.shape[1] + 8):
            continue
        q, r = np.linalg.qr(A)
        coef = solve_triangular(r, q.T @ np.asarray(T[idx], dtype=np.float64))
        out[j] = coef[1 + d:].T * w
    return out


def local_pca_frames(X: np.ndarray, neigh: np.ndarray, d: int) -> np.ndarray:
    """(b, D, d) top-d principal directions of each anchor's neighbourhood."""
    out = np.zeros((len(neigh), X.shape[1], d))
    for i, idx in enumerate(neigh):
        P = X[idx] - X[idx].mean(axis=0)
        out[i] = np.linalg.svd(P, full_matrices=False)[2][:d].T
    return out
