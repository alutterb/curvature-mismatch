"""The common local quadratic operator of the affine witness experiment. numpy, scipy and sklearn only.

At anchor a: u = Q_a^T (x - x_a) in the orthonormal frame of the decoder tangent, the basis phi_a = quad_design(u / r_a)
(the 1/r_a scaling is for conditioning; E2 and E1 map back, so the Hessian block is H of 0.5 u^T H u in unscaled u),
the kernel omega_a = 1 inside the Euclidean ball of radius r_a. With M_a = (1/n_A) sum_{i in A} omega_a phi_a phi_a^T,
k_a(x) = sqrt(pi_a) E2 M_a^-1 omega_a(x) phi_a(x) and T_A f = (1/n_A) sum_i k(x_i) f_i (handoff eq. 1). On sample rows
T_A is applied through the QR of phi_a / sqrt(n_A) (error ~ eps cond(phi_a)); the explicit G2 = sqrt(pi_a) E2 M_a^-1 is
used only to evaluate k at new rows. Stacked fields are (b*m,) in anchor-major order.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from curvyprobes.geometry.algebra import quad_design
from curvyprobes.geometry.ii_spectrum import sym_weights


CHUNK_ROWS = 4096
MEMBERSHIP_SLACK = 1e-9  # relative slack on r^2, so the k-th neighbour that defines r_a stays inside its own ball


def _m(d: int) -> int:
    return d * (d + 1) // 2


def _selectors(d: int, p: int) -> tuple[np.ndarray, np.ndarray]:
    """E2 (m, p) and E1 (d, p) for a design whose last m columns are the quadratic block and the d before it the
    gradient (quad_design: p = 1 + d + m; a design without the intercept has p = d + m)."""
    m = _m(d)
    E2, E1 = np.zeros((m, p)), np.zeros((d, p))
    E2[np.arange(m), p - m + np.arange(m)] = sym_weights(d)
    E1[np.arange(d), p - m - d + np.arange(d)] = 1.0
    return E2, E1


def hessian_selector(d: int) -> np.ndarray:
    """E2: the quadratic coefficients of quad_design, off-diagonals times sqrt 2, in sym_flatten order."""
    return _selectors(d, 1 + d + _m(d))[0]


def gradient_selector(d: int) -> np.ndarray:
    """E1: the gradient coefficients of quad_design."""
    return _selectors(d, 1 + d + _m(d))[1]


def knn_distances(X_ref: np.ndarray, anchor_x: np.ndarray, ks: tuple[int, ...]) -> np.ndarray:
    """(b, len(ks)) distance from each anchor to its k-th nearest row of X_ref (a row equal to the anchor counts as its
    first neighbour)."""
    from sklearn.neighbors import NearestNeighbors

    dist = NearestNeighbors(n_neighbors=max(ks)).fit(X_ref).kneighbors(anchor_x)[0]
    return np.asarray(dist[:, [k - 1 for k in ks]], dtype=np.float64)


def ball_radii(X_ref: np.ndarray, anchor_x: np.ndarray, k: int) -> np.ndarray:
    return knn_distances(X_ref, anchor_x, (k,))[:, 0]


def membership(X: np.ndarray, anchor_x: np.ndarray, r: np.ndarray) -> sp.csr_matrix:
    """(b, n) 0/1: row i is in ball a when |x_i - x_a|^2 <= r_a^2 (1 + MEMBERSHIP_SLACK)."""
    X = np.asarray(X, dtype=np.float64)
    a2 = (anchor_x**2).sum(1)
    lim = (r**2) * (1.0 + MEMBERSHIP_SLACK)
    rows, cols = [np.zeros(0, dtype=np.intp)], [np.zeros(0, dtype=np.intp)]
    for s in range(0, X.shape[0], CHUNK_ROWS):
        Xc = X[s:s + CHUNK_ROWS]
        d2 = np.maximum((Xc**2).sum(1)[None, :] + a2[:, None] - 2.0 * anchor_x @ Xc.T, 0.0)
        ia, ic = np.nonzero(d2 <= lim[:, None])
        rows.append(ia)
        cols.append(ic + s)
    row, col = np.concatenate(rows), np.concatenate(cols)
    return sp.csr_matrix((np.ones(row.size), (row, col)), shape=(anchor_x.shape[0], X.shape[0]))


@dataclass
class Operator:
    anchor_x: np.ndarray  # (b, D)
    Q: np.ndarray  # (b, D, d) orthonormal tangent frames
    r: np.ndarray  # (b,) ball radii
    rows: list[np.ndarray]  # ball rows of X_A per anchor
    QR: list[tuple[np.ndarray, np.ndarray] | None]  # thin QR of phi_a / sqrt(n_A), None when too few rows
    S_A: sp.csr_matrix  # (b, n_A) membership
    G2: np.ndarray  # (b, m, p) sqrt(pi_a) E2 M_a^-1 with the 1/r_a^2 map-back, 0 for ineligible
    G1: np.ndarray  # (b, d, p) sqrt(pi_a) E1 M_a^-1 with the 1/r_a map-back, 0 for ineligible
    pi: np.ndarray  # (b,) 1/#eligible, 0 for ineligible
    eligible: np.ndarray  # (b,) bool
    cond: np.ndarray  # (b,) cond(phi_a / sqrt(n_A)), inf when too few rows
    count: np.ndarray  # (b,) rows of X_A in the ball
    n_A: int
    design: Callable[[np.ndarray], np.ndarray] = quad_design

    def phi(self, a: int, X: np.ndarray) -> np.ndarray:
        """phi_a at rows X (unscaled by n_A)."""
        return self.design(((X - self.anchor_x[a][None, :]) @ self.Q[a]) / self.r[a])


def _qr(op: Operator, a: int) -> tuple[np.ndarray, np.ndarray]:
    qr = op.QR[a]
    if qr is None:
        raise ValueError(f"anchor {a} has no factorisation (too few rows in its ball)")
    return qr


def build_operator(X_A: np.ndarray, anchor_x: np.ndarray, Q: np.ndarray, r: np.ndarray, extra_ok: np.ndarray,
                   cond_max: float = 1e10, min_rows: int | None = None,
                   design: Callable[[np.ndarray], np.ndarray] = quad_design) -> Operator:
    """The operator on row set A (X_A already centred if the caller centres)."""
    X_A = np.asarray(X_A, dtype=np.float64)
    b, _, d = Q.shape
    m = _m(d)
    n_A = X_A.shape[0]
    if min_rows is None:
        min_rows = 2 * (1 + d + m)
    S = membership(X_A, anchor_x, r)
    rows = [S.indices[S.indptr[a]:S.indptr[a + 1]] for a in range(b)]
    count = np.array([len(rw) for rw in rows])
    p = design(np.zeros((1, d))).shape[1]
    E2, E1 = _selectors(d, p)
    op = Operator(anchor_x, Q, r, rows, [None] * b, S, np.zeros((b, m, p)), np.zeros((b, d, p)), np.zeros(b),
                  np.zeros(b, dtype=bool), np.full(b, np.inf), count, n_A, design)
    for a in range(b):
        if count[a] < min_rows:
            continue
        qf, rf = np.linalg.qr(op.phi(a, X_A[rows[a]]) / np.sqrt(n_A))
        op.QR[a] = (qf, rf)
        sv = np.linalg.svd(rf, compute_uv=False)
        op.cond[a] = sv[0] / sv[-1] if sv[-1] > 0 else np.inf
    op.eligible = (count >= min_rows) & np.asarray(extra_ok, dtype=bool) & (op.cond <= cond_max)
    op.pi = np.where(op.eligible, 1.0 / max(int(op.eligible.sum()), 1), 0.0)
    for a in np.flatnonzero(op.eligible).tolist():
        _, rf = _qr(op, a)
        for E, out, scale in ((E2, op.G2, r[a] ** -2), (E1, op.G1, r[a] ** -1)):
            Y = sla.solve_triangular(rf, E.T, trans="T")
            out[a] = np.sqrt(op.pi[a]) * scale * sla.solve_triangular(rf, Y).T
    return op


def _as_columns(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, dtype=np.float64)
    return F[:, None] if F.ndim == 1 else F


def apply(op: Operator, F: np.ndarray, block: Literal["hess", "grad"] = "hess") -> np.ndarray:
    """T_A F per anchor, (b, m or d, t): equal to (1/n_A) sum_{i in ball a} G phi_a(x_i) F_i; zero for ineligible."""
    F = _as_columns(F)
    d = op.Q.shape[2]
    E2, E1 = _selectors(d, op.G2.shape[2])
    E, scale = (E2, op.r**-2.0) if block == "hess" else (E1, op.r**-1.0)
    out = np.zeros((op.Q.shape[0], E.shape[0], F.shape[1]))
    for a in np.flatnonzero(op.eligible).tolist():
        qf, rf = _qr(op, a)
        coef = sla.solve_triangular(rf, qf.T @ F[op.rows[a]]) / np.sqrt(op.n_A)
        out[a] = np.sqrt(op.pi[a]) * scale[a] * (E @ coef)
    return out


def stacked(field: np.ndarray) -> np.ndarray:
    """(b, m, t) -> (b*m, t), anchor-major."""
    return field.reshape(field.shape[0] * field.shape[1], field.shape[2])


def ball_columns(op: Operator, S_new: Any) -> Iterator[tuple[int, np.ndarray]]:
    """(a, cols) for each eligible anchor a (ascending) whose ball holds the rows cols of S_new; empty balls skipped."""
    S_new = sp.csr_matrix(S_new)
    for a in np.flatnonzero(op.eligible).tolist():
        cols = S_new.indices[S_new.indptr[a]:S_new.indptr[a + 1]]
        if cols.size:
            yield int(a), cols


def block_matrix(blocks: list[tuple[int, np.ndarray, np.ndarray]], n: int, b: int, m: int) -> sp.csr_matrix:
    """(n, b*m) sparse matrix from (a, cols, values (len(cols), m)) blocks: row cols[i] holds values[i] in block a."""
    if not blocks:
        return sp.csr_matrix((n, b * m))
    v = np.concatenate([vals.ravel() for _, _, vals in blocks])
    r = np.concatenate([np.repeat(cols, m) for _, cols, _ in blocks])
    c = np.concatenate([np.tile(a * m + np.arange(m), cols.size) for a, cols, _ in blocks])
    return sp.csr_matrix((v, (r, c)), shape=(n, b * m))


def evaluate(op: Operator, C: np.ndarray, X_new: np.ndarray, S_new: Any) -> np.ndarray:
    """<C, k(x)> = sum_a omega_a(x) (G2_a^T C_a) . phi_a(x) at the rows of X_new (0 for a row in no ball)."""
    X_new = np.asarray(X_new, dtype=np.float64)
    out = np.zeros(X_new.shape[0])
    for a, cols in ball_columns(op, S_new):
        out[cols] += op.phi(a, X_new[cols]) @ (op.G2[a].T @ C[a])
    return out


def column_space(B: np.ndarray, multiplier: float = 1.0) -> dict[str, Any]:
    """Orthonormal basis of B's numerical column space by thin SVD, with a column-pivoted QR cross-check."""
    Us, s, _ = np.linalg.svd(B, full_matrices=False)
    tol = multiplier * max(B.shape) * np.finfo(float).eps * (s[0] if s.size else 0.0)
    rank = int((s > tol).sum())
    Qs = Us[:, :rank]
    Qq, Rq, _ = sla.qr(B, mode="economic", pivoting=True)
    dg = np.abs(np.diag(Rq))
    qr_rank = int((dg > multiplier * max(B.shape) * np.finfo(float).eps * (dg[0] if dg.size else 0.0)).sum())
    gap = float("nan")
    if qr_rank == rank:
        Qr = Qq[:, :qr_rank]
        gap = float(np.linalg.norm(Qr - Qs @ (Qs.T @ Qr), 2)) if rank else 0.0
    return {"Q": Qs, "s": s, "rank": rank, "tol": float(tol), "qr_rank": qr_rank, "qr_subspace_gap": gap}


def project(QB: np.ndarray, h: np.ndarray, delta: np.ndarray) -> dict[str, np.ndarray]:
    """U = (I - Q_B Q_B^T) h and V = Q_B Q_B^T delta (handoff eq. 3)."""
    return {"U": h - QB @ (QB.T @ h), "V": QB @ (QB.T @ delta)}


def _inv_pi(pi: np.ndarray) -> np.ndarray:
    return np.where(pi > 0, 1.0 / np.where(pi > 0, pi, 1.0), 0.0)


def anchor_terms(U: np.ndarray, V: np.ndarray, pi: np.ndarray, m: int) -> dict[str, np.ndarray]:
    """Per-anchor terms without the sqrt(pi_a) stacking factor (handoff eq. 11), zero for ineligible."""
    Ua, Va = U.reshape(-1, m), V.reshape(-1, m)
    inv = _inv_pi(pi)
    return {
        "A": (Ua**2).sum(1) * inv,
        "C": (Va**2).sum(1) * inv,
        "J": 2.0 * (Ua * Va).sum(1) * inv,
        "D": ((Ua + Va) ** 2).sum(1) * inv,
    }


def noise_projector(op: Operator, QB: np.ndarray) -> np.ndarray:
    """P2 (b, n_A) with P2[a, i] = |((I - Q_B Q_B^T) k(x_i))_a|^2 (spec: N_a; plan ruling R8).

    k(x_i) is rebuilt from the stored QR: on ball rows phi_a / sqrt(n_A) = Q_phi R_phi, so
    K_a = G2_a phi_a^T = sqrt(n_A) G2_a R^T Q_phi^T.
    """
    b, m = op.G2.shape[:2]
    R = np.zeros((QB.shape[1], op.n_A))
    K = {}
    eligible = np.flatnonzero(op.eligible).tolist()
    for a in eligible:
        qf, rf = _qr(op, a)
        K[a] = np.sqrt(op.n_A) * (op.G2[a] @ rf.T) @ qf.T
        R[:, op.rows[a]] += QB[a * m:(a + 1) * m].T @ K[a]
    P2 = np.zeros((b, op.n_A))
    for a in eligible:
        P = -(QB[a * m:(a + 1) * m] @ R)
        P[:, op.rows[a]] += K[a]
        P2[a] = (P**2).sum(0)
    return P2


def noise_energy(P2: np.ndarray, pi: np.ndarray, n_A: int, resid: np.ndarray) -> np.ndarray:
    """N_a = sum_i resid_i^2 P2[a, i] / (n_A^2 pi_a), 0 for ineligible."""
    return np.asarray((P2 @ (np.asarray(resid, dtype=np.float64) ** 2)) * _inv_pi(pi) / n_A**2)


def kernel_matrix(op: Operator, X_new: np.ndarray, S_new: Any) -> sp.csr_matrix:
    """(n, b*m) sparse K with <C, k(x)> = K @ C.ravel() at the rows of X_new."""
    X_new = np.asarray(X_new, dtype=np.float64)
    b, m = op.G2.shape[:2]
    blocks = [(a, cols, op.phi(a, X_new[cols]) @ op.G2[a].T) for a, cols in ball_columns(op, S_new)]
    return block_matrix(blocks, X_new.shape[0], b, m)
