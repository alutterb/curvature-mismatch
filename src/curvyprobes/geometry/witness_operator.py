"""The common local quadratic operator of the affine witness experiment (spec
docs/superpowers/specs/2026-10-20-affine-witness-design.md; handoff docs/superpowers/notes/2026-10-20-affine-witness-
handoff.md, sections 2-4). numpy, scipy and sklearn only.

At anchor a: u = Q_a^T (x - x_a) in the orthonormal frame of the decoder tangent, the basis phi_a = quad_design(u / r_a)
(the 1/r_a scaling is for conditioning; E2 and E1 map back, so the Hessian block is H of 0.5 u^T H u in unscaled u),
the kernel omega_a = 1 inside the Euclidean ball of radius r_a. With M_a = (1/n_A) sum_{i in A} omega_a phi_a phi_a^T,
k_a(x) = sqrt(pi_a) E2 M_a^-1 omega_a(x) phi_a(x) and T_A f = (1/n_A) sum_i k(x_i) f_i (handoff eq. 1). On sample rows
T_A is applied through the QR of phi_a / sqrt(n_A) (error ~ eps cond(phi_a)); the explicit G2 = sqrt(pi_a) E2 M_a^-1 is
used only to evaluate k at new rows. Stacked fields are (b*m,) in anchor-major order."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from curvyprobes.geometry.algebra import quad_design


CHUNK_ROWS = 4096
MEMBERSHIP_SLACK = 1e-9  # relative slack on r^2, so the k-th neighbour that defines r_a stays inside its own ball


def _m(d: int) -> int:
    return d * (d + 1) // 2


def hessian_selector(d: int) -> np.ndarray:
    """E2 (m, 1+d+m): the quadratic coefficients of quad_design, off-diagonals times sqrt 2 (sym_flatten order)."""
    m = _m(d)
    iu, ju = np.triu_indices(d)
    E = np.zeros((m, 1 + d + m))
    E[np.arange(m), 1 + d + np.arange(m)] = np.where(iu == ju, 1.0, np.sqrt(2.0))
    return E


def gradient_selector(d: int) -> np.ndarray:
    """E1 (d, 1+d+m): the linear coefficients of quad_design."""
    E = np.zeros((d, 1 + d + _m(d)))
    E[np.arange(d), 1 + np.arange(d)] = 1.0
    return E


def _selectors(d: int, p: int) -> Tuple[np.ndarray, np.ndarray]:
    """E2 and E1 for a design with p columns whose last m are the quadratic block and the d before it the gradient
    (quad_design has p = 1+d+m; a design without the intercept, as in the broken-operator control test, has d+m)."""
    m = _m(d)
    E2 = np.zeros((m, p))
    E1 = np.zeros((d, p))
    iu, ju = np.triu_indices(d)
    E2[np.arange(m), p - m + np.arange(m)] = np.where(iu == ju, 1.0, np.sqrt(2.0))
    E1[np.arange(d), p - m - d + np.arange(d)] = 1.0
    return E2, E1


def knn_distances(X_ref: np.ndarray, anchor_x: np.ndarray, ks: Tuple[int, ...]) -> np.ndarray:
    """(b, len(ks)): Euclidean distance from each anchor to its k-th nearest row of X_ref (a row equal to the anchor
    counts as its first neighbour)."""
    from sklearn.neighbors import NearestNeighbors

    dist, _ = NearestNeighbors(n_neighbors=max(ks)).fit(X_ref).kneighbors(anchor_x)
    return np.asarray(dist[:, [k - 1 for k in ks]], dtype=np.float64)


def ball_radii(X_ref: np.ndarray, anchor_x: np.ndarray, k: int) -> np.ndarray:
    """(b,): distance to the k-th nearest row of X_ref, the anchor itself included when it is a row of X_ref."""
    return knn_distances(X_ref, anchor_x, (k,))[:, 0]


def membership(X: np.ndarray, anchor_x: np.ndarray, r: np.ndarray) -> sp.csr_matrix:
    """(b, n) 0/1 float64: row i of X is in ball a when |x_i - x_a|^2 <= r_a^2 (1 + MEMBERSHIP_SLACK)."""
    X = np.asarray(X, dtype=np.float64)
    a2 = (anchor_x**2).sum(1)
    lim = (r**2) * (1.0 + MEMBERSHIP_SLACK)
    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    for s in range(0, X.shape[0], CHUNK_ROWS):
        Xc = X[s : s + CHUNK_ROWS]
        d2 = np.maximum((Xc**2).sum(1)[None, :] + a2[:, None] - 2.0 * anchor_x @ Xc.T, 0.0)
        ia, ic = np.nonzero(d2 <= lim[:, None])
        rows.append(ia)
        cols.append(ic + s)
    ra = np.concatenate(rows) if rows else np.zeros(0, int)
    ca = np.concatenate(cols) if cols else np.zeros(0, int)
    return sp.csr_matrix((np.ones(ra.size), (ra, ca)), shape=(anchor_x.shape[0], X.shape[0]))


@dataclass
class Operator:
    anchor_x: np.ndarray  # (b, D)
    Q: np.ndarray  # (b, D, d) orthonormal tangent frames
    r: np.ndarray  # (b,) ball radii
    rows: List[np.ndarray]  # ball rows of X_A per anchor
    QR: List[Optional[Tuple[np.ndarray, np.ndarray]]]  # thin QR of phi_a / sqrt(n_A), None when too few rows
    S_A: sp.csr_matrix  # (b, n_A) membership
    G2: np.ndarray  # (b, m, p) sqrt(pi_a) E2 M_a^-1 with the 1/r_a^2 map-back; 0 for ineligible anchors
    G1: np.ndarray  # (b, d, p) sqrt(pi_a) E1 M_a^-1 with the 1/r_a map-back
    pi: np.ndarray  # (b,) 1/#eligible, 0 for ineligible
    eligible: np.ndarray  # (b,) bool
    cond: np.ndarray  # (b,) cond(phi_a / sqrt(n_A)); inf when too few rows
    count: np.ndarray  # (b,) rows of X_A in the ball
    n_A: int
    design: Callable[[np.ndarray], np.ndarray] = quad_design

    def phi(self, a: int, X: np.ndarray) -> np.ndarray:
        """phi_a at rows X (unscaled by n_A): design(Q_a^T (x - x_a) / r_a)."""
        return self.design(((X - self.anchor_x[a][None, :]) @ self.Q[a]) / self.r[a])


def _qr(op: Operator, a: int) -> Tuple[np.ndarray, np.ndarray]:
    qr = op.QR[a]
    if qr is None:
        raise ValueError(f"anchor {a} has no factorisation (too few rows in its ball)")
    return qr


def build_operator(
    X_A: np.ndarray,
    anchor_x: np.ndarray,
    Q: np.ndarray,
    r: np.ndarray,
    extra_ok: np.ndarray,
    cond_max: float = 1e10,
    min_rows: Optional[int] = None,
    design: Callable[[np.ndarray], np.ndarray] = quad_design,
) -> Operator:
    """The operator on the row set A (X_A already centred if the caller centres): per anchor the thin QR of
    phi_a / sqrt(n_A), its condition number, and G2, G1 by two triangular solves (never an explicit inverse).
    Eligible = rows in ball >= min_rows (default 2 (1+d+m)) and extra_ok and cond <= cond_max; pi = 1/#eligible."""
    X_A = np.asarray(X_A, dtype=np.float64)
    b, _, d = Q.shape
    m = _m(d)
    n_A = X_A.shape[0]
    min_rows = 2 * (1 + d + m) if min_rows is None else min_rows
    S = membership(X_A, anchor_x, r)
    rows = [S.indices[S.indptr[a] : S.indptr[a + 1]] for a in range(b)]
    count = np.array([len(rw) for rw in rows])
    p = design(np.zeros((1, d))).shape[1]
    E2, E1 = _selectors(d, p)
    QR: List[Optional[Tuple[np.ndarray, np.ndarray]]] = []
    cond = np.full(b, np.inf)
    zeros_b = np.zeros(b)
    op = Operator(
        anchor_x,
        Q,
        r,
        rows,
        QR,
        S,
        np.zeros((b, m, p)),
        np.zeros((b, d, p)),
        zeros_b,
        zeros_b > 0,
        cond,
        count,
        n_A,
        design,
    )
    for a in range(b):
        if count[a] < min_rows:
            QR.append(None)
            continue
        qf, rf = np.linalg.qr(op.phi(a, X_A[rows[a]]) / np.sqrt(n_A))
        sv = np.linalg.svd(rf, compute_uv=False)
        cond[a] = sv[0] / sv[-1] if sv[-1] > 0 else np.inf
        QR.append((qf, rf))
    eligible = (count >= min_rows) & np.asarray(extra_ok, bool) & (cond <= cond_max)
    op.eligible = eligible
    op.pi = np.where(eligible, 1.0 / max(int(eligible.sum()), 1), 0.0)
    for a in np.flatnonzero(eligible).tolist():
        _, rf = _qr(op, a)
        for E, out, scale in ((E2, op.G2, op.r[a] ** -2), (E1, op.G1, op.r[a] ** -1)):
            Y = sla.solve_triangular(rf, E.T, trans="T")
            out[a] = np.sqrt(op.pi[a]) * scale * sla.solve_triangular(rf, Y).T
    return op


def apply(op: Operator, F: np.ndarray, block: Literal["hess", "grad"] = "hess") -> np.ndarray:
    """T_A F per anchor, (b, m or d, t): coef = R^-1 (Q^T F[rows_a] / sqrt(n_A)), then sqrt(pi_a) E coef with the r_a
    map-back; equal to (1/n_A) sum_{i in ball a} G phi_a(x_i) F_i. Zero for ineligible anchors."""
    F = np.asarray(F, dtype=np.float64)
    if F.ndim == 1:
        F = F[:, None]
    b, _, d = op.Q.shape
    p = op.G2.shape[2]
    E2, E1 = _selectors(d, p)
    E, scale = (E2, op.r**-2.0) if block == "hess" else (E1, op.r**-1.0)
    out = np.zeros((b, E.shape[0], F.shape[1]))
    for a in np.flatnonzero(op.eligible).tolist():
        qf, rf = _qr(op, a)
        coef = sla.solve_triangular(rf, qf.T @ F[op.rows[a]]) / np.sqrt(op.n_A)
        out[a] = np.sqrt(op.pi[a]) * scale[a] * (E @ coef)
    return out


def stacked(field: np.ndarray) -> np.ndarray:
    """(b, m, t) -> (b*m, t), anchor-major."""
    return field.reshape(field.shape[0] * field.shape[1], field.shape[2])


def evaluate(op: Operator, C: np.ndarray, X_new: np.ndarray, S_new: sp.csr_matrix) -> np.ndarray:
    """<C, k(x)> = sum_a omega_a(x) (G2_a^T C_a) . phi_a(x) at the rows of X_new (0 for a row in no ball)."""
    X_new = np.asarray(X_new, dtype=np.float64)
    out = np.zeros(X_new.shape[0])
    S_new = sp.csr_matrix(S_new)
    for a in np.flatnonzero(op.eligible).tolist():
        cols = S_new.indices[S_new.indptr[a] : S_new.indptr[a + 1]]
        if cols.size:
            out[cols] += op.phi(a, X_new[cols]) @ (op.G2[a].T @ C[a])
    return out


def column_space(B: np.ndarray, multiplier: float = 1.0) -> Dict[str, Any]:
    """Orthonormal basis of B's numerical column space by thin SVD, tol = multiplier max(B.shape) eps s_0, with a
    column-pivoted QR cross-check: its rank at the same relative tolerance and the largest principal-angle sine."""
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


def project(QB: np.ndarray, h: np.ndarray, delta: np.ndarray) -> Dict[str, np.ndarray]:
    """U = (I - Q Q^T) h, V = Q Q^T delta (handoff eq. 3)."""
    return {"U": h - QB @ (QB.T @ h), "V": QB @ (QB.T @ delta)}


def anchor_terms(U: np.ndarray, V: np.ndarray, pi: np.ndarray, m: int) -> Dict[str, np.ndarray]:
    """Per anchor, without the sqrt(pi_a) stacking factor (handoff eq. 11): A = |U_a|^2, C = |V_a|^2,
    J = 2 <U_a, V_a>, D = |U_a + V_a|^2; zero for ineligible anchors."""
    Ua = U.reshape(-1, m)
    Va = V.reshape(-1, m)
    inv = np.where(pi > 0, 1.0 / np.where(pi > 0, pi, 1.0), 0.0)
    return {
        "A": (Ua**2).sum(1) * inv,
        "C": (Va**2).sum(1) * inv,
        "J": 2.0 * (Ua * Va).sum(1) * inv,
        "D": ((Ua + Va) ** 2).sum(1) * inv,
    }


def noise_projector(op: Operator, QB: np.ndarray) -> np.ndarray:
    """P2 (b, n_A): |((I - Q_B Q_B^T) k(x_i))_a|^2 (spec: N_a; plan ruling R8). k(x_i) is rebuilt from the stored QR:
    on ball rows phi_a / sqrt(n_A) = Q_phi R_phi, so K_a = G2_a phi_a^T = sqrt(n_A) G2_a R^T Q_phi^T."""
    b, m = op.G2.shape[0], op.G2.shape[1]
    r = QB.shape[1]
    K: List[Optional[np.ndarray]] = [None] * b
    R = np.zeros((r, op.n_A))
    for a in np.flatnonzero(op.eligible).tolist():
        qf, rf = _qr(op, a)
        K[a] = np.sqrt(op.n_A) * (op.G2[a] @ rf.T) @ qf.T
        R[:, op.rows[a]] += QB[a * m : (a + 1) * m].T @ K[a]
    P2 = np.zeros((b, op.n_A))
    for a in np.flatnonzero(op.eligible).tolist():
        P = -(QB[a * m : (a + 1) * m] @ R)
        P[:, op.rows[a]] += np.asarray(K[a])
        P2[a] = (P**2).sum(0)
    return P2


def noise_energy(P2: np.ndarray, pi: np.ndarray, n_A: int, resid: np.ndarray) -> np.ndarray:
    """N_a = sum_i resid_i^2 P2[a, i] / (n_A^2 pi_a), 0 for ineligible anchors."""
    inv = np.where(pi > 0, 1.0 / np.where(pi > 0, pi, 1.0), 0.0)
    return np.asarray((P2 @ (np.asarray(resid, dtype=np.float64) ** 2)) * inv / n_A**2)


def kernel_matrix(op: Operator, X_new: np.ndarray, S_new: sp.csr_matrix) -> sp.csr_matrix:
    """k at the rows of X_new as a sparse (n, b*m) matrix, so <C, k(x)> = K @ C.ravel() (the same values as evaluate,
    for many coefficient vectors at once)."""
    X_new = np.asarray(X_new, dtype=np.float64)
    S_new = sp.csr_matrix(S_new)
    m = op.G2.shape[1]
    blocks = []
    for a in np.flatnonzero(op.eligible).tolist():
        cols = S_new.indices[S_new.indptr[a] : S_new.indptr[a + 1]]
        if cols.size:
            vals = op.phi(a, X_new[cols]) @ op.G2[a].T  # (n_a, m)
            rr = np.repeat(cols, m)
            cc = np.tile(a * m + np.arange(m), cols.size)
            blocks.append((vals.ravel(), rr, cc))
    if not blocks:
        return sp.csr_matrix((X_new.shape[0], op.G2.shape[0] * m))
    v = np.concatenate([b[0] for b in blocks])
    r = np.concatenate([b[1] for b in blocks])
    c = np.concatenate([b[2] for b in blocks])
    return sp.csr_matrix((v, (r, c)), shape=(X_new.shape[0], op.G2.shape[0] * m))
