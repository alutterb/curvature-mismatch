"""Within-ball curvature witness of the affine witness experiment (spec docs/superpowers/specs/2026-10-20-affine-
witness-design.md, Amendment 1, A1; plan docs/superpowers/plans/2026-10-23-affine-witness-amendment1-plan.md, D2-D5).

On the operator's ball a, c_a = R_a^-1 Q_a^T F[rows_a] / sqrt(n_A) is the least-squares fit of F on phi_a = [1, u/r_a,
quadratic] over the ball's discovery rows (the stored QR of phi_a / sqrt(n_A)). Its quadratic block c_a^q, residualised
on the ball's own tangent level and slope (Gamma_a = R11^-1 R12, Frisch-Waugh-Lovell), gives g_a(x) = w_a(x) . c_a^q
with w_a(x) = phi_a^q(x) - Gamma_a^T phi_a^{<=1}(x). f_Q is the mean of g_a over the eligible balls holding x, 0 in
none; f_L is the mean of the full fit phi_a(x) . c_a, and f_aff = f_L - f_Q. Since (T_A F)_a = sqrt(pi_a) r_a^-2 E2 c_a,
a stacked field maps back to quadratic coefficients by c_a^q = r_a^2 pi_a^-1/2 (field_a / e), e the E2 diagonal."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from curvyprobes.geometry.witness_operator import Operator, _qr


def _dims(op: Operator) -> Tuple[int, int, int]:
    d = op.Q.shape[2]
    m = op.G2.shape[1]
    p = op.G2.shape[2]
    if p != 1 + d + m:
        raise ValueError(f"design has {p} columns, expected 1 + d + m = {1 + d + m} (intercept, gradient, quadratic)")
    return d, m, p


def quad_scale(d: int) -> np.ndarray:
    """e (m,): E2's factor on each quadratic coefficient, 1 on the diagonal terms and sqrt 2 off it."""
    iu, ju = np.triu_indices(d)
    return np.where(iu == ju, 1.0, np.sqrt(2.0))


def local_coefs(op: Operator, F: np.ndarray) -> np.ndarray:
    """(b, p, t): c_a = R_a^-1 Q_a^T F[rows_a] / sqrt(n_A) per eligible anchor, 0 for the others."""
    _, _, p = _dims(op)
    F = np.asarray(F, dtype=np.float64)
    if F.ndim == 1:
        F = F[:, None]
    out = np.zeros((op.Q.shape[0], p, F.shape[1]))
    for a in np.flatnonzero(op.eligible).tolist():
        qf, rf = _qr(op, a)
        out[a] = sla.solve_triangular(rf, qf.T @ F[op.rows[a]]) / np.sqrt(op.n_A)
    return out


def level_slope_maps(op: Operator) -> np.ndarray:
    """Gamma (b, 1+d, m): the least-squares map of the quadratic columns on [1, u/r_a] over each ball's discovery rows,
    R11^-1 R12 from the stored QR; 0 for ineligible anchors."""
    d, m, _ = _dims(op)
    k = 1 + d
    out = np.zeros((op.Q.shape[0], k, m))
    for a in np.flatnonzero(op.eligible).tolist():
        _, rf = _qr(op, a)
        out[a] = sla.solve_triangular(rf[:k, :k], rf[:k, k:])
    return out


def row_weights(op: Operator, Gamma: np.ndarray, a: int, X: np.ndarray) -> np.ndarray:
    """w_a at rows X (n, m): phi_a^q - phi_a^{<=1} Gamma_a, so g_a = w_a . c_a^q."""
    d, _, _ = _dims(op)
    P = op.phi(a, np.asarray(X, dtype=np.float64))
    return np.asarray(P[:, 1 + d :] - P[:, : 1 + d] @ Gamma[a])


def coverage(op: Operator, S_new: sp.csr_matrix) -> np.ndarray:
    """(n,): number of eligible balls holding each row."""
    return np.asarray(sp.csr_matrix(S_new).T @ op.eligible.astype(np.float64))


def fq_matrix(op: Operator, Gamma: np.ndarray, X_new: np.ndarray, S_new: sp.csr_matrix) -> sp.csr_matrix:
    """K_Q (n, b*m): f_Q = K_Q @ c^q.ravel(), row i holding w_a(x_i) / n_cov(x_i) in block a for every eligible ball a
    with x_i in it; a row in no ball is empty (score 0)."""
    _, m, _ = _dims(op)
    X_new = np.asarray(X_new, dtype=np.float64)
    S_new = sp.csr_matrix(S_new)
    ncov = coverage(op, S_new)
    vals: List[np.ndarray] = []
    rr: List[np.ndarray] = []
    cc: List[np.ndarray] = []
    for a in np.flatnonzero(op.eligible).tolist():
        cols = S_new.indices[S_new.indptr[a] : S_new.indptr[a + 1]]
        if cols.size:
            vals.append((row_weights(op, Gamma, a, X_new[cols]) / ncov[cols][:, None]).ravel())
            rr.append(np.repeat(cols, m))
            cc.append(np.tile(a * m + np.arange(m), cols.size))
    shape = (X_new.shape[0], op.Q.shape[0] * m)
    if not vals:
        return sp.csr_matrix(shape)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rr), np.concatenate(cc))), shape=shape)


def local_scores(
    op: Operator, Gamma: np.ndarray, coefs: np.ndarray, X_new: np.ndarray, S_new: sp.csr_matrix
) -> Dict[str, np.ndarray]:
    """Direct evaluation from coefs (b, p) of one target: f_Q (mean of g_a), f_L (mean of phi_a . c_a), f_aff =
    f_L - f_Q over the eligible balls holding each row, 0 in none; and n_cov."""
    d, _, _ = _dims(op)
    X_new = np.asarray(X_new, dtype=np.float64)
    S_new = sp.csr_matrix(S_new)
    n = X_new.shape[0]
    fq, fl = np.zeros(n), np.zeros(n)
    for a in np.flatnonzero(op.eligible).tolist():
        cols = S_new.indices[S_new.indptr[a] : S_new.indptr[a + 1]]
        if cols.size:
            fq[cols] += row_weights(op, Gamma, a, X_new[cols]) @ coefs[a, 1 + d :]
            fl[cols] += op.phi(a, X_new[cols]) @ coefs[a]
    ncov = coverage(op, S_new)
    den = np.where(ncov > 0, ncov, 1.0)
    fq, fl = np.where(ncov > 0, fq / den, 0.0), np.where(ncov > 0, fl / den, 0.0)
    return {"fQ": fq, "fL": fl, "faff": fl - fq, "n_cov": ncov}


def coef_from_field(op: Operator, field: np.ndarray) -> np.ndarray:
    """(b, m): quadratic coefficients c_a^q = r_a^2 pi_a^-1/2 (field_a / e) of a stacked (b*m,) Hessian-block field
    (the inverse of apply's map-back); 0 for ineligible anchors."""
    d, m, _ = _dims(op)
    F = np.asarray(field, dtype=np.float64).reshape(-1, m)
    scale = np.where(op.pi > 0, op.r**2 / np.sqrt(np.where(op.pi > 0, op.pi, 1.0)), 0.0)
    return np.asarray(scale[:, None] * F / quad_scale(d)[None, :])


def field_from_coef(op: Operator, cq: np.ndarray) -> np.ndarray:
    """The stacked (b*m,) Hessian-block field sqrt(pi_a) r_a^-2 (e o c_a^q) of quadratic coefficients (b, m), the inverse
    of coef_from_field; (T_A F)_a for c^q from local_coefs(op, F)."""
    e = quad_scale(op.Q.shape[2])
    return np.asarray((np.sqrt(op.pi)[:, None] * op.r[:, None] ** -2.0 * cq * e[None, :]).ravel())


def ball_designs(
    op: Operator, X_new: np.ndarray, S_new: sp.csr_matrix
) -> List[Optional[Tuple[np.ndarray, np.ndarray]]]:
    """Per eligible anchor, (rows of X_new in the ball, phi_a at them); None for ineligible anchors or empty balls.
    Built once so repeated local fits on new rows (the misfit-free variance) do not rebuild phi_a."""
    X_new = np.asarray(X_new, dtype=np.float64)
    S_new = sp.csr_matrix(S_new)
    out: List[Optional[Tuple[np.ndarray, np.ndarray]]] = [None] * op.Q.shape[0]
    for a in np.flatnonzero(op.eligible).tolist():
        cols = S_new.indices[S_new.indptr[a] : S_new.indptr[a + 1]]
        if cols.size:
            out[a] = (cols, op.phi(a, X_new[cols]))
    return out
