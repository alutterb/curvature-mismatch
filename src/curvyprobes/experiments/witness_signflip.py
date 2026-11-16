"""Test B of the affine witness experiment as a sign-flip randomisation (spec docs/superpowers/specs/2026-10-20-affine-
witness-design.md, Amendment 1, A2; plan docs/superpowers/plans/2026-10-23-affine-witness-amendment1-plan.md, D1 and
D8-D11): the least-squares discovery residual, the misfit-free local variance control, and the randomisation itself.

H0_B: given X, the least-squares discovery residuals r are independent and symmetric about zero. Each draw flips their
signs, s Rademacher: U* = (I - Q_B Q_B^T) T_A(r o s) and delta* = T_A(r o s) + B(beta_LS - w_tuned), the affine part
held at its observed value (b_fix = h - T_A r - B w_tuned, exact up to the T_A 1 term). A*, C*, J* are recomputed; the
other controls (multiscale, calibration variances, counts, |c_op|, N_a) and the confirmation outcomes stay fixed, so
the test is approximate and control B measures the gap."""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from curvyprobes.experiments.witness_inference import affine_space, partial_rho
from curvyprobes.geometry import witness_operator as wo
from curvyprobes.geometry.witness_operator import Operator


SIGNFLIP_SEED = 20261300
BATCH = 100
LEVEL = 0.0125


def ls_residual(X_A: np.ndarray, y_A: np.ndarray) -> Dict[str, Any]:
    """r = y_A - [1, X_A] beta_LS by np.linalg.lstsq (rcond None, numpy's default), with beta and rank([1, X_A])."""
    Phi = np.column_stack([np.ones(len(y_A)), np.asarray(X_A, dtype=np.float64)])
    beta, _, rank, _ = np.linalg.lstsq(Phi, y_A, rcond=None)
    return {"r": np.asarray(y_A - Phi @ beta), "beta": beta, "rank": int(rank)}


class ResidualMaker:
    """The least-squares residual on [1, X_A] through a rank-revealing orthonormal basis, for many targets."""

    def __init__(self, X_A: np.ndarray) -> None:
        self.aff = affine_space(X_A)

    def resid(self, y: np.ndarray) -> np.ndarray:
        return self.aff.resid(np.asarray(y, dtype=np.float64))


def misfit_free_var(designs: Sequence[Optional[Tuple[np.ndarray, np.ndarray]]], coefs: np.ndarray,
                    y_c: np.ndarray) -> np.ndarray:  # fmt: skip
    """v_a (b,): population variance over ball a's rows of y_c - phi_a . c_a(y_Ac), y_c the label at those rows centred by
    the discovery mean, c_a the ball's discovery fit (witness_local.local_coefs of y_Ac); NaN for a ball with no rows
    (designs from witness_local.ball_designs)."""
    out = np.full(len(designs), np.nan)
    for a, dz in enumerate(designs):
        if dz is not None:
            cols, Phi = dz
            out[a] = float(np.var(y_c[cols] - Phi @ coefs[a]))
    return out


def signflip_fields(op: Operator, QB: np.ndarray, r: np.ndarray, S: np.ndarray,
                    b_fix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """U*, V* (b*m, t) for sign columns S (n_A, t): T = T_A(r o s), U* = (I - QQ^T) T, V* = QQ^T (T + b_fix)."""
    T = wo.stacked(wo.apply(op, np.asarray(r)[:, None] * S))
    p = wo.project(QB, T, T + np.asarray(b_fix)[:, None])
    return p["U"], p["V"]


def _terms(U: np.ndarray, V: np.ndarray, pi: np.ndarray, m: int) -> Dict[str, np.ndarray]:
    """anchor_terms for t columns at once: A, C, J each (b, t)."""
    Ua = U.reshape(-1, m, U.shape[1])
    Va = V.reshape(-1, m, V.shape[1])
    inv = np.where(pi > 0, 1.0 / np.where(pi > 0, pi, 1.0), 0.0)[:, None]
    return {"A": (Ua**2).sum(1) * inv, "C": (Va**2).sum(1) * inv, "J": 2.0 * (Ua * Va).sum(1) * inv}


def _rho(t: Dict[str, np.ndarray], j: int, r2: np.ndarray, Z_fixed: np.ndarray, keep: np.ndarray) -> float:
    Z = np.column_stack([Z_fixed, t["C"][:, j], t["J"][:, j]])
    return partial_rho(t["A"][keep, j], r2[keep], Z[keep])


def signflip_test(op: Operator, QB: np.ndarray, r: np.ndarray, b_fix: np.ndarray, Z_fixed: np.ndarray, r2: np.ndarray,
                  keep: np.ndarray, R: int, key: Tuple[int, ...], level: float = LEVEL,
                  batch: int = BATCH) -> Dict[str, Any]:  # fmt: skip
    """Rank-partial Spearman rho of A_a with the local outcome r2 over anchors in ``keep``, controls Z_fixed (held fixed)
    plus C_a and J_a (recomputed per draw), and its sign-flip reference: R draws in batches, signs from
    SeedSequence(SIGNFLIP_SEED, spawn_key=key + (batch index,)). p = (1 + #{rho* <= rho or rho* NaN}) / (1 + R), so a
    NaN draw counts against rejection; reject iff p <= level."""
    m = op.G2.shape[1]
    keep = np.asarray(keep, bool)
    obs = _terms(*signflip_fields(op, QB, r, np.ones((op.n_A, 1)), b_fix), op.pi, m)
    rho = _rho(obs, 0, r2, Z_fixed, keep)
    draws = np.empty(R)
    for bi, s in enumerate(range(0, R, batch)):
        k = min(batch, R - s)
        rng = np.random.default_rng(np.random.SeedSequence(SIGNFLIP_SEED, spawn_key=tuple(key) + (bi,)))
        S = rng.choice(np.array([-1.0, 1.0]), size=(op.n_A, k))
        t = _terms(*signflip_fields(op, QB, r, S, b_fix), op.pi, m)
        for j in range(k):
            draws[s + j] = _rho(t, j, r2, Z_fixed, keep)
    nan = ~np.isfinite(draws)
    p = (1.0 + float(((draws <= rho) | nan).sum())) / (1.0 + R) if np.isfinite(rho) else float("nan")
    return {"rho": rho, "p": p, "reject": bool(p <= level), "n_nan": int(nan.sum()), "draws": draws, "R": R,
            "observed": obs}  # fmt: skip


__all__: List[str] = ["ls_residual", "ResidualMaker", "misfit_free_var", "signflip_fields", "signflip_test"]
