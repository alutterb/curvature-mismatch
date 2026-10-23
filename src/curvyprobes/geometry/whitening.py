"""Whitening and tangent-frame turning for the linear-floor experiment (docs/superpowers/specs/2026-10-17-linear-floor-
split-design.md, "What geometry explains about G"): x -> A (x - mean) with A = (Sigma + eps I)^(-1/2), an invertible
affine map that leaves every affine readout's predictions (and so the floor G) unchanged while it changes the
geometric quantities; and the mean principal angle between neighbouring anchors' tangent spaces per unit chordal
distance."""

from typing import Dict

import numpy as np


REL_EPS = 1e-3  # eps = REL_EPS x trace(Sigma) / D: the stated shrinkage


def whitening(X: np.ndarray, rel_eps: float = REL_EPS) -> Dict[str, np.ndarray]:
    """A = (Sigma + eps I)^(-1/2) (symmetric), its inverse, the mean, eps and the condition number of Sigma + eps I,
    Sigma the covariance of the rows of X (divided by n)."""
    mu = X.mean(axis=0)
    Xc = X - mu
    S = Xc.T @ Xc / X.shape[0]
    eps = rel_eps * np.trace(S) / S.shape[0]
    s, U = np.linalg.eigh(S + eps * np.eye(S.shape[0]))
    return {
        "A": (U / np.sqrt(s)) @ U.T,
        "A_inv": (U * np.sqrt(s)) @ U.T,
        "mean": mu,
        "eps": np.asarray(eps),
        "cond": np.asarray(s.max() / s.min()),
    }


def turning_rate(Q: np.ndarray, points: np.ndarray, n_near: int) -> np.ndarray:
    """(b,): for each anchor, the mean over its n_near nearest anchors (chordal distance between ``points`` (b, D)) of
    the mean principal angle between the column spaces of Q_a and Q_b (orthonormal frames (b, D, d)), divided by that
    distance."""
    b = Q.shape[0]
    D2 = ((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(D2, np.inf)
    out = np.empty(b)
    for a in range(b):
        near = np.argsort(D2[a])[:n_near]
        s = np.linalg.svd(np.einsum("Di,bDj->bij", Q[a], Q[near]), compute_uv=False)
        theta = np.arccos(np.clip(s, -1.0, 1.0)).mean(axis=1)
        out[a] = float(np.mean(theta / np.sqrt(D2[a, near])))
    return out
