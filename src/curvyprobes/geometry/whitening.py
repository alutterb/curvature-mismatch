"""Whitening and tangent-frame turning for the linear-floor experiment:
x -> A (x - mean) with A = (Sigma + eps I)^(-1/2), an invertible
affine map that leaves every affine readout's predictions (and so the floor G) unchanged while it changes the
geometric quantities; and the mean principal angle between neighbouring anchors' tangent spaces per unit chordal
distance.
"""

import numpy as np


REL_EPS = 1e-3  # eps = REL_EPS x trace(Sigma) / D: the stated shrinkage


def whitening(X: np.ndarray, rel_eps: float = REL_EPS) -> dict[str, np.ndarray]:
    """The whitening map A = (Sigma + eps I)^(-1/2), its inverse, the mean, eps and cond(Sigma + eps I)."""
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
    """Per anchor: mean principal angle to its n_near nearest anchors' tangent spaces, per unit chordal distance."""
    D2 = ((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(D2, np.inf)
    out = np.zeros(Q.shape[0])
    for a in range(Q.shape[0]):
        near = np.argsort(D2[a])[:n_near]
        s = np.linalg.svd(np.einsum("Di,bDj->bij", Q[a], Q[near]), compute_uv=False)
        theta = np.arccos(np.clip(s, -1.0, 1.0)).mean(axis=1)
        out[a] = float(np.mean(theta / np.sqrt(D2[a, near])))
    return out
