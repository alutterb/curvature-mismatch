"""A curved d-manifold in R^D with exact tangent frames and the witness operator on it, for the experiment-layer
witness tests (the same graph construction as tests/unit/geometry/test_witness_operator.py's cloud)."""

from typing import Dict

import numpy as np

from curvyprobes.geometry import witness_operator as wo


def graph_cloud(seed: int = 0, n: int = 3000, D: int = 10, d: int = 2, b: int = 16, k: int = 300) -> Dict[str, object]:
    """Rows of z -> (z, 0.5 z^T A_j z) rotated, plus 1e-3 noise, centred; the operator on the first n rows (b seeded
    anchors, exact frames, radii to the k-th neighbour); ``X_new`` holds 600 fresh rows of the same manifold."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((D - d, d, d))
    A = 0.5 * (A + A.transpose(0, 2, 1))
    O, _ = np.linalg.qr(rng.standard_normal((D, D)))
    z = rng.uniform(-1.0, 1.0, (n + 600, d))
    X = np.concatenate([z, 0.5 * np.einsum("jab,na,nb->nj", A, z, z)], axis=1) @ O.T
    X += 1e-3 * rng.standard_normal(X.shape)
    mean_X = X[:n].mean(0)
    X = X - mean_X
    anchors = np.sort(rng.choice(n, b, replace=False))
    za = z[anchors]
    J = np.concatenate([np.broadcast_to(np.eye(d), (b, d, d)), np.einsum("jab,nb->nja", A, za)], axis=1)
    Q, _ = np.linalg.qr(np.einsum("Ee,ned->nEd", O, J))
    r = wo.ball_radii(X[:n], X[anchors], k)
    op = wo.build_operator(X[:n], X[anchors], Q, r, np.ones(b, bool))
    return {"X": X[:n], "X_new": X[n:], "z": z[:n], "z_new": z[n:], "op": op, "rng": rng}
