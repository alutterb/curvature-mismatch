"""Exact fixture geometry by central finite differences, numpy only (spec 5.4 geometry/finite_difference.py): the
unrotated fixture map and its ||H_tan|| (fixture decodability runner) and the full FD geometry (fixture probe-facing
runner).
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from curvyprobes.geometry.algebra import fundamental_forms


FD_STEP = 1e-4
FD_CHUNK = 4096

Map = Callable[[np.ndarray], np.ndarray]


def _unrotated_map(G: Any) -> Map:
    """The fixture map before its rotation: stereographic sphere plus a bump coordinate, normalised (n, d+2)."""
    C = G.centres.numpy()
    W = G.widths.numpy()
    A = G.amps.numpy()
    a = G.a

    def f(z: np.ndarray) -> np.ndarray:
        s = (z * z).sum(1, keepdims=True)
        st = np.concatenate([2 * z, s - 1], 1) / (1 + s)
        sq = ((z[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        bump = (np.exp(-sq / (2 * W**2)) * A).sum(-1, keepdims=True)
        v = np.concatenate([st, a * bump], 1)
        return np.asarray(v / np.linalg.norm(v, axis=1, keepdims=True))

    return f


def _fd_derivatives(f: Map, z: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Central differences: the value x0, the Jacobian J (n, D, d) and the Hessians Hs (n, D, d, d)."""
    n, d = z.shape
    E = np.eye(d)
    x0 = f(z)
    plus = [f(z + h * E[i]) for i in range(d)]
    minus = [f(z - h * E[i]) for i in range(d)]
    J = np.stack([(plus[i] - minus[i]) / (2 * h) for i in range(d)], -1)
    Hs = np.zeros((n, x0.shape[1], d, d))
    for i in range(d):
        Hs[:, :, i, i] = (plus[i] - 2 * x0 + minus[i]) / h**2
        for j in range(i + 1, d):
            ei, ej = h * E[i], h * E[j]
            v = (f(z + ei + ej) - f(z + ei - ej) - f(z - ei + ej) + f(z - ei - ej)) / (4 * h * h)
            Hs[:, :, i, j] = Hs[:, :, j, i] = v
    return x0, J, Hs


def fd_H_tan_norm(G: Any, z: np.ndarray, h: float = FD_STEP, chunk: int = FD_CHUNK) -> dict[str, np.ndarray]:
    """||H_tan|| and H_rad of the fixture surface by central finite differences of the unrotated map and an independent
    numpy H = tr_g(II); rotation-invariant, so equal to the sealed autodiff value on G up to FD error (~1e-6
    relative)."""
    f = _unrotated_map(G)
    z = np.asarray(z, dtype=np.float64)
    n = z.shape[0]
    H_tan_norm, H_rad = np.zeros(n), np.zeros(n)
    for start in range(0, n, chunk):
        rows = slice(start, start + chunk)
        x0, J, Hs = _fd_derivatives(f, z[rows], h)
        g = np.einsum("bai,baj->bij", J, J)
        ginv = np.linalg.inv(g)
        tr = np.einsum("bij,baij->ba", ginv, Hs)
        Hn = tr - np.einsum("bai,bi->ba", J, np.einsum("bij,bj->bi", ginv, np.einsum("bai,ba->bi", J, tr)))
        hr = np.einsum("ba,ba->b", Hn, x0)
        H_rad[rows] = hr
        H_tan_norm[rows] = np.linalg.norm(Hn - hr[:, None] * x0, axis=1)
    return {"H_tan_norm": H_tan_norm, "H_rad": H_rad}


def fd_geometry(G: Any, z: np.ndarray, h: float = FD_STEP) -> dict[str, np.ndarray]:
    """The full FD geometry, all in the unrotated R^(d+2); Gamma[b, k, i, j] = Gamma^k_ij."""
    z = np.asarray(z, dtype=np.float64)
    x0, J, Hs = _fd_derivatives(_unrotated_map(G), z, h)
    return {"x0": x0, "J": J, "Hs": Hs, **fundamental_forms(J, Hs)}
