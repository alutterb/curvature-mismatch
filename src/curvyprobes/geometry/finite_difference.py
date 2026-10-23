"""Exact fixture geometry by central finite differences, numpy only (spec 5.4 geometry/finite_difference.py): the
unrotated fixture map and its ||H_tan|| (fixture decodability runner) and the full FD geometry (fixture probe-facing
runner)."""

from typing import Any, Dict

import numpy as np
from numpy.typing import NDArray


FD_STEP = 1e-4


FD_CHUNK = 4096


def _unrotated_map(G: Any) -> Any:
    """f(z) = normalize([stereo(z); a * bumps(z)]) in R^(d+2), numpy, batched. G's own buffers."""
    C = G.centres.numpy()
    W = G.widths.numpy()
    A = G.amps.numpy()
    a = G.a

    def f(z: np.ndarray) -> np.ndarray:
        s = (z * z).sum(1, keepdims=True)
        st = np.concatenate([2 * z, s - 1], 1) / (1 + s)
        sq = ((z[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        bump = (np.exp(-sq / (2 * W**2)) * A).sum(-1, keepdims=True)
        v: NDArray[np.float64] = np.concatenate([st, a * bump], 1)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    return f


def fd_H_tan_norm(G: Any, z: np.ndarray, h: float = FD_STEP, chunk: int = FD_CHUNK) -> Dict[str, np.ndarray]:
    """||H_tan|| and H_rad of the fixture surface at every row of z, by central finite differences
    of the unrotated map and an independent numpy H = tr_g(II). Rotation-invariant, so equal to
    the sealed autodiff value on G up to finite-difference error (~1e-6 relative)."""
    f = _unrotated_map(G)
    z = np.asarray(z, dtype=np.float64)
    n, d = z.shape
    E = np.eye(d)
    H_tan_norm = np.empty(n)
    H_rad = np.empty(n)
    for start in range(0, n, chunk):
        zb = z[start : start + chunk]
        b = zb.shape[0]
        x0 = f(zb)  # (b, d+2)
        plus = [f(zb + h * E[i]) for i in range(d)]
        minus = [f(zb - h * E[i]) for i in range(d)]
        J = np.stack([(plus[i] - minus[i]) / (2 * h) for i in range(d)], -1)  # (b, d+2, d)
        Hs = np.zeros((b, x0.shape[1], d, d))
        for i in range(d):
            Hs[:, :, i, i] = (plus[i] - 2 * x0 + minus[i]) / h**2
            for j in range(i + 1, d):
                v = (
                    f(zb + h * E[i] + h * E[j])
                    - f(zb + h * E[i] - h * E[j])
                    - f(zb - h * E[i] + h * E[j])
                    + f(zb - h * E[i] - h * E[j])
                ) / (4 * h * h)
                Hs[:, :, i, j] = v
                Hs[:, :, j, i] = v
        g = np.einsum("bai,baj->bij", J, J)
        ginv = np.linalg.inv(g)
        tr = np.einsum("bij,baij->ba", ginv, Hs)  # sum_ij g^ij d_i d_j f
        Hn = tr - np.einsum("bai,bi->ba", J, np.einsum("bij,bj->bi", ginv, np.einsum("bai,ba->bi", J, tr)))
        hr = np.einsum("ba,ba->b", Hn, x0)
        H_rad[start : start + b] = hr
        H_tan_norm[start : start + b] = np.linalg.norm(Hn - hr[:, None] * x0, axis=1)
    return {"H_tan_norm": H_tan_norm, "H_rad": H_rad}


def fd_geometry(G: Any, z: np.ndarray, h: float = FD_STEP) -> Dict[str, np.ndarray]:
    """x0 (b,d+2), J (b,d+2,d), Hs (b,d+2,d,d), g, ginv, P_N-projected II, Christoffel Gamma (b,d,d,d)
    [Gamma[b,k,i,j] = Gamma^k_ij], H (b,d+2) = tr_g II, all in the unrotated R^(d+2)."""
    f = _unrotated_map(G)
    z = np.asarray(z, dtype=np.float64)
    b, d = z.shape
    E = np.eye(d)
    x0 = f(z)
    plus = [f(z + h * E[i]) for i in range(d)]
    minus = [f(z - h * E[i]) for i in range(d)]
    J = np.stack([(plus[i] - minus[i]) / (2 * h) for i in range(d)], -1)
    Hs = np.zeros((b, x0.shape[1], d, d))
    for i in range(d):
        Hs[:, :, i, i] = (plus[i] - 2 * x0 + minus[i]) / h**2
        for j in range(i + 1, d):
            v = (
                f(z + h * E[i] + h * E[j])
                - f(z + h * E[i] - h * E[j])
                - f(z - h * E[i] + h * E[j])
                + f(z - h * E[i] - h * E[j])
            ) / (4 * h * h)
            Hs[:, :, i, j] = v
            Hs[:, :, j, i] = v
    g = np.einsum("bai,baj->bij", J, J)
    ginv = np.linalg.inv(g)
    Gamma = np.einsum("bkl,bal,baij->bkij", ginv, J, Hs)  # tangential part
    II = Hs - np.einsum("bak,bkij->baij", J, Gamma)  # normal part
    H = np.einsum("bij,baij->ba", ginv, II)
    return {"x0": x0, "J": J, "Hs": Hs, "g": g, "ginv": ginv, "Gamma": Gamma, "II": II, "H": H}
