"""The isometric bend of one coordinate:
T(x) = (r + a(s) v, b(s)) with s = v.(x - mu), r = (I - v v^T)(x - mu), a = asinh(kappa s) / kappa,
b = kappa s^2 / (sqrt(1 + kappa^2 s^2) + 1); its inverse, its first and second derivatives, the composed decoder
geometry T o F by the chain rule, the second fundamental form by equation (4) and the added curvature of equation (5).
kappa = 0 is the identity with a zero coordinate appended. numpy only (layer 2).
"""

import numpy as np


def profile(s: np.ndarray, kappa: float) -> dict[str, np.ndarray]:
    """The planar unit-speed curve (a(s), b(s)), its first and second derivatives in s, and its curvature c."""
    s = np.asarray(s, dtype=np.float64)
    if kappa == 0.0:
        zeros = [np.zeros_like(s) for _ in range(5)]
        return {"a": s.copy(), "b": zeros[0], "a1": np.ones_like(s), "b1": zeros[1], "a2": zeros[2], "b2": zeros[3],
                "c": zeros[4]}
    q = 1.0 + (kappa * s) ** 2
    r = np.sqrt(q)
    return {
        "a": np.arcsinh(kappa * s) / kappa,
        "b": kappa * s**2 / (r + 1.0),
        "a1": 1.0 / r,
        "b1": kappa * s / r,
        "a2": -(kappa**2) * s / (q * r),
        "b2": kappa / (q * r),
        "c": kappa / q,
    }


def _profile_at(image: np.ndarray, mu: np.ndarray, v: np.ndarray, kappa: float) -> dict[str, np.ndarray]:
    return profile((np.asarray(image, dtype=np.float64) - mu) @ v, kappa)


def _vJ(v: np.ndarray, J: np.ndarray) -> np.ndarray:
    """ds(e_i) = v.J e_i."""
    return np.asarray(np.einsum("D,bDi->bi", v, J))


def bend(X: np.ndarray, mu: np.ndarray, v: np.ndarray, kappa: float) -> np.ndarray:
    """T(X) (n, D+1), equation (1), v a unit vector."""
    Xc = np.asarray(X, dtype=np.float64) - mu
    s = Xc @ v
    p = profile(s, kappa)
    return np.concatenate([Xc + (p["a"] - s)[:, None] * v[None, :], p["b"][:, None]], axis=1)


def unbend(Z: np.ndarray, mu: np.ndarray, v: np.ndarray, kappa: float) -> np.ndarray:
    """Analytic inverse (equation 2), x = mu + (I - v v^T) z + sinh(kappa v.z)/kappa v of the first block z."""
    z = np.asarray(Z, dtype=np.float64)[:, :-1]
    t = z @ v
    s = t if kappa == 0.0 else np.sinh(kappa * t) / kappa
    return np.asarray(mu + z + (s - t)[:, None] * v[None, :], dtype=np.float64)


def jacobian(X: np.ndarray, mu: np.ndarray, v: np.ndarray, kappa: float) -> np.ndarray:
    """DT (n, D+1, D) at every row."""
    p = _profile_at(X, mu, v, kappa)
    D = v.shape[0]
    out = np.zeros((p["a"].shape[0], D + 1, D))
    out[:, :D, :] = np.eye(D)[None] + (p["a1"] - 1.0)[:, None, None] * np.outer(v, v)[None]
    out[:, D, :] = p["b1"][:, None] * v[None, :]
    return out


def compose_geometry(J: np.ndarray, Hess: np.ndarray, image: np.ndarray, mu: np.ndarray, v: np.ndarray,
                     kappa: float) -> dict[str, np.ndarray]:
    """The geometry of T o F from F's by the chain rule (section 11), all at the decoder image point:
    J' = DT J and D^2(T o F)[e_i, e_j] = DT Hess_ij + D^2T[J e_i, J e_j] with D^2T[U, V] = (a2 v, b2)(v.U)(v.V)."""
    J = np.asarray(J, dtype=np.float64)
    Hess = np.asarray(Hess, dtype=np.float64)
    b, D, d = J.shape
    p = _profile_at(image, mu, v, kappa)
    vJ = _vJ(v, J)
    vH = np.einsum("D,bDij->bij", v, Hess)
    ss = np.einsum("bi,bj->bij", vJ, vJ)
    Jk = np.empty((b, D + 1, d))
    Jk[:, :D] = J + (p["a1"] - 1.0)[:, None, None] * v[None, :, None] * vJ[:, None, :]
    Jk[:, D] = p["b1"][:, None] * vJ
    Hk = np.empty((b, D + 1, d, d))
    top = (p["a1"] - 1.0)[:, None, None] * vH + p["a2"][:, None, None] * ss
    Hk[:, :D] = Hess + v[None, :, None, None] * top[:, None]
    Hk[:, D] = p["b1"][:, None, None] * vH + p["b2"][:, None, None] * ss
    return {"J": Jk, "Hess": Hk, "image": bend(image, mu, v, kappa)}


def ii_formula(II0: np.ndarray, J: np.ndarray, image: np.ndarray, mu: np.ndarray, v: np.ndarray,
               kappa: float) -> np.ndarray:
    """Equation (4): II' = DT II_0 + c n ds ds with n = (-b1 v, a1) and ds(e_i) = v.J e_i; (b, D+1, d, d)."""
    b, D, d = II0.shape[:3]
    p = _profile_at(image, mu, v, kappa)
    vJ = _vJ(v, J)
    vII = np.einsum("D,bDij->bij", v, II0)
    cs = p["c"][:, None, None] * np.einsum("bi,bj->bij", vJ, vJ)
    out = np.empty((b, D + 1, d, d))
    tangent = (p["a1"] - 1.0)[:, None, None] * vII - p["b1"][:, None, None] * cs
    out[:, :D] = II0 + v[None, :, None, None] * tangent[:, None]
    out[:, D] = p["b1"][:, None, None] * vII + p["a1"][:, None, None] * cs
    return out


def ii_energy(II: np.ndarray, ginv: np.ndarray) -> np.ndarray:
    """||II||_g^2 = sum_a g^ik g^jl II^a_ij II^a_kl."""
    return np.asarray(np.einsum("bik,bjl,baij,bakl->b", ginv, ginv, II, II, optimize=True), dtype=np.float64)


def added_energy(J: np.ndarray, image: np.ndarray, ginv: np.ndarray, mu: np.ndarray, v: np.ndarray,
                 kappa: float) -> np.ndarray:
    """Equation (5): c(s)^2 ||ds||_g^4 with ||ds||_g^2 = (J^T v)^T g^-1 (J^T v)."""
    p = _profile_at(image, mu, v, kappa)
    vJ = _vJ(v, J)
    return np.asarray(p["c"] ** 2 * np.einsum("bi,bij,bj->b", vJ, ginv, vJ) ** 2, dtype=np.float64)
