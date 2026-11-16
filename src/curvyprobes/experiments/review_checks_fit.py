"""Per-anchor numerics of the review checks (review_checks.py): keep against remove held out, split-half Gamma, the
probe-free weak share and the neighbourhood type, on one anchor at a time. No I/O; numpy and scipy only.

Everything is written in the orthonormal tangent frame Q of the decoder Jacobian J = QR (``local_fit._ii_on``), where
the paper's g-inner product of two Hessians is the dot product of their ``sym_flatten`` coordinates. The paper's chart
u = g^-1 J^T (x - x0) is a linear change of these coordinates, so every fitted function, residual, floor and inner
product here equals the paper's.

Per anchor and label the label's chart quadratic is fitted on three sets of the label's finite rows: the full patch
and the two halves of ``hessian_denoise.random_halves``. A fit returns the flattened Hessian h, the HC2 weights
r_i^2 / (1 - l_ii) and the flattened Hessian rows m_i of (A^T A)^-1 A^T, so the floor of any quadratic form of h,
and the variance of any linear one, is a weighted sum over rows (theory report B, P1).

Design, constants and predictions: curvature-experiment/results/review-checks/PREREGISTRATION.md.
"""

from dataclasses import dataclass
from typing import Dict, Tuple, cast

import numpy as np
from scipy.linalg import solve_triangular

from curvyprobes.geometry.algebra import quad_design
from curvyprobes.geometry.ii_spectrum import sym_flatten
from curvyprobes.geometry.local_fit import _ii_on, in_sphere


ROWSETS = ("full", "A", "B")


@dataclass(frozen=True, slots=True)
class ChecksConfig:
    """The pre-registered constants (PREREGISTRATION.md section 2)."""

    xfit_seed: int = 20260913  # hessian_denoise.XFIT_SEED: the halves
    twin_seed: int = 20261115  # the residual order of the linear twins
    perm_seed: int = 20261116  # the within-patch label permutation, stream [seed, position, label]
    direction_seed: int = 20261117  # the random in-sphere normal direction, stream [seed, position]
    boot_seed: int = 20260930  # review_robustness.BOOT_SEED
    n_boot: int = 2000
    n_blocks: int = 32
    weak: Tuple[int, int] = (100, 136)  # stage R1's weak band: the 36 weakest of 136 patterns
    strong: Tuple[int, int] = (0, 16)  # stage R1's strong band
    min_half: int = 306  # twice the 153 coefficients of the chart quadratic at d = 16
    min_full: int = 161  # local_quadratics' rule: max(min_finite, 153 + 8)


def flat_weights(d: int) -> np.ndarray:
    """sym_flatten's weights on the packed coefficients of ``quad_design``: 1 on the diagonal, sqrt 2 off it."""
    iu, ju = np.triu_indices(d)
    return np.where(iu == ju, 1.0, np.sqrt(2.0))


def anchor_frame(J: np.ndarray, Hess: np.ndarray, image: np.ndarray) -> Dict[str, np.ndarray]:
    """One anchor's frame from the decoder's Jacobian (D, d), Hessian (D, d, d) and image (D,): Q (D, d); II_S
    (D, d, d), the in-sphere second fundamental form in the frame; II_rad (d, d), its radial component; x_hat (D,);
    V (m, m), the bending patterns (right singular vectors of sym_flatten(II_S), columns, strongest first) and s (m,)
    their strengths, as ``ii_frames(radial=True, traceless=False)``."""
    geo = _ii_on(J[None], Hess[None])
    II_on = geo["II_on"][0]
    x_hat = np.asarray(image, dtype=np.float64) / np.linalg.norm(image)
    II_S = in_sphere(II_on[None], image[None])[0]
    _, s, Vt = np.linalg.svd(sym_flatten(II_S), full_matrices=False)
    return {
        "Q": geo["Q"][0],
        "II_S": II_S,
        "II_rad": np.einsum("a,aij->ij", x_hat, II_on),
        "x_hat": x_hat,
        "V": Vt.T,
        "s": s,
    }


def split_weights(W: np.ndarray, frame: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Rows of W (n, D) split at the anchor (``normal_scaling_controls.split_weight``): the in-sphere normal part w_S
    (n, D) and the probe's bending in the frame, flattened: K_S = <w_S, II_S>, K_sph = (w_N . x_hat) II_rad and
    K = K_S + K_sph (n, m each)."""
    Q, x_hat = frame["Q"], frame["x_hat"]
    WN = W - (W @ Q) @ Q.T
    rad = WN @ x_hat
    WS = WN - np.outer(rad, x_hat)
    KS = sym_flatten(np.einsum("na,aij->nij", WS, frame["II_S"]))
    Ksph = sym_flatten(rad[:, None, None] * frame["II_rad"][None])
    return {"wS": WS, "KS": KS, "Ksph": Ksph, "K": KS + Ksph}


def random_direction(frame: Dict[str, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """The flattened bend <v, II_S> of a direction v uniform on the unit sphere of the in-sphere normal space."""
    Q, x_hat = frame["Q"], frame["x_hat"]
    v = rng.standard_normal(size=(Q.shape[0],))
    v = v - Q @ (Q.T @ v)
    v = v - float(v @ x_hat) * x_hat
    v = v / np.linalg.norm(v)
    return sym_flatten(np.einsum("a,aij->ij", v, frame["II_S"]))


def quad_fit(A: np.ndarray, T: np.ndarray, d: int) -> Dict[str, np.ndarray]:
    """Least-squares chart quadratics of the columns of T (n, t) on the design A (n, 1 + d + m), by QR: the flattened
    Hessians h (t, m), the HC2 weights hc2 (t, n) = r^2 / (1 - leverage) and the flattened Hessian rows M (m, n) of
    (A^T A)^-1 A^T, so that the HC2 covariance of h is sum_i hc2_i M[:, i] M[:, i]^T."""
    q, r = np.linalg.qr(A)
    coef = solve_triangular(r, q.T @ T)
    resid = T - A @ coef
    lev = np.einsum("ij,ij->i", q, q)
    wf = flat_weights(d)
    M = solve_triangular(r, q.T)[1 + d :] * wf[:, None]
    hc2 = resid.T**2 / np.maximum(1.0 - lev, 1e-12)[None, :]
    return {"h": (coef[1 + d :] * wf[:, None]).T, "hc2": hc2, "M": M}


def floor(fit: Dict[str, np.ndarray], P: np.ndarray | None = None) -> np.ndarray:
    """(t,) HC2 floor tr(P^T Sigma P) of the squared norm of P^T h per target; P (m, k) orthonormal columns, None for
    the whole space."""
    MP = fit["M"] if P is None else P.T @ fit["M"]
    return cast(np.ndarray, fit["hc2"] @ np.einsum("kn,kn->n", MP, MP))


def linear_var(fit: Dict[str, np.ndarray], k: np.ndarray) -> np.ndarray:
    """(t,) HC2 variance of <h, k> per target, for one bend k (1, m) shared by all targets or one per target (t, m)."""
    km = k @ fit["M"]
    return cast(np.ndarray, (fit["hc2"] * km**2).sum(axis=1))


def chart_quadratic(Aq: np.ndarray, h: np.ndarray, d: int) -> np.ndarray:
    """1/2 u^T B u at each row for flattened Hessians h (t, m), given the quadratic columns Aq (n, m) of quad_design:
    (n, t)."""
    return cast(np.ndarray, Aq @ (h / flat_weights(d)[None, :]).T)


def centred(v: np.ndarray) -> np.ndarray:
    out: np.ndarray = v - v.mean(axis=0)
    return out


def keep_remove(y: np.ndarray, base: np.ndarray, q: np.ndarray) -> Tuple[float, float]:
    """(<r0, q>, ||q||^2) on a set of rows with the intercept refit: SSE(0) - SSE(1) = 2 <r0, q> - ||q||^2."""
    r0, qc = centred(y - base), centred(q)
    return float(r0 @ qc), float(qc @ qc)


STATS = (
    "HH",  # ||h||^2
    "FL",  # HC2 floor of ||h||^2 (and of ||h - K_sph||^2)
    "HK",  # <h, K>, the whole-K cross term
    "KK",  # ||K||^2
    "VK",  # HC2 variance of <h, K>
    "RKs",  # <R, K_S>, R = h - K_sph
    "KsKs",  # ||K_S||^2
    "VKs",  # HC2 variance of <R, K_S>
    "RR",  # ||R||^2
    "RKv",  # <R, K_v>, K_v the random direction's bend
    "KvKv",  # ||K_v||^2
    "HWk",  # ||V_weak^T h||^2
    "FLW",  # its HC2 floor
    "HSt",  # ||V_strong^T h||^2
    "FLS",  # its HC2 floor
    "hq",  # <h_rows, q_rows> centred, the spread-weighted cross term (full fit's K_S)
    "qq",  # ||q_rows||^2 centred (full fit's K_S)
    "eq_in",  # <r0, q> with the full fit (in sample)
    "eq_oof",  # <r0, q> held out (each row scored by the fold that excluded it)
    "qq_oof",  # ||q||^2 held out
    "sst",  # centred sum of squares of the target on the rows
    "n",  # rows used
)


@dataclass(frozen=True, slots=True)
class Probe:
    """One penalty's ridge fits of one target: the full fit (w, b) and the five fold fits (W, bf); ``fold`` is the
    fold that excluded each row of the patch (-1 where the target is not finite)."""

    w: np.ndarray
    b: float
    W: np.ndarray
    bf: np.ndarray


def anchor_label(
    Xn: np.ndarray,
    x0: np.ndarray,
    frame: Dict[str, np.ndarray],
    T: np.ndarray,
    fold: np.ndarray,
    in_A: np.ndarray,
    probes: Tuple[Tuple[Probe, Probe], ...],
    kv: np.ndarray,
    cfg: ChecksConfig,
) -> Dict[str, np.ndarray]:
    """Every per-anchor sum of ``STATS`` for one label at one anchor: (n_penalties, 3 targets, 3 row sets) each.

    Xn (k, D): the patch rows; x0 (D,): the anchor; T (k, 3): the label, its linear twin and its within-patch
    permutation on the patch rows (NaN where the label is not finite, the same rows for all three); fold (k,): the fold
    that excluded each row; in_A (k,): half A; probes[p] = (the label's probe, the twin's probe) at penalty p (the
    permutation uses the label's); kv (m,): the random direction's bend. The keep-against-remove sums are NaN for the
    permutation, which has no probe of its own."""
    Q, V = frame["Q"], frame["V"]
    d = Q.shape[1]
    weak, strong = V[:, cfg.weak[0] : cfg.weak[1]], V[:, cfg.strong[0] : cfg.strong[1]]
    A_all = quad_design((Xn - x0[None, :]) @ Q)
    Aq = A_all[:, 1 + d :]
    fin = np.isfinite(T[:, 0])
    rows = {"full": fin, "A": fin & in_A, "B": fin & ~in_A}
    need = {"full": cfg.min_full, "A": cfg.min_half, "B": cfg.min_half}
    out = {s: np.full((len(probes), 3, len(ROWSETS)), np.nan) for s in STATS}
    split = [tuple(split_weights(np.vstack([p.w[None], p.W]), frame) for p in pair) for pair in probes]
    for j, name in enumerate(ROWSETS):
        S = rows[name]
        if int(S.sum()) < need[name]:
            continue
        fit = quad_fit(A_all[S], T[S], d)
        h = fit["h"]
        fl, flw, fls = floor(fit), floor(fit, weak), floor(fit, strong)
        hw, hs = h @ weak, h @ strong
        Xs, ys, Aqs, fs = Xn[S], T[S], Aq[S], fold[S]
        for p, pair in enumerate(probes):
            for t in range(3):
                probe, sp = (pair[1], split[p][1]) if t == 1 else (pair[0], split[p][0])
                k, ks, ksph = sp["K"][0], sp["KS"][0], sp["Ksph"][0]
                R = h[t] - ksph
                o = {
                    "HH": h[t] @ h[t],
                    "FL": fl[t],
                    "HK": h[t] @ k,
                    "KK": k @ k,
                    "VK": linear_var(fit, k[None])[t],
                    "RKs": R @ ks,
                    "KsKs": ks @ ks,
                    "VKs": linear_var(fit, ks[None])[t],
                    "RR": R @ R,
                    "RKv": R @ kv,
                    "KvKv": kv @ kv,
                    "HWk": hw[t] @ hw[t],
                    "FLW": flw[t],
                    "HSt": hs[t] @ hs[t],
                    "FLS": fls[t],
                    "sst": float(((ys[:, t] - ys[:, t].mean()) ** 2).sum()),
                    "n": float(S.sum()),
                }
                q_rows = chart_quadratic(Aqs, np.vstack([R, ks]), d)
                rows_c = centred(q_rows)
                hc, qc = rows_c[:, 0], rows_c[:, 1]
                o["hq"], o["qq"] = float(hc @ qc), float(qc @ qc)
                if t < 2:
                    base = probe.b + Xs @ (probe.w - sp["wS"][0])
                    o["eq_in"] = keep_remove(ys[:, t], base, q_rows[:, 1])[0]
                    kf = chart_quadratic(Aqs, sp["KS"][1:], d)  # (n, folds)
                    bf = probe.bf[None, :] + Xs @ (probe.W - sp["wS"][1:]).T
                    pick = (np.arange(fs.size), fs)
                    o["eq_oof"], o["qq_oof"] = keep_remove(ys[:, t], bf[pick], kf[pick])
                for s, v in o.items():
                    out[s][p, t, j] = v
    return out


def patch_halves(b: int, k: int, seed: int) -> np.ndarray:
    """(b, k) boolean: True where a patch position is in half A of ``hessian_denoise.random_halves`` (its own draw,
    called on the positions 0..k-1 of every patch, so the halves are hess-denoise's)."""
    from curvyprobes.experiments.hessian_denoise import random_halves

    pos_A, _, _ = random_halves(np.tile(np.arange(k), (b, 1)), seed)
    in_A = np.zeros((b, k), dtype=bool)
    np.put_along_axis(in_A, pos_A, True, axis=1)
    return in_A
