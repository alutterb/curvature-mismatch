"""Inference for the affine witness experiment (spec docs/superpowers/specs/2026-10-20-affine-witness-design.md; handoff
docs/superpowers/notes/2026-10-20-affine-witness-handoff.md, sections 5, 6 and 8): the full-affine residualisation, the
held-out witness coefficient with HC3 (eq. 9), the floor lower bound (eq. 10), the variance-fraction bound, binomial
flags for the null controls, weighted local outcomes, the test-B row bootstrap, VIFs and the decision rows."""

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.stats import binomtest, norm, rankdata

from curvyprobes.stats import partial_spearman


BOOT_BATCH = 100


@dataclass
class Affine:
    Qphi: np.ndarray  # (n, rank) orthonormal basis of span[1, X]
    lev: np.ndarray  # (n,) leverage of [1, X]
    rank: int
    Phi: np.ndarray  # (n, 1+D) the design, for the orthogonality check

    def resid(self, v: np.ndarray) -> np.ndarray:
        return np.asarray(v - self.Qphi @ (self.Qphi.T @ v))


def affine_space(X: np.ndarray) -> Affine:
    """span[1, X] by column-pivoted QR, rank tolerance max(n, p) eps |R_00| (rank-deficient X allowed)."""
    Phi = np.column_stack([np.ones(X.shape[0]), np.asarray(X, dtype=np.float64)])
    Qf, Rf, _ = sla.qr(Phi, mode="economic", pivoting=True)
    dg = np.abs(np.diag(Rf))
    rank = int((dg > max(Phi.shape) * np.finfo(float).eps * dg[0]).sum())
    Q = Qf[:, :rank]
    return Affine(Q, (Q**2).sum(1), rank, Phi)


def _bound(
    alpha: float, se: float, v_hat: float, sd_q2: float, n: int, level_coef: float, level_v: float
) -> Tuple[Tuple[float, float], float, float]:
    z = float(norm.ppf(1.0 - level_coef / 2.0))
    lo, hi = alpha - z * se, alpha + z * se
    v_lo = max(0.0, v_hat - float(norm.ppf(1.0 - level_v)) * sd_q2 / np.sqrt(n))
    L_lo = 0.0 if lo <= 0.0 <= hi else min(lo**2, hi**2) * v_lo
    return (lo, hi), v_lo, L_lo


def witness_test(
    aff: Affine, f: np.ndarray, y: np.ndarray, level_coef: float, level_var: float, check_lstsq: bool = True
) -> Dict[str, Any]:
    """Handoff eq. (8)-(10) on one evaluation set: q = (I - P)f, alpha = q^T y / q^T q, HC3 of the last coefficient of
    y on [1, X, f], v_hat = q^T q / n with its one-sided lower limit (influence function q^2 - v), and
    L_lo = min(a_-^2, a_+^2) v_- unless the coefficient interval covers 0. ``level_coef`` is two-sided."""
    f = np.asarray(f, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    q = aff.resid(f)
    qq = float(q @ q)
    v_hat = qq / n
    var_f = float(np.var(f))
    yc2 = (y - y.mean()) ** 2
    base: Dict[str, Any] = {
        "n": n,
        "rank_over_n": aff.rank / n,
        "v_hat": v_hat,
        "share_left": qq / max(float(((f - f.mean()) ** 2).sum()), 1e-300),
        "var_y": float(np.var(y)),
        "sd_y2c": float(np.std(yc2, ddof=1)),
    }
    if v_hat <= 1e-14 * max(var_f, 1e-300):
        return {**base, "degenerate": True, "alpha": 0.0, "se_hc3": float("inf"), "ci": (float("-inf"), float("inf")),
                "v_lo": 0.0, "mu_hat": 0.0, "L_hat": 0.0, "L_lo": 0.0, "sign": 0, "sd_q2": 0.0, "orth_max": 0.0,
                "alpha_lstsq_diff": 0.0, "lev_q": (0.0, 0.0, 0.0), "lev_aug_sum": float(aff.lev.sum())}  # fmt: skip
    alpha = float(q @ y) / qq
    e = aff.resid(y) - alpha * q
    lev = aff.lev + q**2 / qq
    se = float(np.sqrt(np.sum(q**2 * (e / (1.0 - lev)) ** 2)) / qq)
    sd_q2 = float(np.std(q**2, ddof=1))
    ci, v_lo, L_lo = _bound(alpha, se, v_hat, sd_q2, n, level_coef, level_var)
    colnorm = np.linalg.norm(aff.Phi, axis=0)
    orth = float(np.max(np.abs(aff.Phi.T @ q) / np.where(colnorm > 0, colnorm, 1.0)) / np.sqrt(qq))
    diff = 0.0
    if check_lstsq:
        coef = np.linalg.lstsq(np.column_stack([aff.Phi, f]), y, rcond=None)[0]
        diff = abs(float(coef[-1]) - alpha) / max(abs(alpha), 1e-300)
    return {
        **base,
        "degenerate": False,
        "alpha": alpha,
        "se_hc3": se,
        "ci": ci,
        "v_lo": v_lo,
        "mu_hat": float(q @ y) / n,
        "L_hat": alpha**2 * v_hat,
        "L_lo": L_lo,
        "sign": int(np.sign(alpha)),
        "sd_q2": sd_q2,
        "orth_max": orth,
        "alpha_lstsq_diff": diff,
        "lev_q": tuple(float(v) for v in np.quantile(lev, [0.5, 0.99, 1.0])),
        "lev_aug_sum": float(lev.sum()),
    }


def fraction_bound(test: Dict[str, Any], level_coef: float, level_v: float, level_varY: float) -> Dict[str, float]:
    """L / Var(Y): point L_hat / var_y; lower limit L_lo' / varY_hi with L_lo' from (10) at (level_coef two-sided,
    level_v one-sided) and varY_hi the one-sided upper limit of Var(Y) at level_varY (influence function, normal)."""
    n = int(test["n"])
    varY_hi = test["var_y"] + float(norm.ppf(1.0 - level_varY)) * test["sd_y2c"] / np.sqrt(n)
    frac_hat = test["L_hat"] / test["var_y"] if test["var_y"] > 0 else 0.0
    if test["degenerate"]:
        return {"frac_hat": 0.0, "frac_lo": 0.0, "varY_hi": varY_hi}
    _, _, L_lo = _bound(test["alpha"], test["se_hc3"], test["v_hat"], test["sd_q2"], n, level_coef, level_v)
    return {"frac_hat": frac_hat, "frac_lo": L_lo / varY_hi, "varY_hi": varY_hi}


def witness_tests(aff: Affine, f: np.ndarray, y: np.ndarray, check_lstsq: bool = True) -> Dict[str, Any]:
    """The primary test (0.00625 coefficient, 0.00625 variance), its fraction bound (0.00625 / 0.003125 / 0.003125)
    and the descriptive 95% version."""
    primary = witness_test(aff, f, y, 0.00625, 0.00625, check_lstsq)
    return {
        "primary": primary,
        "fraction": fraction_bound(primary, 0.00625, 0.003125, 0.003125),
        "descriptive95": witness_test(aff, f, y, 0.05, 0.05, False),
    }


def binomial_flag(k: int, n: int, p0: float, alpha: float = 0.01) -> Dict[str, Any]:
    """Exact one-sided binomial test of rate > p0 at ``alpha``, with the 95% Clopper-Pearson interval."""
    bt = binomtest(int(k), int(n), p0, alternative="greater")
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="exact")
    return {"k": int(k), "n": int(n), "rate": k / n, "cp_lo": float(ci.low), "cp_hi": float(ci.high),
            "p": float(bt.pvalue), "flag": bool(bt.pvalue < alpha)}  # fmt: skip


def local_outcomes(
    S: sp.csr_matrix, e: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None
) -> Dict[str, np.ndarray]:
    """Per ball, weighted by w (a row's weight counts in every ball holding it): mse, label variance, r2 = 1 - mse/var
    (unclipped) and the unweighted row count. e and y may be (n,) or (n, k) for k weight columns at once."""
    n = S.shape[1]
    W = np.ones(n) if w is None else np.asarray(w, dtype=np.float64)
    sw = S @ W
    with np.errstate(invalid="ignore", divide="ignore"):
        mse = (S @ (W * e**2)) / sw
        ybar = (S @ (W * y)) / sw
        var = (S @ (W * y**2)) / sw - ybar**2
        r2 = 1.0 - mse / var
    return {"mse": mse, "var": var, "r2": r2, "count": np.asarray(S @ np.ones(n))}


def partial_rho(x: np.ndarray, r2: np.ndarray, Z: np.ndarray) -> float:
    """stats.partial_spearman on rows where x, r2 and every Z column are finite; NaN when it is undefined."""
    Z = np.asarray(Z, dtype=np.float64)
    Z2 = Z[:, None] if Z.ndim == 1 else Z
    ok = np.isfinite(x) & np.isfinite(r2) & np.isfinite(Z2).all(1)
    try:
        return partial_spearman(x[ok], r2[ok], Z2[ok])
    except ValueError:
        return float("nan")


def bootstrap_association(
    S: sp.csr_matrix,
    e: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    Z: np.ndarray,
    keep: np.ndarray,
    n_boot: int,
    seed: int,
    q: float,
    outcome: Literal["r2", "mse"] = "r2",
) -> Dict[str, Any]:
    """Rank-partial association of x with the local outcome over anchors in ``keep``, and its row bootstrap: multinomial
    weights over the evaluation rows, every ball's outcome recomputed with them; x and Z fixed. ``upper`` is the
    (1 - q) quantile of the draws, ``lower`` the q quantile (finite draws only; NaN draws counted)."""
    rng = np.random.default_rng(seed)
    n = S.shape[1]
    Sk = S[np.flatnonzero(keep)]
    xk, Zk = x[keep], Z[keep]
    rho = partial_rho(xk, local_outcomes(Sk, e, y)[outcome], Zk)
    draws = np.empty(n_boot)
    for s in range(0, n_boot, BOOT_BATCH):
        k = min(BOOT_BATCH, n_boot - s)
        W = rng.multinomial(n, np.ones(n) / n, size=k).T.astype(np.float64)  # (n, k)
        out = local_outcomes(Sk, e[:, None], y[:, None], W)[outcome]
        for j in range(k):
            draws[s + j] = partial_rho(xk, out[:, j], Zk)
    fin = draws[np.isfinite(draws)]
    return {
        "rho": rho,
        "upper": float(np.quantile(fin, 1.0 - q)) if fin.size else float("nan"),
        "lower": float(np.quantile(fin, q)) if fin.size else float("nan"),
        "ci95": tuple(float(v) for v in np.quantile(fin, [0.025, 0.975])) if fin.size else (float("nan"),) * 2,
        "n_nan": int((~np.isfinite(draws)).sum()),
        "draws": draws,
    }


def vif(Z: np.ndarray) -> np.ndarray:
    """Variance inflation factor of each rank-transformed column given the others (with intercept)."""
    R = np.column_stack([rankdata(Z[:, j]) for j in range(Z.shape[1])])
    out = np.empty(R.shape[1])
    for j in range(R.shape[1]):
        others = np.column_stack([np.ones(len(R)), np.delete(R, j, axis=1)])
        res = R[:, j] - others @ np.linalg.lstsq(others, R[:, j], rcond=None)[0]
        r2 = 1.0 - (res @ res) / float(((R[:, j] - R[:, j].mean()) ** 2).sum())
        out[j] = np.inf if r2 >= 1.0 else 1.0 / (1.0 - r2)
    return out


def decision_rows(a: Dict[str, bool]) -> List[int]:
    """Rows of the handoff section 8 table that apply, in table order, from the frozen booleans (plan ruling R9)."""

    def g(k: str) -> bool:
        return bool(a.get(k, False))

    rules = [
        g("floor_pos") and g("assoc_neg") and g("controls_ok"),
        g("floor_pos") and not g("assoc_neg"),
        g("assoc_neg") and not g("floor_pos"),
        g("train_norm_large") and not g("held_out_signal"),
        g("assoc_gone_after_common"),
        g("restricted_only"),
        g("alpha_negative"),
        g("null_inflated"),
        g("power_poor"),
        g("other_label_differs"),
    ]
    return [i + 1 for i, r in enumerate(rules) if r]
