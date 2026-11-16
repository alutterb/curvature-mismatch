"""K1 of the planted-label test: which curvature does a linear probe on one neighbourhood read?

At an anchor the decoder's in-sphere second fundamental form lists m = d(d+1)/2 bending patterns V_k (unit symmetric
matrices, strongest first): unit weight along the k-th normal direction bends a probe by sigma_k V_k. We plant one
noise-free label per pattern on the anchor's neighbours, y_k = (1/2) u^T V_k u with u the chart coordinates, and fit
two readouts out of fold: the flat readout (affine in u) and a ridge probe on the embedding coordinates. The
normalised gain (SSE_flat - SSE_probe) / SSE_flat is the share of what the flat readout misses that the probe
recovers. The manifold bends exactly as V_k in some normal direction, so a law in cos^2 of the angle between bending
and label Hessian predicts a gain of 1 for every k. What we read is how far below 1 the gain sits, and whether the
strong patterns are read better than the weak ones.

Every readout is linear in the label. So the basis labels are fitted once, and the gain of any Hessian h is the ratio
of two quadratic forms, h^T (E_flat^T E_flat - E_probe^T E_probe) h over h^T E_flat^T E_flat h, in the two error
matrices. That gives the best-read and worst-read directions as a generalised eigenproblem; they are chosen on three
folds' test points and scored on the other two, so the choice does not inflate the spread.

Design, statistics and predictions are fixed in curvature-experiment/results/planted-k/PREREGISTRATION.md, section 5.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, cast

import numpy as np
from scipy.linalg import eigh

from curvyprobes.experiments.planted_labels import (
    N_FOLDS,
    affine_design,
    affine_oof,
    fold_ids,
    heights,
    interval,
    mark,
    outside_pilot,
    ridge_oof,
    weighted_medians,
)


@dataclass(frozen=True, slots=True)
class K1Config:
    """The pre-registered K1 constants; the unit tests shrink them to fit a small synthetic sheet."""

    alphas: Tuple[float, float] = (0.01, 10.0**-0.5)  # best for a noise-free label; selected by a noisy label
    fold_seed: int = 20261121
    n_folds: int = N_FOLDS
    select_folds: Tuple[int, ...] = (0, 1, 2)  # the tenths are chosen here and scored on the other folds
    strong: Tuple[int, int] = (0, 16)  # the 16 strongest patterns
    weak: Tuple[int, int] = (100, 136)  # the 36 weakest
    bands: Tuple[Tuple[int, int], ...] = ((0, 1), (1, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 100), (100, 136))
    n_tenth: int = 14  # a tenth of 136 directions, rounded up


# K1-P1 to K1-P4: (band, penalty index, lower, upper).
BAND_RANGES = {
    "K1-P1": ("strong", 0, 0.48, 0.58),
    "K1-P2": ("weak", 0, 0.33, 0.43),
    "K1-P3": ("strong", 1, 0.32, 0.42),
    "K1-P4": ("weak", 1, 0.13, 0.23),
}


BEST_ABOVE = 0.6  # K1-P5, at the first penalty


WORST_BELOW = 0.05  # K1-P6, at the first penalty


def _forms(H: np.ndarray, G: np.ndarray) -> np.ndarray:
    """h^T G h for each column h of H."""
    return cast(np.ndarray, np.einsum("jk,jl,lk->k", H, G, H))


def _gain(H: np.ndarray, flat: np.ndarray, probe: np.ndarray) -> np.ndarray:
    """Normalised gain of each column of H, from the error Gram matrices of the two readouts on one set of points."""
    return cast(np.ndarray, 1.0 - _forms(H, probe) / _forms(H, flat))


def k1_at_anchor(
    Xp: np.ndarray, Q: np.ndarray, V: np.ndarray, s: np.ndarray, position: int, cfg: K1Config
) -> Dict[str, np.ndarray]:
    """One anchor. Xp (k, D): the neighbours minus the anchor; Q (D, d): the tangent frame; V (m, m): the patterns as
    columns, strongest first; s (m,): their strengths. Returns, with A the number of penalties:

      gain (A, m)       normalised gain of each pattern on all out-of-fold points
      gain_eval (A, m)  the same on the evaluation folds' test points only
      best, worst (A,)  median evaluation gain of the best-read and worst-read tenth of Hessian directions
      share_best, share_worst (A,)    share of those directions' energy in the strong patterns
      height_best, height_worst (A,)  variance of their height on the patch over s^4 / 2
      r2_flat (m,)      the flat readout's out-of-fold R^2 on each pattern label
      sigma_ratio (m,)  sigma_k / sigma_1
    """
    u = Xp @ Q
    Phi = heights(u)
    folds = fold_ids(u.shape[0], cfg.fold_seed, position, cfg.n_folds)
    Ef = Phi - affine_oof(u, Phi, folds)
    Ep = Phi[None] - ridge_oof(Xp, Phi, folds, cfg.alphas)
    sel = np.isin(folds, cfg.select_folds)
    Efs, Efe = Ef[sel], Ef[~sel]
    Fa, Fs, Fe = Ef.T @ Ef, Efs.T @ Efs, Efe.T @ Efe

    B = affine_design(u)
    R = Phi - B @ np.linalg.lstsq(B, Phi, rcond=None)[0]  # heights with their chart-affine fit removed
    height_gram = R.T @ R / u.shape[0]
    s2 = float(np.trace(np.cov(u.T))) / u.shape[1]  # mean variance of a chart coordinate
    centred = Phi - Phi.mean(0)
    lo, hi = cfg.strong

    n_alpha, m = len(cfg.alphas), V.shape[1]
    out: Dict[str, np.ndarray] = {k: np.empty((n_alpha, m)) for k in ("gain", "gain_eval")}
    out.update(
        {k: np.empty(n_alpha) for k in ("best", "worst", "share_best", "share_worst", "height_best", "height_worst")}
    )
    for a in range(n_alpha):
        Es, Ee = Ep[a][sel], Ep[a][~sel]
        Pa, Ps, Pe = Ep[a].T @ Ep[a], Es.T @ Es, Ee.T @ Ee
        out["gain"][a] = _gain(V, Fa, Pa)
        out["gain_eval"][a] = _gain(V, Fe, Pe)
        num = Fs - Ps
        _, H = eigh((num + num.T) / 2.0, Fs)  # directions ordered by gain on the selection points, ascending
        scored = _gain(H, Fe, Pe)
        H = H / np.linalg.norm(H, axis=0)
        for name, cols in (("best", slice(m - cfg.n_tenth, m)), ("worst", slice(0, cfg.n_tenth))):
            out[name][a] = np.median(scored[cols])
            out[f"share_{name}"][a] = ((V[:, lo:hi].T @ H[:, cols]) ** 2).sum(0).mean()
            out[f"height_{name}"][a] = _forms(H[:, cols], height_gram).mean() / (s2**2 / 2.0)
    out["r2_flat"] = 1.0 - _forms(V, Fa) / _forms(V, centred.T @ centred)
    out["sigma_ratio"] = s / s[0]
    return out


def _band(gain: np.ndarray, band: Tuple[int, int]) -> np.ndarray:
    """Mean gain over the patterns of a band, per anchor and penalty: (b, A)."""
    return cast(np.ndarray, gain[:, :, band[0] : band[1]].mean(-1))


def _with_interval(x: np.ndarray, W: np.ndarray, fresh: np.ndarray) -> Dict[str, Any]:
    """Median over anchors, its block-bootstrap interval, and the median on the anchors outside the pilot (``fresh``)."""
    lo, hi = interval(weighted_medians(x, W))
    return {
        "median": float(np.nanmedian(x)),
        "interval": [lo, hi],
        "outside_pilot": float(np.nanmedian(x[fresh])) if fresh.any() else float("nan"),
    }


def k1_summary(
    per: Dict[str, np.ndarray], W: np.ndarray, positions: np.ndarray, cfg: K1Config
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """The K1 result row and its marks, from the per-anchor arrays stacked over anchors (leading axis b), the
    bootstrap counts W (r, b) and the anchors' positions in the committed draw."""
    gain = per["gain"]
    fresh = outside_pilot(positions)
    strong, weak = _band(gain, cfg.strong), _band(gain, cfg.weak)
    penalties: List[Dict[str, Any]] = []
    for a, alpha in enumerate(cfg.alphas):
        diff = weighted_medians(strong[:, a], W) - weighted_medians(weak[:, a], W)
        penalties.append(
            {
                "alpha": float(alpha),
                "strong": _with_interval(strong[:, a], W, fresh),
                "weak": _with_interval(weak[:, a], W, fresh),
                "contrast": {
                    "value": float(np.median(strong[:, a]) - np.median(weak[:, a])),
                    "interval": list(interval(diff)),
                    "share_anchors_strong_above_weak": float((strong[:, a] > weak[:, a]).mean()),
                },
                "best": _with_interval(per["best"][:, a], W, fresh),
                "worst": _with_interval(per["worst"][:, a], W, fresh),
                "strong_eval": float(np.median(_band(per["gain_eval"], cfg.strong)[:, a])),
                "weak_eval": float(np.median(_band(per["gain_eval"], cfg.weak)[:, a])),
                "bands": [float(np.median(_band(gain, r)[:, a])) for r in cfg.bands],
                **{
                    k: float(np.median(per[k][:, a]))
                    for k in ("share_best", "share_worst", "height_best", "height_worst")
                },
            }
        )
    row: Dict[str, Any] = {
        "row": "k1",
        "n_anchors": int(gain.shape[0]),
        "n_outside_pilot": int(fresh.sum()),
        "bands": [list(r) for r in cfg.bands],
        "sigma_ratio_by_band": [float(np.median(per["sigma_ratio"][:, lo:hi].mean(-1))) for lo, hi in cfg.bands],
        "r2_flat_by_band": [float(np.median(per["r2_flat"][:, lo:hi].mean(-1))) for lo, hi in cfg.bands],
        "chance_share": (cfg.strong[1] - cfg.strong[0]) / gain.shape[2],
        "penalties": penalties,
    }
    return row, k1_marks(penalties)


def k1_marks(penalties: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """K1-P1 to K1-P6 and the falsifier F1 of the pre-registration, evaluated on the summary."""
    marks = []
    for id_, (name, a, lo, hi) in BAND_RANGES.items():
        v = penalties[a][name]["median"]
        which = "16 strongest" if name == "strong" else "36 weakest"
        marks.append(
            mark(
                id_,
                f"band gain of the {which} at alpha = {penalties[a]['alpha']:.3g} is in [{lo}, {hi}]",
                v,
                lo <= v <= hi,
            )
        )
    best, worst = penalties[0]["best"]["median"], penalties[0]["worst"]["median"]
    marks.append(
        mark(
            "K1-P5",
            f"best-read tenth at alpha = {penalties[0]['alpha']:.3g} is above {BEST_ABOVE}",
            best,
            best > BEST_ABOVE,
        )
    )
    marks.append(
        mark(
            "K1-P6",
            f"worst-read tenth at alpha = {penalties[0]['alpha']:.3g} is below {WORST_BELOW}",
            worst,
            worst < WORST_BELOW,
        )
    )
    lo, hi = penalties[1]["contrast"]["interval"]
    statement = f"the interval of the strength contrast (16 strongest minus 36 weakest) at alpha = {penalties[1]['alpha']:.3g} includes zero"
    marks.append(mark("F1", statement, [lo, hi], lo <= 0.0 <= hi, kind="falsifier"))
    return marks
