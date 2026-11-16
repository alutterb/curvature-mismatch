"""Numerics of stage R1: how much of a label's curvature does the paper's probe read, by band of decoder bending?

At an anchor the decoder's in-sphere second fundamental form lists m = d(d+1)/2 bending patterns V_k, strongest
first. We split the anchor's neighbours into two random halves. On each half we fit the least-squares chart quadratic
of a label and of the probe's out-of-fold prediction, and take the components of the two fitted Hessians on the
patterns: h for the label, kappa for the probe. Both go through the same fit on the same rows, so a label the probe
reproduces has kappa = h. For a band of patterns we keep three sums over its patterns:

  N  = (kappa_A h_B + kappa_B h_A) / 2   the probe's curvature against the label's, across the two halves
  HH = h_A h_B                           the label's curvature energy, across the two halves
  KK = kappa_A kappa_B                   the probe's curvature energy, across the two halves

The fitting errors of the two halves are independent, so none of the three carries the upward bias of a squared
norm. The capture of a band is sum N / sum HH over anchors (real_r1_summary.py).

Everything here is linear in the fitted columns. So a linear twin, the label's linear part s plus sigma times a noise
column, needs no fit of its own: its components are the components of s plus sigma times the components of the noise,
and the same holds for its out-of-fold predictions. ``mix`` carries those combinations.

Design, constants and predictions are fixed in curvature-experiment/results/real-r1/PREREGISTRATION.md.
"""

from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple, cast

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.model_selection import KFold

from curvyprobes.config import prereg_stats
from curvyprobes.experiments.planted_k1 import K1Config
from curvyprobes.experiments.planted_labels import ridge_oof
from curvyprobes.geometry.algebra import quad_design
from curvyprobes.probes.alpha_star import oof_fold_alphas
from curvyprobes.probes.panels import local_r2_panel
from curvyprobes.probes.ridge import oof_ridge_predictions


_K1 = K1Config()


@dataclass(frozen=True, slots=True)
class R1Config:
    """The pre-registered constants; the unit tests shrink them to fit a small synthetic sheet."""

    n_splits: int = 5
    split_seed: int = 20261201
    min_finite: int = 1024  # an anchor enters for a label when at least this many of its neighbours are finite
    bands: Tuple[Tuple[int, int], ...] = _K1.bands  # stage K's eight bands of decoder strength
    strong: Tuple[int, int] = _K1.strong  # the 16 strongest patterns
    weak: Tuple[int, int] = _K1.weak  # the 36 weakest
    alpha_fixed: float = prereg_stats.ALPHA_RIDGE  # the paper's pinned penalty
    alpha_ols: float = 1e-3  # near least squares: the gate's probe
    n_folds: int = prereg_stats.N_OOF_FOLDS
    fold_seed: int = prereg_stats.OOF_FOLD_SEED
    gate_principal: Tuple[int, ...] = (0, 1, 3, 7, 15, 31, 63, 127)  # principal directions 1, 2, 4, ..., 128
    gate_n_random: int = 8
    gate_n_draws: int = 4
    gate_dir_seed: int = 20261202
    gate_noise_seed: int = 20261203
    gate_tol_clean: float = 0.01  # noise-free linear targets: every view within this of 1
    gate_tol_all: float = 0.05  # noisy linear targets, all patterns
    gate_tol_band: float = 0.10  # noisy linear targets, each headline band
    n_twins: int = 8
    twin_seed: int = 20261204

    def views(self, m: int) -> Tuple[Tuple[int, int], ...]:
        """The pattern ranges every sum is kept for: the bands, the strong band, the weak band, all m patterns."""
        return (*self.bands, self.strong, self.weak, (0, m))


def to_views(x: np.ndarray, views: Sequence[Tuple[int, int]]) -> np.ndarray:
    """Sums of x (..., m) over each pattern range: (..., len(views))."""
    return np.stack([x[..., lo:hi].sum(-1) for lo, hi in views], axis=-1)


def half_rows(k: int, seed: int, position: int, n_splits: int) -> np.ndarray:
    """(n_splits, 2, k // 2) positions of an anchor's k neighbours: n_splits random splits into two halves, from the
    anchor's own streams [seed, position, split]. No label enters, so every label and twin shares the halves, and a
    run on a subset of anchors draws the same halves as the full run."""
    half = k // 2
    out = np.empty((n_splits, 2, half), dtype=np.int64)
    for s in range(n_splits):
        perm = np.random.default_rng([seed, position, s]).permutation(k)
        out[s, 0], out[s, 1] = perm[:half], perm[half : 2 * half]
    return out


def quad_coef(A: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Least-squares coefficients (1 + d + m, t) of the columns of T (r, t) on the quadratic design A (r, 1 + d + m)."""
    q, r = np.linalg.qr(A)
    return cast(np.ndarray, solve_triangular(r, q.T @ T))


def components(A: np.ndarray, T: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Components on the patterns V (m, m; columns) of the Hessians of the least-squares chart quadratics of the
    columns of T (r, t), given the quadratic design A (r, 1 + d + m) of the rows: (m, t). The Hessian is packed as
    ``sym_flatten`` does (off-diagonals times sqrt 2), the packing the patterns are stored in."""
    m = V.shape[0]
    d = A.shape[1] - 1 - m
    coef = quad_coef(A, T)
    iu, ju = np.triu_indices(d)
    return cast(np.ndarray, V.T @ (coef[1 + d :] * np.where(iu == ju, 1.0, np.sqrt(2.0))[:, None]))


def anchor_sums(
    Xp: np.ndarray,
    Q: np.ndarray,
    V: np.ndarray,
    Y: np.ndarray,
    P: np.ndarray,
    mix: np.ndarray,
    finite: np.ndarray,
    position: int,
    cfg: R1Config,
) -> Dict[str, np.ndarray]:
    """One anchor and one set of columns that share their rows. Xp (k, D): the neighbours minus the anchor; Q (D, d):
    the tangent frame; V (m, m): the patterns; Y (k, c): the fitted columns; P (a, k, c): their out-of-fold
    predictions at each of a penalties; mix (t, c): target i is the combination Y @ mix[i], and its prediction
    P @ mix[i]; finite (k,): the rows that are fitted. Returns, per pattern and averaged over the splits:

      HH (t, m)     h_A h_B
      N (a, t, m)   (kappa_A h_B + kappa_B h_A) / 2
      KK (a, t, m)  kappa_A kappa_B

    All NaN when fewer than ``min_finite`` rows are finite or a half holds too few rows for the fit."""
    m = V.shape[0]
    n_pen, c = P.shape[0], Y.shape[1]
    t = mix.shape[0]
    out = {"HH": np.zeros((t, m)), "N": np.zeros((n_pen, t, m)), "KK": np.zeros((n_pen, t, m))}
    nan = {k: np.full(v.shape, np.nan) for k, v in out.items()}
    if int(finite.sum()) < cfg.min_finite:
        return nan
    A = quad_design(Xp @ Q)
    T = np.concatenate([Y, *P], axis=1)
    for split in half_rows(Xp.shape[0], cfg.split_seed, position, cfg.n_splits):
        H, K = [], []
        for rows in split:
            rows = rows[finite[rows]]
            if rows.size < 2 * A.shape[1]:
                return nan
            C = components(A[rows], T[rows], V)
            H.append(C[:, :c] @ mix.T)  # (m, t)
            K.append(np.stack([C[:, c * (1 + a) : c * (2 + a)] @ mix.T for a in range(n_pen)]))  # (a, m, t)
        out["HH"] += (H[0] * H[1]).T
        out["N"] += 0.5 * (K[0] * H[1] + K[1] * H[0]).transpose(0, 2, 1)
        out["KK"] += (K[0] * K[1]).transpose(0, 2, 1)
    return {k: v / cfg.n_splits for k, v in out.items()}


def local_r2s(Y: np.ndarray, P: np.ndarray, mix: np.ndarray, neigh: np.ndarray) -> Dict[str, np.ndarray]:
    """Each target's local R^2 at each anchor: the R^2 of its out-of-fold prediction on the anchor's neighbours,
    about their own mean, by ``local_r2_panel`` as the reliability arrays' ``full_r2`` is computed. Y (n, c): the
    fitted columns, NaN on rows that are not fitted; P (a, n, c): their predictions; mix (t, c) as ``anchor_sums``;
    neigh (anchors, k). Returns local_r2 (a, t, anchors) and each target's local variance local_lv (t, anchors)."""
    T, PT = Y @ mix.T, P @ mix.T
    panels = [
        [local_r2_panel(T[:, j], PT[a][:, j], neigh, prereg_stats.MIN_FINITE_NEIGHBOURS) for j in range(T.shape[1])]
        for a in range(P.shape[0])
    ]
    return {
        "local_r2": np.array([[p["r2"] for p in row] for row in panels]),
        "local_lv": np.array([p["local_label_variance"] for p in panels[0]]),
    }


def oof_probe(X: np.ndarray, Y: np.ndarray, penalties: Sequence[Sequence[float]], cfg: R1Config) -> np.ndarray:
    """The paper's probe on rows that are all finite: ridge on the embedding coordinates with a fitted intercept, out
    of fold on KFold(n_folds, shuffled, the paper's seed). ``penalties`` lists, for each probe, the penalty of each
    fold (the tuned probe has one per fold; a fixed penalty repeats). Returns (len(penalties), n, t)."""
    folds = np.empty(X.shape[0], dtype=np.int64)
    for f, (_, te) in enumerate(KFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.fold_seed).split(X)):
        folds[te] = f
    grid = sorted({float(a) for pen in penalties for a in pen})
    path = ridge_oof(X, Y, folds, grid)
    out = np.empty((len(penalties),) + Y.shape)
    for i, pen in enumerate(penalties):
        if len(pen) != cfg.n_folds:
            raise ValueError(f"{len(pen)} fold penalties for {cfg.n_folds} folds")
        for f, alpha in enumerate(pen):
            in_fold = folds == f
            out[i][in_fold] = path[grid.index(float(alpha))][in_fold]
    return out


def paper_gaps(
    X: np.ndarray, y: np.ndarray, preds: np.ndarray, tuned: Sequence[Sequence[float]], cfg: R1Config
) -> list[float]:
    """Is ``oof_probe`` the paper's probe on these rows? The largest difference, in units of y's standard deviation,
    between out-of-fold predictions ``preds`` (at the fixed penalty, then at each tuple of ``tuned`` fold penalties)
    and the paper's own code path: ``oof_ridge_predictions`` and ``oof_fold_alphas``. X and y hold finite rows only."""
    paper = [oof_ridge_predictions(X, y, cfg.alpha_fixed, cfg.n_folds, cfg.fold_seed)]
    paper += [oof_fold_alphas(X, y, pen, cfg.n_folds, cfg.fold_seed) for pen in tuned]
    return [float(np.abs(p - q).max() / y.std()) for p, q in zip(preds, paper)]


def r2(y: np.ndarray, p: np.ndarray) -> float:
    """Out-of-fold R^2 of the predictions p against y."""
    return float(1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def noise_sd(s: np.ndarray, p_s: np.ndarray, eps: np.ndarray, p_eps: np.ndarray, target: float) -> float:
    """The sigma at which s + sigma eps has out-of-fold R^2 ``target``, given the out-of-fold predictions p_s of s and
    p_eps of eps by the same probe. The probe is linear in the label, so the prediction of s + sigma eps is
    p_s + sigma p_eps and the R^2 is a ratio of two quadratics in sigma; no refit is needed. Bisection: the R^2 falls
    as sigma grows. Raises when s alone already reads below the target."""

    def at(sigma: float) -> float:
        return r2(s + sigma * eps, p_s + sigma * p_eps)

    if at(0.0) < target:
        raise ValueError(f"the noise-free out-of-fold R^2 {at(0.0):.4f} is already below the target {target:.4f}")
    lo, hi = 0.0, float(s.std() / eps.std())
    while at(hi) > target:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:  # lo and hi are adjacent floats: further steps would change neither
            break
        lo, hi = (mid, hi) if at(mid) > target else (lo, mid)
    return 0.5 * (lo + hi)


def gate_directions(X: np.ndarray, cfg: R1Config) -> np.ndarray:
    """(D, J) unit directions of the gate's linear targets: the principal directions of the centred embeddings at the
    ranks ``gate_principal``, then ``gate_n_random`` random directions from the gate's seed."""
    Xc = X - X.mean(0)
    w, E = np.linalg.eigh(Xc.T @ Xc)
    principal = E[:, np.argsort(w)[::-1]][:, list(cfg.gate_principal)]
    G = np.random.default_rng(cfg.gate_dir_seed).standard_normal((X.shape[1], cfg.gate_n_random))
    return np.concatenate([principal, G / np.linalg.norm(G, axis=0)], axis=1)


def gate_columns(
    X: np.ndarray, table: Dict[str, Dict[str, Any]], cfg: R1Config
) -> Tuple[np.ndarray, float, float, int]:
    """The gate's columns: per direction of ``gate_directions``, its standardised linear function, then
    ``gate_n_draws`` standard normal noise columns from the gate's seeds. Also the tuned penalty and the R^2 the noisy
    copies are matched to (the medians of the labels' committed alpha* and out-of-fold R^2 in ``table``), and the
    columns per direction."""
    star = float(np.median([t["alpha_star"] for t in table.values()]))
    target = float(np.median([t["oof_r2"] for t in table.values()]))
    S = standardise(X @ gate_directions(X, cfg))
    n_dir, n_draws = S.shape[1], cfg.gate_n_draws
    width = 1 + n_draws  # per direction: its linear function, then its noise columns
    Y = np.empty((X.shape[0], n_dir * width))
    for j in range(n_dir):
        Y[:, j * width] = S[:, j]
        Y[:, j * width + 1 : (j + 1) * width] = noise_columns(
            X.shape[0], [(cfg.gate_noise_seed, j, r) for r in range(n_draws)]
        )
    return Y, star, target, width


def twin_mix(sigmas: np.ndarray, with_label: bool) -> np.ndarray:
    """The targets as combinations of the fitted columns. With a label the columns are [y, s, eps_1, ..., eps_n] and
    the targets are y, s and the n twins s + sigma_j eps_j. Without one (the gate) the columns are
    [s, eps_1, ..., eps_n] and the targets are s and its n noisy copies."""
    n = len(sigmas)
    lead = 2 if with_label else 1
    mix = np.zeros((lead + n, lead + n))
    mix[np.arange(lead), np.arange(lead)] = 1.0
    mix[lead:, lead - 1] = 1.0
    mix[np.arange(lead, lead + n), np.arange(lead, lead + n)] = sigmas
    return mix


def standardise(v: np.ndarray) -> np.ndarray:
    """Columns centred and scaled to unit variance."""
    return cast(np.ndarray, (v - v.mean(0)) / v.std(0))


def noise_columns(n: int, seeds: Sequence[Sequence[int]]) -> np.ndarray:
    """One standard normal column of n rows per seed: (n, len(seeds))."""
    return np.stack([np.random.default_rng(list(seed)).standard_normal(n) for seed in seeds], axis=1)


def matched_sigmas(cols: np.ndarray, preds: np.ndarray, target: float) -> np.ndarray:
    """For columns [s, eps_1, ...] and their predictions by one probe (n, 1 + len), the noise level of each draw at
    which s + sigma eps_j has out-of-fold R^2 ``target`` under that probe."""
    return np.array(
        [noise_sd(cols[:, 0], preds[:, 0], cols[:, j], preds[:, j], target) for j in range(1, cols.shape[1])]
    )
