"""K2 of the planted-label test: what does one weight for all neighbourhoods cost against a probe per neighbourhood?

We write three kinds of label on all rows, each standardised over the rows. With z the whitened decoder latent of a
row: even_j = (1/2) z^T B_j z, whose curvature keeps its sign; flip_j = sign(z_1) even_j, whose curvature reverses
across the hyperplane z_1 = 0 (the flip boundary); linear_j = v_j . x, the control, which a probe can fit exactly.

On a set of rows of a patch the label's curved part c is its least-squares chart quadratic minus its chart-affine
fit. The captured share of a probe is the regression coefficient of its out-of-fold prediction p on c, pooled over
anchors: sum <p, c> / sum <c, c>. It is 1 when the probe reproduces the curved part and 0 when it reads none of it.
c is orthogonal to every affine function of the chart, so the probe's slope and offset do not enter. The global probe
is the paper's ridge on all rows; the local probe is ridge on the scored rows of one patch.

Two scorings. "full" uses the anchor's whole patch. "side" uses only the neighbours on the anchor's side of the flip
boundary, for the chart fits, the local probe and the score. There a flip label is its even partner up to sign and an
affine map, so the local probe captures exactly the same share of both and the comparison isolates the global probe.

A second copy of every label carries Gaussian noise at the level of the real labels (``noise_variance``). At a fixed
penalty a prediction is linear in the label and the noise is independent of c, so noise leaves the expected captured
share where it was. What it changes is the penalty a label selects, which is chosen here from the noisy label alone.

Design, statistics and predictions are fixed in curvature-experiment/results/planted-k/PREREGISTRATION.md, section 6.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Sequence, Tuple, cast

import numpy as np
from sklearn.model_selection import KFold

from curvyprobes.config import prereg_stats
from curvyprobes.experiments.planted_labels import N_FOLDS, affine_oof, fold_ids, ridge_oof
from curvyprobes.geometry.algebra import quad_design


KINDS = ("even", "flip", "linear")


SCORINGS = ("full", "side")


@dataclass(frozen=True, slots=True)
class K2Config:
    """The pre-registered K2 constants; the unit tests shrink them to fit a small synthetic sheet."""

    n_draws: int = 8
    label_seed: int = 20261122
    noise_seed: int = 20261123
    fold_seed: int = 20261124
    n_folds: int = N_FOLDS
    global_fold_seed: int = prereg_stats.OOF_FOLD_SEED
    alpha_fixed: float = prereg_stats.ALPHA_RIDGE  # the paper's pinned penalty
    alpha_ols: float = 1e-3  # near least squares: a descriptor, scored against no prediction
    local_grid: Tuple[float, ...] = tuple(10.0 ** (-3.0 + i / 2.0) for i in range(11))
    light: int = 2  # grid index of 0.01, best for a noise-free label
    heavy: int = 5  # grid index of 0.316
    min_side: int = 512  # an anchor is scored on its own side when at least this many neighbours are there

    @property
    def n_labels(self) -> int:
        return len(KINDS) * self.n_draws

    def column(self, kind: str, draw: int, noisy: bool = False) -> int:
        """Column of a fitted label: the noise-free labels by kind then draw, then their noisy copies."""
        return int(noisy) * self.n_labels + KINDS.index(kind) * self.n_draws + draw


def _unit(v: np.ndarray) -> np.ndarray:
    return cast(np.ndarray, (v - v.mean(0)) / v.std(0))


def whiten(Z: np.ndarray) -> np.ndarray:
    """The latents centred and multiplied by the inverse Cholesky factor of their covariance: identity covariance,
    and a first coordinate that is the first latent coordinate centred and rescaled."""
    L = np.linalg.cholesky(np.cov(Z.T))
    return cast(np.ndarray, np.linalg.solve(L, (Z - Z.mean(0)).T).T)


def plant(Z: np.ndarray, X: np.ndarray, cfg: K2Config) -> Tuple[np.ndarray, np.ndarray]:
    """The noise-free labels (n, 3 n_draws), columns by kind then draw, and each row's side of the flip boundary
    (n,), True where z_1 > 0. One stream: the n_draws matrices B_j, then the n_draws vectors v_j."""
    rng = np.random.default_rng(cfg.label_seed)
    Zw = whiten(Z)
    G = rng.standard_normal((cfg.n_draws, Zw.shape[1], Zw.shape[1]))
    v = rng.standard_normal((cfg.n_draws, X.shape[1]))
    even = _unit(0.5 * np.einsum("ni,jik,nk->nj", Zw, (G + G.transpose(0, 2, 1)) / 2.0, Zw))
    side = Zw[:, 0] > 0
    flip = _unit(np.where(side, 1.0, -1.0)[:, None] * even)
    return np.concatenate([even, flip, _unit(X @ v.T)], axis=1), side


def chart_fit(u: np.ndarray, Y: np.ndarray) -> Dict[str, np.ndarray]:
    """Least-squares chart quadratic and chart-affine fit of each column of Y on the chart points u: the curved part
    c (their difference) and the total and residual sums of squares of the quadratic fit."""
    A = quad_design(u)
    aff = A[:, : 1 + u.shape[1]]
    quad = A @ np.linalg.lstsq(A, Y, rcond=None)[0]
    return {
        "c": quad - aff @ np.linalg.lstsq(aff, Y, rcond=None)[0],
        "sst": ((Y - Y.mean(0)) ** 2).sum(0),
        "rss": ((Y - quad) ** 2).sum(0),
    }


def noise_variance(rss: np.ndarray, sst: np.ndarray, n_rows: int, n_coef: int, target: float) -> float:
    """The noise variance v at which a label sits at the real noise level.

    For a real label the committed record holds the median over anchors of RSS / SST, the share of a patch's label
    variance its own chart quadratic leaves unexplained; ``target`` is that share. Independent noise of variance v
    adds v (n_rows - n_coef) to the expected RSS of a patch and v (n_rows - 1) to its expected SST. v solves
    median over anchors of (rss + v (n_rows - n_coef)) / (sst + v (n_rows - 1)) = target, by bisection. A label that
    already sits at or above the target gets 0."""
    share: Callable[[float], float] = lambda v: float(
        np.median((rss + v * (n_rows - n_coef)) / (sst + v * (n_rows - 1)))
    )
    if share(0.0) >= target:
        return 0.0
    if target >= (n_rows - n_coef) / (n_rows - 1):
        raise ValueError(f"noise target {target} is not reachable with {n_coef} coefficients on {n_rows} rows")
    lo, hi = 0.0, float(np.median(sst)) / n_rows
    while share(hi) < target:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if share(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def add_noise(Y: np.ndarray, variance: np.ndarray, cfg: K2Config) -> np.ndarray:
    """The noisy copies y + sigma eps. ``variance`` (n_labels,) is each noise-free label's own noise variance; a flip
    label takes the variance and the noise draw of its even partner, since on each side of the boundary the two are
    the same function up to sign. eps comes from the stream [noise_seed, draw, 0] for the even and flip pair and
    [noise_seed, draw, 1] for the linear label."""
    out = Y.copy()
    for j in range(cfg.n_draws):
        pair = np.random.default_rng([cfg.noise_seed, j, 0]).standard_normal(Y.shape[0])
        sd = np.sqrt(variance[cfg.column("even", j)])
        out[:, cfg.column("even", j)] += sd * pair
        out[:, cfg.column("flip", j)] += sd * pair
        own = np.random.default_rng([cfg.noise_seed, j, 1]).standard_normal(Y.shape[0])
        out[:, cfg.column("linear", j)] += np.sqrt(variance[cfg.column("linear", j)]) * own
    return out


def global_oof(X: np.ndarray, Y: np.ndarray, alphas: Sequence[float], cfg: K2Config) -> np.ndarray:
    """The paper's global probe: ridge on all rows with a fitted intercept, out of fold on the paper's folds
    (KFold, shuffled, the pre-registered seed), at each penalty: (len(alphas), n, t)."""
    folds = np.empty(X.shape[0], dtype=np.int64)
    for f, (_, te) in enumerate(KFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.global_fold_seed).split(X)):
        folds[te] = f
    return ridge_oof(X, Y, folds, alphas)


def _r2(Y: np.ndarray, P: np.ndarray, sst: np.ndarray, refit_offset: bool = False) -> np.ndarray:
    """R^2 of predictions P (..., k, t) against Y (k, t); with ``refit_offset`` the mean residual is removed first,
    which gives a probe fitted elsewhere the patch's own offset."""
    E = Y - P
    if refit_offset:
        E = E - E.mean(-2, keepdims=True)
    return cast(np.ndarray, 1.0 - (E**2).sum(-2) / sst)


def k2_at_anchor(
    Xp: np.ndarray,
    Q: np.ndarray,
    own: np.ndarray,
    Yc: np.ndarray,
    Yfit: np.ndarray,
    Pg: np.ndarray,
    position: int,
    cfg: K2Config,
) -> Dict[str, np.ndarray]:
    """One anchor. Xp (k, D): the neighbours minus the anchor; Q (D, d): the tangent frame; own (k,): the neighbours
    on the anchor's side of the flip boundary; Yc (k, T): the noise-free labels; Yfit (k, F): the labels the probes
    were fitted on, the noise-free ones then their noisy copies (F = 2T); Pg (G, k, F): the global probe's out-of-fold
    predictions. Every array returned has a leading axis over the scorings (full, side); with L local penalties:

      den (2, T)           <c, c>, c the curved part of the noise-free label on the scored rows
      num_global (2, G, F) <p, c> for the global probe
      num_local (2, L, F)  <p, c> for the local probe, out of fold on the scored rows
      r2_local (2, L, F)   the local probe's out-of-fold R^2 against the label it was fitted on
      r2_flat (2, F)       the same for the flat readout
      r2_global (2, G, F)  the global probe's R^2 on the scored rows, with the patch's own offset
      curved (2, T)        <c, c> over the label's total sum of squares
      not_quadratic (2, T) share of the label's variance its chart quadratic does not fit
      n_rows (2,)          scored rows

    An anchor with fewer than ``min_side`` neighbours on its side is NaN under "side". When every neighbour is on its
    side the two scorings are the same computation, done once."""
    T, F = Yc.shape[1], Yfit.shape[1]
    shapes = {"den": (T,), "num_global": (Pg.shape[0], F), "num_local": (len(cfg.local_grid), F), "r2_local": (len(cfg.local_grid), F),
              "r2_flat": (F,), "r2_global": (Pg.shape[0], F), "curved": (T,), "not_quadratic": (T,), "n_rows": ()}  # fmt: skip
    out = {k: np.full((len(SCORINGS),) + s, np.nan) for k, s in shapes.items()}
    for i, rows in enumerate((np.ones(own.shape[0], dtype=bool), own)):
        out["n_rows"][i] = rows.sum()
        if i == 1 and rows.all():
            for k in shapes:
                out[k][1] = out[k][0]
            continue
        if i == 1 and rows.sum() < cfg.min_side:
            continue
        u, y = Xp[rows] @ Q, Yfit[rows]
        fit = chart_fit(u, Yc[rows])
        c = np.tile(fit["c"], (1, F // T))
        folds = fold_ids(u.shape[0], cfg.fold_seed, position, cfg.n_folds)
        Pl = ridge_oof(Xp[rows], y, folds, cfg.local_grid)
        sst = ((y - y.mean(0)) ** 2).sum(0)
        out["den"][i] = (fit["c"] ** 2).sum(0)
        out["num_global"][i] = (Pg[:, rows] * c).sum(1)
        out["num_local"][i] = (Pl * c).sum(1)
        out["r2_local"][i] = _r2(y, Pl, sst)
        out["r2_flat"][i] = _r2(y, affine_oof(u, y, folds), sst)
        out["r2_global"][i] = _r2(y, Pg[:, rows], sst, refit_offset=True)
        out["curved"][i] = out["den"][i] / fit["sst"]
        out["not_quadratic"][i] = fit["rss"] / fit["sst"]
    return out
