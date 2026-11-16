"""Numerics of the local-probe stage: does a probe that bends differently in each neighbourhood read more of the label?

At an anchor we take stage R1's five random half-splits of the neighbours (real_r1_fit.half_rows). For each split and
each half, every refit is fitted on that half and scored on the other, so all arms are scored on the same held-out
rows and a label enters a fit only through its training half.

The arms. "optimal" is the paper's tuned global probe, out of fold on the paper's folds. "level" adds the
neighbourhood's mean residual on the training half, so no later arm gains from a shift of level alone. Each refit is
"level" plus a ridge correction on one block of 136 features, fitted to the optimal probe's residuals on the training
half, its penalty chosen by exact leave-one-out inside the half over a grid that includes no correction:

- "bend": the decoder's in-sphere normal coordinates n_k . (x - x0), one per bending pattern. A weight t_k along n_k
  bends the probe by t_k sigma_k V_k and, at the anchor, leaves its slope alone.
- "sheet": the decoder's own heights sigma_k (1/2) u^T V_k u, which is what n_k . (x - x0) is on the sheet to second
  order. It has no part off the sheet, so "bend" minus "sheet" is what the bend refit owes to the scatter off it.
- "quad": the 136 chart monomials (1/2) u_i u_j: any quadratic in the chart, the ceiling for a curvature-only refit.

Every block is residualized on the chart-affine terms (1, u) over the training half and scaled to unit mean variance
there, so the correction changes the probe's curvature and not its slope or level. The same linear map is applied at
the scored rows.

The gain split. A step from "level" to a refit changes the prediction by D, a function of the embedding that the
training half fixes. Over the whole patch D is split into its least-squares chart-affine part, its chart-quadratic part
beyond that (curved), and the rest (off-chart). The held-out squared error is reduced in that order; the three
reductions add up to the step's gain. After residualization the straight-line part should be near zero; it is kept as
a check.

The shadow. Stage R1's cross-fit sums N, HH, KK for every arm, with an arm's curvature on a half taken from its fit on
that half, paired across halves as in stage R1, so a fit's curvature never meets its own training labels' noise. For
"optimal" these are stage R1's own sums. The unread curvature in patch variance is the cross-fit energy of the curved
part of the error y - p over the patch, the two factors again from the two halves.

Design, constants and predictions: curvature-experiment/results/local-probes/PREREGISTRATION.md.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, cast

import numpy as np

from curvyprobes.experiments.planted_labels import heights
from curvyprobes.experiments.real_r1_fit import R1Config, half_rows, quad_coef, to_views
from curvyprobes.geometry.algebra import quad_design
from curvyprobes.geometry.ii_spectrum import sym_flatten
from curvyprobes.geometry.local_fit import _ii_on, in_sphere


ARMS = ("optimal", "level", "bend", "sheet", "quad")


REFITS = ("bend", "sheet", "quad")


PENALTIES = ("fixed", "tuned")  # the optimal probe at alpha = 100 and at alpha*, in the order of every penalty axis


PARTS = ("straight", "curved", "off_chart")


@dataclass(frozen=True, slots=True)
class LocalConfig:
    """The pre-registered constants; the unit tests shrink them to fit a small synthetic sheet."""

    r1: R1Config = R1Config()  # stage R1's halves, views and anchor entry rule
    grid: Tuple[float, ...] = tuple(10.0 ** (-2.0 + i / 2.0) for i in range(13)) + (float("inf"),)


def bending_frames(J: np.ndarray, Hess: np.ndarray, image: np.ndarray) -> Dict[str, np.ndarray]:
    """Per anchor, from the decoder's Jacobian, Hessian and image: the tangent frame Q (b, D, d), the strengths s
    (b, m), the patterns V (b, m, m; columns) and their normal directions U (b, D, m), all from one singular value
    decomposition of the in-sphere second fundamental form M = U diag(s) V^T (D x m, the radial direction removed).
    So n_k = U[:, k] bends a probe by s_k V_k. Q, s and V are those of ``ii_frames(radial=True, traceless=False)``."""
    geo = _ii_on(J, Hess)
    U, s, Vt = np.linalg.svd(sym_flatten(in_sphere(geo["II_on"], image)), full_matrices=False)
    return {"Q": geo["Q"], "s": s, "V": np.swapaxes(Vt, 1, 2), "U": U}


def loo_ridge(F: np.ndarray, R: np.ndarray, grid: Tuple[float, ...]) -> Dict[str, np.ndarray]:
    """Ridge of each column of R (n, t) on the features F (n, p) with a free intercept, its penalty chosen per column by
    exact leave-one-out over ``grid`` (an infinite penalty fits the intercept alone). The intercept is not penalised,
    so with centred features the hat matrix is 11^T/n + Fc (Fc^T Fc + alpha)^-1 Fc^T and the leave-one-out residual is
    e_i / (1 - h_ii). A tie goes to the larger penalty. Returns the chosen grid index ``arg`` (t,), the weights
    ``coef`` (p, t) and the means ``mF``, ``mR``."""
    n = F.shape[0]
    mF, mR = F.mean(0), R.mean(0)
    Fc, Rc = F - mF, R - mR
    e, E = np.linalg.eigh(Fc.T @ Fc)
    e = np.maximum(e, 0.0)
    Zs = Fc @ E
    ZR = Zs.T @ Rc
    Z2 = Zs**2
    best = np.full(R.shape[1], np.inf)
    arg = np.zeros(R.shape[1], dtype=np.int64)
    for g in range(len(grid) - 1, -1, -1):  # from the largest penalty down, so a tie keeps the larger one
        if np.isinf(grid[g]):
            fit, h = np.zeros_like(Rc), np.full(n, 1.0 / n)
        else:
            f = 1.0 / (e + grid[g])
            fit, h = Zs @ (f[:, None] * ZR), 1.0 / n + Z2 @ f
        mse = (((Rc - fit) / (1.0 - h)[:, None]) ** 2).mean(0) if h.max() < 1.0 - 1e-9 else np.full(R.shape[1], np.inf)
        better = mse < best
        best[better], arg[better] = mse[better], g
    coef = np.zeros((F.shape[1], R.shape[1]))
    for g in np.unique(arg):
        if not np.isinf(grid[g]):
            cols = arg == g
            coef[:, cols] = E @ (ZR[:, cols] / (e + grid[g])[:, None])
    return {"arg": arg, "coef": coef, "mF": mF, "mR": mR}


def curvature_block(F: np.ndarray, affine: np.ndarray, train: np.ndarray) -> Tuple[np.ndarray, float]:
    """The block F (k, p) at every row of the patch, minus its least-squares fit by the chart-affine design ``affine``
    (k, 1 + d) over the training rows, divided by the square root of its mean variance there: a block with no
    chart-affine part on the training rows, on a common scale for the penalty grid. Returns it and that scale."""
    coef = np.linalg.lstsq(affine[train], F[train], rcond=None)[0]
    out = F - affine @ coef
    scale = float(np.sqrt((out[train] ** 2).mean()))
    return out / scale, scale


def chart_bases(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Orthonormal bases, over the given rows, of the chart-affine functions (k, 1 + d) and of the chart quadratics
    (k, 1 + d + m), the second extending the first."""
    Qq, _ = np.linalg.qr(quad_design(u))
    return Qq[:, : 1 + u.shape[1]], Qq


def split_gain(
    y: np.ndarray, p: np.ndarray, D: np.ndarray, rows: np.ndarray, bases: Tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    """(3, t) reductions of the held-out squared error sum over ``rows`` when the predictions p (len(rows), t) move by
    D (k, t), D given at every row of the patch: first by D's chart-affine part, then by its curved part, then by the
    rest. Their sum is the whole reduction. ``bases`` from ``chart_bases`` on all k rows."""
    Qa, Qq = bases
    affine = Qa @ (Qa.T @ D)
    quadratic = Qq @ (Qq.T @ D)
    out = np.empty((len(PARTS), D.shape[1]))
    sse = ((y - p) ** 2).sum(0)
    for i, part in enumerate((affine, quadratic - affine, D - quadratic)):
        p = p + part[rows]
        new = ((y - p) ** 2).sum(0)
        out[i], sse = sse - new, new
    return out


def anchor_arms(
    Xp: np.ndarray,
    Q: np.ndarray,
    s: np.ndarray,
    V: np.ndarray,
    U: np.ndarray,
    Y: np.ndarray,
    P: np.ndarray,
    finite: np.ndarray,
    position: int,
    cfg: LocalConfig,
) -> Optional[Dict[str, np.ndarray]]:
    """One anchor. Xp (k, D): the neighbours minus the anchor; Q (D, d), s (m,), V (m, m), U (D, m): the tangent frame,
    strengths, patterns and normal directions (``bending_frames``); Y (k, t): the targets; P (a, k, t): their global
    out-of-fold predictions at each of a penalties; finite (k,): the rows where the targets are defined. Returns, with
    r indexing ARMS, f REFITS and v stage R1's views:

      sse (a, r, t), sst (t)   held-out squared error of each arm, and about each held-out half's own mean, summed over
                               the 2 n_splits held-out halves
      gain (a, f, 3, t)        the held-out gain of each refit over "level", split into PARTS, summed likewise
      HH (t, v); N, KK (a, r, t, v)  stage R1's cross-fit sums for each arm
      unread (a, r, t)         the curved part of the error y - p that each arm leaves, in patch variance: for a refit,
                               the function it fitted on one half, against the label's curvature fitted on the other
      curved (t,)              the same for the target itself
      bend_vs_unread (a, 2, t) the bends the "bend" refit fitted on one half, t_k s_k, against the optimal probe's
                               unread pattern amounts h - kappa on the other: their cross-fit product, and the
                               unread amounts' own
      arg (a, f, t, n_grid)    how often each grid penalty was chosen

    The cross-fit sums are averaged over the splits. None when fewer than ``min_finite`` rows are finite or a half holds
    too few rows for the chart quadratic."""
    r1 = cfg.r1
    t, n_pen, m = Y.shape[1], P.shape[0], V.shape[0]
    if int(finite.sum()) < r1.min_finite:
        return None
    # Everything below works on the finite rows only (a target or its prediction is NaN elsewhere), with stage R1's
    # halves drawn on all neighbours and then restricted, so a label with missing rows keeps the same halves.
    keep = np.flatnonzero(finite)
    where = np.full(Xp.shape[0], -1)
    where[keep] = np.arange(keep.size)
    splits = [
        [where[rows[finite[rows]]] for rows in split]
        for split in half_rows(Xp.shape[0], r1.split_seed, position, r1.n_splits)
    ]
    Xp, Y, P = Xp[keep], Y[keep], P[:, keep]
    k = keep.size
    u = Xp @ Q
    d = u.shape[1]
    A = quad_design(u)
    affine = A[:, : 1 + d]
    bases = chart_bases(u)
    curved_fn = A[:, 1 + d :] - bases[0] @ (bases[0].T @ A[:, 1 + d :])  # each monomial's curved part over the patch
    Qc = bases[1][:, 1 + d :]  # orthonormal basis of the curved functions over the patch
    monomials = heights(u)
    raw = {"bend": Xp @ U, "sheet": (monomials @ V) * s, "quad": monomials}
    pack = np.where(np.triu_indices(d)[0] == np.triu_indices(d)[1], 1.0, np.sqrt(2.0))[:, None]
    views = r1.views(m)
    n_r, n_f = len(ARMS), len(REFITS)
    out = {
        "sse": np.zeros((n_pen, n_r, t)),
        "sst": np.zeros(t),
        "gain": np.zeros((n_pen, n_f, len(PARTS), t)),
        "HH": np.zeros((t, len(views))),
        "N": np.zeros((n_pen, n_r, t, len(views))),
        "KK": np.zeros((n_pen, n_r, t, len(views))),
        "unread": np.zeros((n_pen, n_r, t)),
        "curved": np.zeros(t),
        "bend_vs_unread": np.zeros((n_pen, 2, t)),
        "arg": np.zeros((n_pen, n_f, t, len(cfg.grid)), dtype=np.int64),
    }
    rep_pen = np.repeat(np.arange(n_pen), t)
    rep_col = np.tile(np.arange(t), n_pen)
    for halves in splits:
        if min(h.size for h in halves) < 2 * A.shape[1]:
            return None
        hess_y, hess_arm, arm_curved, bends = [], [], [], []
        for i, train in enumerate(halves):
            test = halves[1 - i]
            R = np.concatenate([Y[train] - P[a][train] for a in range(n_pen)], axis=1)  # (n, a t)
            level = np.broadcast_to(R.mean(0), (k, n_pen * t))
            corr = {"optimal": np.zeros((k, n_pen * t)), "level": level}
            for f, name in enumerate(REFITS):
                F, scale = curvature_block(raw[name], affine, train)
                fit = loo_ridge(F[train], R, cfg.grid)
                corr[name] = (F - fit["mF"]) @ fit["coef"] + fit["mR"]
                np.add.at(out["arg"], (rep_pen, np.full_like(rep_pen, f), rep_col, fit["arg"]), 1)
                if name == "bend":
                    # the weight t_k on n_k is coef_k / scale (the residualization removes only chart-affine terms),
                    # and a weight t_k along n_k bends the probe by t_k s_k V_k
                    bends.append((fit["coef"] / scale * s[:, None]).reshape(m, n_pen, t).transpose(1, 0, 2))
            preds = {
                name: np.stack([P[a] + c[:, a * t : (a + 1) * t] for a in range(n_pen)]) for name, c in corr.items()
            }
            y = Y[test]
            out["sst"] += ((y - y.mean(0)) ** 2).sum(0)
            for a in range(n_pen):
                for r, name in enumerate(ARMS):
                    out["sse"][a, r] += ((y - preds[name][a][test]) ** 2).sum(0)
                for f, name in enumerate(REFITS):
                    D = preds[name][a] - preds["level"][a]
                    out["gain"][a, f] += split_gain(y, preds["level"][a][test], D, test, bases)
            cols = [Y[train]] + [preds[name][a][train] for a in range(n_pen) for name in ARMS]
            coef = quad_coef(A[train], np.concatenate(cols, axis=1))[1 + d :]
            hess_y.append(coef[:, :t])
            hess_arm.append(coef[:, t:].reshape(m, n_pen, n_r, t).transpose(1, 2, 0, 3))  # (a, r, m, t)
            # each arm's fitted function on this half, its curved part over the whole patch (k, a, r, t)
            fitted = np.stack([np.stack([preds[name][a] for name in ARMS], axis=1) for a in range(n_pen)], axis=1)
            arm_curved.append((Qc @ (Qc.T @ fitted.reshape(k, -1))).reshape(fitted.shape))
        hA, hB = (V.T @ (h * pack) for h in hess_y)
        kA, kB = (np.matmul((V * pack).T, h) for h in hess_arm)  # (a, r, m, t)
        out["HH"] += to_views((hA * hB).T, views)
        out["N"] += to_views((0.5 * (kA * hB + kB * hA)).transpose(0, 1, 3, 2), views)
        out["KK"] += to_views((kA * kB).transpose(0, 1, 3, 2), views)
        # unread = |c_y - c_p|^2 over the patch with c_y's noise kept out: c_y . c_y from the two halves, and c_y . c_p
        # from the half the arm was not fitted on
        cA, cB = (curved_fn @ h for h in hess_y)
        yy = (cA * cB).mean(0)
        out["curved"] += yy
        for c_y, c_p in ((cB, arm_curved[0]), (cA, arm_curved[1])):
            out["unread"] += 0.5 * (yy - 2.0 * (c_y[:, None, None, :] * c_p).mean(0) + (c_p**2).mean(0))
        uA, uB = (hA - kA[:, 0], hB - kB[:, 0])  # the optimal probe's unread pattern amounts, (a, m, t)
        out["bend_vs_unread"][:, 0] += 0.5 * (bends[0] * uB + bends[1] * uA).sum(1)
        out["bend_vs_unread"][:, 1] += (uA * uB).sum(1)
    for key in ("HH", "N", "KK", "unread", "curved", "bend_vs_unread"):
        out[key] = out[key] / r1.n_splits
    return out


def stack_anchors(rows: List[Optional[Dict[str, np.ndarray]]], like: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Per-anchor results stacked on a leading anchor axis; an anchor that did not enter is NaN (counts 0)."""
    out = {}
    for key, ref in like.items():
        blank = np.zeros_like(ref) if ref.dtype.kind == "i" else np.full(ref.shape, np.nan)
        out[key] = np.stack([blank if r is None else r[key] for r in rows])
    return out


def normal_shares(Xp: np.ndarray, Q: np.ndarray, s: np.ndarray, V: np.ndarray, U: np.ndarray) -> np.ndarray:
    """(3, m) what each normal coordinate n_k . (x - x0) is on the patch, its chart-affine part removed over the
    patch: the share of its variance that is the decoder's height s_k (1/2) u^T V_k u (squared correlation), the
    share that is any chart quadratic, and its regression slope on the decoder's height (1 on the decoder's sheet).
    The second minus the first is second-order structure along n_k that the decoder's sheet does not have."""
    u = Xp @ Q
    Qa, Qq = chart_bases(u)
    B = Xp @ U
    S = (heights(u) @ V) * s
    B, S = B - Qa @ (Qa.T @ B), S - Qa @ (Qa.T @ S)
    bs, ss, bb = (B * S).sum(0), (S * S).sum(0), (B * B).sum(0)
    return np.stack([bs**2 / (ss * bb), ((Qq.T @ B) ** 2).sum(0) / bb, bs / ss])


def heldout_shares(
    Xp: np.ndarray, Q: np.ndarray, s: np.ndarray, V: np.ndarray, U: np.ndarray, position: int, cfg: LocalConfig
) -> np.ndarray:
    """(3, m) the data-side check of the height share: the share of each normal coordinate n_k . (x - x0) that a
    second-order description fitted on one half of the patch explains on the other, over stage R1's halves both ways
    (squared error and variance about each held-out half's own mean, each summed over the held-out halves). Rows: the
    decoder's height s_k (1/2) u^T V_k u with one free coefficient; any chart quadratic by least squares (its 136
    coefficients carry a fitting cost, so a lower bound on what the data hold); any chart quadratic by ridge, its
    penalty chosen by leave-one-out over the refits' grid (``loo_ridge``). Every fit is to the coordinate with its
    chart-affine part over the training half removed, on features residualized the same way (``curvature_block``)."""
    u = Xp @ Q
    affine = quad_design(u)[:, : 1 + u.shape[1]]
    B, monomials = Xp @ U, heights(u)
    S = (monomials @ V) * s
    sse, sst = np.zeros((3, B.shape[1])), np.zeros(B.shape[1])
    for halves in half_rows(Xp.shape[0], cfg.r1.split_seed, position, cfg.r1.n_splits):
        for i, train in enumerate(halves):
            test = halves[1 - i]
            T = B - affine @ np.linalg.lstsq(affine[train], B[train], rcond=None)[0]
            mT = T[train].mean(0)
            Fh = curvature_block(S, affine, train)[0]
            Fh = Fh - Fh[train].mean(0)
            height = mT + Fh * ((Fh[train] * (T[train] - mT)).sum(0) / (Fh[train] ** 2).sum(0))
            Fq = curvature_block(monomials, affine, train)[0]
            Fq = Fq - Fq[train].mean(0)
            plain = mT + Fq @ np.linalg.lstsq(Fq[train], T[train] - mT, rcond=None)[0]
            fit = loo_ridge(Fq[train], T[train], cfg.grid)
            ridge = (Fq - fit["mF"]) @ fit["coef"] + fit["mR"]
            y = T[test]
            sst += ((y - y.mean(0)) ** 2).sum(0)
            for j, pred in enumerate((height, plain, ridge)):
                sse[j] += ((y - pred[test]) ** 2).sum(0)
    return cast(np.ndarray, 1.0 - sse / sst)


def planted_curvature(u: np.ndarray, V: np.ndarray, seed: int, position: int, n_draws: int, strong: int) -> np.ndarray:
    """(k, 2 n_draws) quadratics planted on one patch, known exactly: n_draws with a standard normal component on every
    pattern, then n_draws with components on the ``strong`` strongest patterns only, from the stream [seed, position].
    Each is (1/2) u^T H u with its chart-affine part over the patch removed, at unit variance over the patch."""
    rng = np.random.default_rng([seed, position])
    m = V.shape[0]
    comp = rng.standard_normal((m, 2 * n_draws))
    comp[strong:, n_draws:] = 0.0
    q = heights(u) @ (V @ comp)
    Qa, _ = chart_bases(u)
    q = q - Qa @ (Qa.T @ q)
    return cast(np.ndarray, q / q.std(0))


def oracle_split(
    Y: np.ndarray, P: np.ndarray, truth: np.ndarray, u: np.ndarray, position: int, cfg: LocalConfig
) -> np.ndarray:
    """(2, 3, t) the gain split of the step from the predictions P (k, t) to the noise-free truth (k, t), on the
    held-out halves of stage R1's splits: the parts ``split_gain`` returns, and the planted parts, the held-out energy
    of each of the step's components. With noise in Y the two agree up to the noise's cross terms."""
    bases = chart_bases(u)
    D = truth - P
    Qa, Qq = bases
    affine, quadratic = Qa @ (Qa.T @ D), Qq @ (Qq.T @ D)
    parts = (affine, quadratic - affine, D - quadratic)
    out = np.zeros((2, len(PARTS), Y.shape[1]))
    for split in half_rows(Y.shape[0], cfg.r1.split_seed, position, cfg.r1.n_splits):
        for rows in split:
            out[0] += split_gain(Y[rows], P[rows], D, rows, bases)
            out[1] += np.stack([(c[rows] ** 2).sum(0) for c in parts])
    return out
