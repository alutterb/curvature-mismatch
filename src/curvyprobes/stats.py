"""Rank statistics (spec 5.4 stats.py): the partial Spearman of pu_manifold/cross_split_curvature.py; the Freedman-Lane
null, p-values, FWER and the controlled partial (P3 step 5); the runner-file statistics (step 8); the overlap,
bootstrap and curvature-fit helpers of the capacity and split experiments."""

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, cast

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import rankdata, spearmanr

from curvyprobes.config import prereg_stats


EPS = 1e-12


def _rank_columns(C: np.ndarray) -> np.ndarray:
    return np.column_stack([rankdata(C[:, j]) for j in range(C.shape[1])])


def partial_spearman(x: Any, y: Any, controls: Optional[Any] = None) -> float:
    """Spearman rank correlation between x and y, optionally controlling for `controls`.

    A partial correlation taken in rank space (the source branch's "controlled ρ", with controls `log_knn_radius`,
    `local_label_variance` and `local_evaluation_count`). `controls`: `(n, c)` array of covariates, or None for the raw
    statistic. x, y and every control column are rank-transformed, x and y are residualised against the ranked
    controls (with intercept) by least squares, and the Pearson correlation of the residuals is returned.

    **This transform is why the source branch's `-0.240` at `d=16` differs from its raw `-0.412`: the covariates carry
    over half the raw association. Comparisons with those numbers must use the same transform.**
    """
    xv, yv = np.asarray(x, dtype=np.float64).ravel(), np.asarray(y, dtype=np.float64).ravel()
    if xv.shape != yv.shape:
        raise ValueError(f"x and y must have the same length; got {xv.shape} and {yv.shape}.")
    if xv.size < 3:
        raise ValueError("A rank correlation over fewer than three points is not a measurement.")
    rx, ry = rankdata(xv), rankdata(yv)
    if controls is None:
        return float(np.corrcoef(rx, ry)[0, 1])
    C = np.asarray(controls, dtype=np.float64)
    if C.ndim == 1:
        C = C[:, None]
    if C.shape[0] != xv.size:
        raise ValueError(f"controls must have one row per point; got {C.shape[0]} rows for {xv.size} points.")
    design = np.column_stack([np.ones(xv.size), _rank_columns(C)])

    def residual(v: np.ndarray) -> np.ndarray:
        coef = np.linalg.lstsq(design, v, rcond=None)[0]
        return cast(np.ndarray, v - design @ coef)

    ex, ey = residual(rx), residual(ry)
    if np.std(ex) < EPS or np.std(ey) < EPS:
        raise ValueError("A control set that explains all variance in x or y leaves no residual to correlate; the partial statistic is undefined here.")
    return float(np.corrcoef(ex, ey)[0, 1])


def controlled_partial(x: Any, y: Any, controls: Any) -> float:
    """partial_spearman with controls: a thin delegation, never reimplemented.

    A control matrix in which one column is constant is collinear with the intercept: least squares returns the
    minimum-norm solution, so the residuals and the returned value are unchanged; callers should record the constancy
    as a flag rather than dropping the column.
    """
    return partial_spearman(x, y, controls=controls)


def freedman_lane_y(y: np.ndarray, Z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One Freedman-Lane surrogate of y.

    Ports the colleague's `inference.py` lines 58-73 construction exactly: mask to rows where y and every column of Z
    are finite; rank-transform y and each control column on that mask; least-squares fit with an intercept; permute
    the RESIDUAL and add the fit back. Permuting the raw outcome instead is the documented bug class this construction
    exists to avoid.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[:, None]
    m = np.isfinite(y) & np.all(np.isfinite(Z), axis=1)
    yr = rankdata(y[m])
    A = np.column_stack([np.ones(int(m.sum())), _rank_columns(Z[m])])
    fit = A @ np.linalg.lstsq(A, yr, rcond=None)[0]
    resid = yr - fit
    out = y.copy()
    out[m] = fit + rng.permutation(resid)
    return out


def p_value_from_null(observed: float, null_draws: np.ndarray) -> Dict[str, Any]:
    """Two-sided permutation p-value (1 + count) / (n + 1); never returns or formats a zero p-value."""
    draws = np.asarray(null_draws, dtype=np.float64)
    n_draws = int(draws.shape[0])
    count = int(np.sum(np.abs(draws) >= abs(float(observed))))
    p = (1 + count) / (n_draws + 1)
    floor_reached = count == 0
    p_display = f"< {1.0 / (n_draws + 1):.3e}" if floor_reached else f"{p:.6g}"
    return {"p": p, "p_display": p_display, "n_draws": n_draws, "floor_reached": floor_reached}


def permutation_fwer(curvature_by_d: Dict[int, np.ndarray], y: np.ndarray, Z: np.ndarray, n_permutations: int, seed: int) -> Dict[str, Any]:
    """Per-d Freedman-Lane p-values and the max-|rho| envelope (FWER) over d, sharing one surrogate per draw."""
    rng = np.random.default_rng(seed)
    d_values = list(curvature_by_d)
    observed = {d: controlled_partial(curvature_by_d[d], y, Z) for d in d_values}
    nulls: Dict[int, List[float]] = {d: [] for d in d_values}
    envelope: List[float] = []
    for _ in range(n_permutations):
        surrogate = freedman_lane_y(y, Z, rng)
        draw = [controlled_partial(curvature_by_d[d], surrogate, Z) for d in d_values]
        for d, rho in zip(d_values, draw):
            nulls[d].append(rho)
        envelope.append(max(abs(rho) for rho in draw))
    per_d = {d: {"observed_rho": observed[d], **p_value_from_null(observed[d], np.asarray(nulls[d], dtype=np.float64))} for d in d_values}
    max_observed = max(abs(observed[d]) for d in d_values)
    return {"per_d": per_d, "global": p_value_from_null(max_observed, np.asarray(envelope, dtype=np.float64))}


def spearman_finite(a: ArrayLike, b: ArrayLike) -> float:
    """Spearman rho over the rows where both are finite; nan below three such rows."""
    av, bv = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(av) & np.isfinite(bv)
    if m.sum() < 3:
        return float("nan")
    return float(spearmanr(av[m], bv[m]).statistic)


spearman_masked = spearman_finite


def _partial_row(x: Any, r2: Any, Z: Any, n_perm: int, with_raw: bool) -> Dict[str, Any]:
    x = np.asarray(x, float)
    m = np.isfinite(x) & np.isfinite(r2) & np.all(np.isfinite(Z), axis=1)
    row: Dict[str, Any] = {"n_finite": int(m.sum()), "raw_rho": spearman_masked(x[m], r2[m]) if with_raw else None}
    try:
        res = permutation_fwer({0: x[m]}, r2[m], Z[m], n_perm, prereg_stats.PERMUTATION_SEED)["per_d"][0]
        row |= {"partial": res["observed_rho"], "p": res["p"], "p_display": res["p_display"], "undefined": False}
    except ValueError as e:
        row |= {"partial": float("nan"), "p": float("nan"), "p_display": "undefined", "undefined": True, "reason": str(e)}
    if not with_raw:
        del row["raw_rho"], row["p_display"]
    return row


def partial_row(x: Any, r2: Any, Z: Any, n_perm: int) -> Dict[str, Any]:
    """{n_finite, partial, p, undefined} of x against r2 given Z, with the reason when undefined."""
    return _partial_row(x, r2, Z, n_perm, with_raw=False)


def partial_row_with_raw(x: Any, r2: Any, Z: Any, n_perm: int) -> Dict[str, Any]:
    """partial_row plus raw_rho and p_display ("undefined" when the row is)."""
    return _partial_row(x, r2, Z, n_perm, with_raw=True)


def overlap_matrix(neigh: np.ndarray) -> np.ndarray:
    """(b, b) shared fraction of the k neighbours of each anchor pair; zero diagonal."""
    b, k = neigh.shape
    sets = [set(row.tolist()) for row in neigh]
    ov = np.zeros((b, b))
    for i in range(b):
        for j in range(i + 1, b):
            ov[i, j] = ov[j, i] = len(sets[i] & sets[j]) / k
    return ov


def greedy_independent(ov: np.ndarray, thr: float) -> np.ndarray:
    keep = np.zeros(ov.shape[0], dtype=bool)
    for i in range(ov.shape[0]):
        if not keep.any() or ov[i, keep].max() <= thr:
            keep[i] = True
    return keep


def min_degree_independent(ov: np.ndarray, thr: float) -> np.ndarray:
    """Keep mask of a min-degree greedy independent set of the graph ov > thr."""
    A = ov > thr
    np.fill_diagonal(A, False)
    alive = np.ones(ov.shape[0], dtype=bool)
    keep = np.zeros(ov.shape[0], dtype=bool)
    while alive.any():
        degree = (A & alive[None, :]).sum(1)
        degree[~alive] = 10**9
        i = int(np.argmin(degree))
        keep[i] = True
        alive[i] = False
        alive[A[i]] = False
    return keep


def overlap_blocks(ov: np.ndarray, n_blocks: int) -> np.ndarray:
    """Average-linkage clustering of the anchors on 1 - neighbourhood overlap, cut into n_blocks clusters (a copy of
    experiments/review_robustness.overlap_blocks, which imports torch)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    D = 1.0 - np.asarray(ov, float)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return cast(np.ndarray, fcluster(linkage(squareform(D, checks=False), "average"), n_blocks, criterion="maxclust") - 1)


def alignment_terms(hA: np.ndarray, hB: np.ndarray, V: np.ndarray, ks: List[int], traceless: bool = True) -> Dict[str, Any]:
    """Test 1's G per anchor, before the sums over anchors.

    hA, hB (S, b, t, m): flattened Hessians fitted on the two halves of S splits; V (b, m, m): the anchors' II right
    singular vectors (ii_frames, with the same `traceless`). Returns den (b, t) = sum_s <P0 hA, P0 hB> and num[k]
    (b, t) = sum_s <V_k^T hA, V_k^T hB>, with P0 the traceless projection (the identity when not `traceless`). An
    anchor that is NaN in any split stays NaN.
    """
    m = hA.shape[-1]
    d = int(round((np.sqrt(8 * m + 1) - 1) / 2))
    iu, ju = np.triu_indices(d)
    e = (iu == ju) / np.sqrt(d) if traceless else np.zeros(m)
    tA = hA - np.einsum("...m,m->...", hA, e)[..., None] * e
    tB = hB - np.einsum("...m,m->...", hB, e)[..., None] * e
    den = np.einsum("sbtm,sbtm->bt", tA, tB)
    K = max(ks)
    cA = np.einsum("bmk,sbtm->sbtk", V[:, :, :K], hA)
    cB = np.einsum("bmk,sbtm->sbtk", V[:, :, :K], hB)
    prod = np.einsum("sbtk,sbtk->btk", cA, cB)
    return {"den": den, "num": {k: prod[:, :, :k].sum(axis=2) for k in ks}}


def ratio_of_sums(num: np.ndarray, den: np.ndarray, w: Optional[np.ndarray] = None) -> np.ndarray:
    """(t,) or (r, t): sum over anchors of w * num over sum of w * den, anchors NaN in num or den left out; w (b,) or
    (r, b) are anchor weights (bootstrap counts)."""
    ok = np.isfinite(num) & np.isfinite(den)
    n0, d0 = np.where(ok, num, 0.0), np.where(ok, den, 0.0)
    if w is None:
        return cast(np.ndarray, n0.sum(axis=0) / d0.sum(axis=0))
    return cast(np.ndarray, (w @ n0) / (w @ d0))


def block_weights(blocks: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, b) anchor weights of a block bootstrap: each replicate draws len(unique(blocks)) blocks with
    replacement and every anchor counts as often as its block was drawn."""
    ids = np.unique(blocks)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, ids.size, size=(n_boot, ids.size))
    counts = np.stack([np.bincount(row, minlength=ids.size) for row in draws]).astype(np.float64)
    return counts[:, np.searchsorted(ids, blocks)]


def excess(G_label: np.ndarray, G_band: np.ndarray) -> np.ndarray:
    """E = G_label / median(G_band) - 1 along the last axis (a replicate axis may lead)."""
    return cast(np.ndarray, G_label / np.median(G_band, axis=-1) - 1.0)


def balanced_halvings(blocks: np.ndarray, n_halvings: int, tol: float, seed: int) -> np.ndarray:
    """(n_halvings, n_blocks) 0/1: the half of each block id 0..n_blocks-1 (blocks (b,) the anchors' block ids).

    Each halving puts the blocks, in a seeded random order, one by one into the half with fewer anchors so far, and is
    kept when both halves hold half the anchors to within `tol` (relative) and it differs from every halving kept so
    far (a halving and its mirror count as the same); otherwise it is redrawn.
    """
    counts = np.bincount(blocks)
    rng = np.random.default_rng(seed)
    seen: Set[Tuple[int, ...]] = set()
    accepted: List[np.ndarray] = []
    for _ in range(10_000):
        side = np.zeros(counts.size, dtype=np.int64)
        load = [0, 0]
        for j in rng.permutation(counts.size):
            s = int(load[1] < load[0])
            side[j] = s
            load[s] += int(counts[j])
        key = tuple((side ^ side[0]).tolist())
        if abs(load[0] - blocks.size / 2) <= tol * blocks.size / 2 and key not in seen:
            seen.add(key)
            accepted.append(side)
            if len(accepted) == n_halvings:
                return np.stack(accepted)
    raise ValueError(f"no {n_halvings} distinct balanced halvings within {tol:.0%} in 10,000 draws (blocks {counts.tolist()})")


def lambda_grid(G: np.ndarray, exps: Sequence[int]) -> np.ndarray:
    """10^k x trace(G) / D for the exponents k: the ridge grid of the curvature-matching fit."""
    return cast(np.ndarray, 10.0 ** np.asarray(exps, dtype=np.float64) * np.trace(G) / G.shape[0])


def curv_fit(Gb: np.ndarray, rb: np.ndarray, sb: np.ndarray, train: np.ndarray, folds: np.ndarray, exps: Sequence[int]) -> Dict[str, np.ndarray]:
    """The best-matching linear map: v minimising v^T (G + lam I) v - 2 v^T r over the training blocks, for K
    right-hand sides at once.

    Gb (nb, D, D), rb (K, nb, D), sb (K, nb) are per-block cross-fitted sums (G = xf(B, B), r = xf(B, y),
    s = xf(y, y)); `train` the training block ids, `folds` the fold of each. lam is chosen per right-hand side on the
    grid lambda_grid(G_train, exps) by the summed held-out loss s_f - 2 v^T r_f + v^T G_f v over the folds, among the
    lam for which G + lam I is positive definite on every fold's complement and on all training blocks. Returns v
    (K, D), lam (K,), k (K,) the grid index, loss (K, n_lam) (inf where not allowed) and the grid.
    """
    G, r = Gb[train].sum(axis=0), rb[:, train].sum(axis=1)
    grid = lambda_grid(G, exps)
    allowed = np.ones(grid.size, dtype=bool)
    loss = np.zeros((rb.shape[0], grid.size))
    for f in np.unique(folds):
        held = train[folds == f]
        Gf = Gb[held].sum(axis=0)
        rf = rb[:, held].sum(axis=1)
        sf = sb[:, held].sum(axis=1)
        e, V = np.linalg.eigh(G - Gf)
        allowed &= e[0] + grid > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            z = ((r - rf) @ V)[:, None, :] / (e[None, None, :] + grid[None, :, None])
            v = z @ V.T
            fold_loss = sf[:, None] - 2.0 * np.einsum("kld,kd->kl", v, rf) + np.einsum("kld,kld->kl", v @ Gf, v)
        loss = loss + fold_loss
    e, V = np.linalg.eigh(G)
    allowed &= e[0] + grid > 0
    if not allowed.any():
        raise ValueError("G + lam I is not positive definite for any lam of the grid")
    loss[:, ~allowed] = np.inf
    k = np.argmin(loss, axis=1)
    lam = grid[k]
    v_best = ((r @ V) / (e[None, :] + lam[:, None])) @ V.T
    return {"v": v_best, "lam": lam, "k": k, "loss": loss, "grid": grid}


def split_energies(G: np.ndarray, r: np.ndarray, s: np.ndarray, w: np.ndarray, wc: np.ndarray) -> Dict[str, np.ndarray]:
    """The split of the probe residual's cross-fitted curvature energy over a set of anchors.

    From their sums G = xf(B, B) (..., D, D), r = xf(B, y) (..., D), s = xf(y, y) (...): with r_w = y - w.x and
    r_c = y - wc.x, E = xf(r_w, r_w), U = xf(r_c, r_c), L = xf((wc - w).x, (wc - w).x), X = 2 xf(r_c, (wc - w).x), as
    energies (E = U + L + X by bilinearity). The leading axes of G, r, s, w and wc (..., D) broadcast; every output has
    the broadcast shape.
    """
    dl = wc - w

    def quad(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, np.einsum("...d,...d->...", (a[..., None, :] @ G)[..., 0, :], b))

    def lin(a: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, np.einsum("...d,...d->...", a, r))

    shape = np.broadcast_shapes(G.shape[:-2], w.shape[:-1], wc.shape[:-1], r.shape[:-1], np.shape(s))
    E = s - 2.0 * lin(w) + quad(w, w)
    U = s - 2.0 * lin(wc) + quad(wc, wc)
    L = quad(dl, dl)
    X = 2.0 * (lin(dl) - quad(wc, dl))
    return {name: np.broadcast_to(value, shape).copy() for name, value in (("E", E), ("U", U), ("L", L), ("X", X))}
