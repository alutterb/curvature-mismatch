"""Numerics shared by the two stages of the planted-label test (`planted-k`).

A planted label is a label written on the real embeddings, so that its curvature is known and nothing rests on a
fitted Hessian. Stage K1 (planted_k1.py) plants one quadratic label per decoder bending pattern on a patch; stage K2
(planted_k2.py) plants labels on all rows and compares one global weight with a probe per patch. Both need the same
five pieces, kept here: the height features of a quadratic in the chart, the fold draw, out-of-fold ridge and
out-of-fold affine readouts, the block bootstrap over anchors, and the row that marks a prediction held or failed.

Every constant below is fixed in curvature-experiment/results/planted-k/PREREGISTRATION.md.
"""

from typing import Any, Dict, Sequence, Tuple, cast

import numpy as np

from curvyprobes.stats import block_weights, overlap_blocks, overlap_matrix


N_FOLDS = 5


N_BLOCKS = 32


N_BOOT = 2000


BOOT_SEED = 20261125


PILOT_STRIDE = 4  # every check of the review used anchors at positions divisible by 4


def heights(u: np.ndarray) -> np.ndarray:
    """(n, d(d+1)/2) features Phi with Phi @ sym_flatten(S) = (1/2) u^T S u for every symmetric S.

    Row i is the height of each basis quadratic over the chart point u_i, in the Frobenius-preserving packing of
    ``geometry.ii_spectrum.sym_flatten`` (off-diagonals times sqrt 2), so a pattern stored as a flattened unit vector
    gives its label by one matrix product."""
    iu, ju = np.triu_indices(u.shape[1])
    return cast(np.ndarray, u[:, iu] * u[:, ju] * np.where(iu == ju, 0.5, 1.0 / np.sqrt(2.0)))


def fold_ids(n: int, seed: int, position: int, n_folds: int = N_FOLDS) -> np.ndarray:
    """Fold of each of n rows: a permutation modulo n_folds, from the anchor's own stream [seed, position]. A run on
    a subset of anchors therefore draws the same folds as the full run at those anchors."""
    return cast(np.ndarray, np.random.default_rng([seed, position]).permutation(n) % n_folds)


def ridge_oof(F: np.ndarray, Y: np.ndarray, folds: np.ndarray, alphas: Sequence[float]) -> np.ndarray:
    """Out-of-fold ridge predictions of every column of Y (n, t) from the features F (n, p), at every penalty:
    (len(alphas), n, t).

    The intercept is fitted and not penalised (features and labels are centred on the training rows), and the
    penalty is added to the Gram matrix of sums of squares, as ``sklearn.linear_model.Ridge(alpha)`` does. One
    eigendecomposition of that Gram matrix per fold serves all penalties and all columns."""
    out = np.empty((len(alphas),) + Y.shape)
    for f in np.unique(folds):
        te = folds == f
        Ftr, Ytr = F[~te], Y[~te]
        m, ym = Ftr.mean(0), Ytr.mean(0)
        Ft = Ftr - m
        e, E = np.linalg.eigh(Ft.T @ Ft)
        e = np.maximum(e, 0.0)
        C = E.T @ (Ft.T @ (Ytr - ym))
        Pte = (F[te] - m) @ E
        for a, alpha in enumerate(alphas):
            out[a][te] = Pte @ (C / (e[:, None] + alpha)) + ym
    return out


def affine_design(u: np.ndarray) -> np.ndarray:
    """[1, u]: the design of the flat readout, an affine function of the chart coordinates."""
    return np.concatenate([np.ones((u.shape[0], 1)), u], axis=1)


def affine_oof(u: np.ndarray, Y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Out-of-fold predictions of the flat readout, the least-squares affine function of the chart coordinates u."""
    B = affine_design(u)
    out = np.empty_like(Y)
    for f in np.unique(folds):
        te = folds == f
        out[te] = B[te] @ np.linalg.lstsq(B[~te], Y[~te], rcond=None)[0]
    return out


def boot_weights(
    neigh: np.ndarray, n_blocks: int = N_BLOCKS, n_boot: int = N_BOOT, seed: int = BOOT_SEED
) -> np.ndarray:
    """(n_boot, b) counts of a block bootstrap over anchors. Anchors whose patches overlap are not independent, so
    they are clustered into n_blocks blocks on one minus the patch overlap (average linkage) and whole blocks are
    resampled; an anchor counts as often as its block was drawn."""
    wanted = min(n_blocks, neigh.shape[0])
    blocks = overlap_blocks(overlap_matrix(neigh), wanted)
    found = int(np.unique(blocks).size)
    if found != wanted:  # tied overlaps can merge clusters; with one block every resample is the full sample
        raise ValueError(f"overlap_blocks found {found} blocks, not {wanted}: the bootstrap would be degenerate")
    return block_weights(blocks, n_boot, seed)


def weighted_medians(x: np.ndarray, W: np.ndarray) -> np.ndarray:
    """The median of x (b,) under each row of integer counts W (r, b): the median of the resampled anchors. Anchors
    where x is not finite are left out."""
    ok = np.isfinite(x)
    xs, C = x[ok], W[:, ok].astype(np.int64)
    return np.array([np.median(np.repeat(xs, c)) if c.sum() else np.nan for c in C])


def interval(replicates: np.ndarray) -> Tuple[float, float]:
    """The 2.5 to 97.5 percentile interval of a bootstrap statistic."""
    lo, hi = np.nanpercentile(replicates, [2.5, 97.5])
    return float(lo), float(hi)


def outside_pilot(positions: np.ndarray, stride: int = PILOT_STRIDE) -> np.ndarray:
    """Mask of the anchors no check of the review touched: positions in the committed draw not divisible by
    ``stride``."""
    return cast(np.ndarray, np.asarray(positions) % stride != 0)


def mark(id_: str, statement: str, value: Any, ok: bool, kind: str = "prediction") -> Dict[str, Any]:
    """One row of the record that marks a pre-registered statement. A prediction reads "held" when the full run
    agrees with it and "failed" otherwise, also when its value is not finite. A falsifier reads "met" when the result
    that would count against a transfer occurred, "not met" when it did not, and "undetermined" when its value is
    not finite."""
    finite = bool(np.all(np.isfinite(np.asarray(value, dtype=np.float64))))
    if kind == "prediction":
        result = "held" if ok and finite else "failed"
    else:
        result = ("met" if ok else "not met") if finite else "undetermined"
    return {"row": "mark", "id": id_, "kind": kind, "statement": statement, "value": value, "result": result}
