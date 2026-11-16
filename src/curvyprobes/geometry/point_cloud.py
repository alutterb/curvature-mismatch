"""Point-cloud mean curvature and its Swiss-roll ground truth (spec 5.4 geometry/point_cloud.py): every function of
pu_manifold/curvature_probe.py; the analytic H vector of pu_manifold/decoder_curvature.py joins at step 3. Its
curvature convention constant is in geometry/conventions.py from step 3 on."""

from typing import Any, Optional, cast

import numpy as np
from scipy.special import gammaln
from scipy.stats import spearmanr
from sklearn.datasets import make_swiss_roll
from sklearn.neighbors import NearestNeighbors


def swiss_roll_analytic_H(t: np.ndarray) -> np.ndarray:
    """Trace-convention mean curvature of the RAW ``sklearn.datasets.make_swiss_roll``
    surface, as a function of the generator's own arc parameter ``t``.

    The surface is ``X(t, y) = (t*cos(t), y, t*sin(t))``, a ruled cylinder over the
    Archimedean spiral ``r(t) = t``. The ruling direction ``y`` has zero curvature, so
    ``tr(II)`` equals the spiral's curvature: the polar formula
    ``kappa = (r^2 + 2*r'^2 - r*r'') / (r^2 + r'^2)^1.5`` with ``r = t``, ``r' = 1``,
    ``r'' = 0`` gives ``kappa(t) = (t^2 + 2) / (1 + t^2)^1.5``.

    Trace convention (``H = tr(II)``): twice the averaged convention ``kappa(t) / 2``.
    ``test_curvature_convention_is_trace_not_averaged`` pins this.
    """
    t = np.asarray(t, dtype=np.float64)
    return (t**2 + 2) / (1 + t**2) ** 1.5


def swiss_roll_analytic_H_scaled(t: np.ndarray, global_std: float) -> np.ndarray:
    """``swiss_roll_analytic_H(t)`` rescaled for CLAUDE.md's mandatory preprocessing.

    Curvature has units of inverse length. CLAUDE.md requires centring the point cloud
    and dividing by ONE global scalar standard deviation (``X_raw.std()`` with no axis
    argument, an isotropic scaling ``X' = X / s``), so distances in the preprocessed
    cloud shrink by ``1/s`` and curvature grows by ``s``: ``H_scaled(t) = H_raw(t) * s``.
    This must be applied before comparing the analytic ground truth against ``H_est``,
    which the estimator computes in the already-scaled coordinates it sees.
    """
    return swiss_roll_analytic_H(t) * global_std


def make_swiss_roll_fixture(n: int, seed: int) -> dict[str, Any]:
    """The mandatory Swiss roll anchor, through the same ``{"X", ..., "H_norm",
    "global_std"}``-shaped interface as ``make_graph_of_function_fixture``, so plan
    02.5-07's sweep runner can treat the anchor and the graph-of-function family
    uniformly. Applies exactly CLAUDE.md's preprocessing convention: centre and divide
    by one global scalar standard deviation, no axis argument.

    Returns a dict with keys ``"X"`` ``(n, 3)``, ``"t"`` ``(n,)`` (the generator's own
    arc-length parameter, kept for plotting/diagnostics), ``"H_norm"`` ``(n,)``, and
    ``"global_std"`` ``(float)``.
    """
    X_raw, t = make_swiss_roll(n_samples=n, noise=0.0, random_state=seed)
    global_std = float(X_raw.std())
    X = (X_raw - X_raw.mean(axis=0)) / global_std
    H_norm = swiss_roll_analytic_H_scaled(t, global_std)
    return {"X": X, "t": t, "H_norm": H_norm, "global_std": global_std}


def local_tangent_basis(centered: np.ndarray, d: int) -> np.ndarray:
    """Top-``d`` local tangent basis of a centered neighbourhood, via SVD.

    ``centered``: ``(k, D)`` array of neighbour offsets already centered on the query
    point. Returns the ``(d, D)`` top-``d`` right singular vectors (``Vt[:d]``), an
    orthonormal basis for the estimated tangent space.

    Uses a thin SVD of ``centered`` instead of eigendecomposing the ``(D, D)``
    covariance: the covariance of ``k`` points has rank at most ``k``, so the SVD costs
    ``O(k^2 D)`` against ``O(D^3)``. At ``D = 768``, ``n = 10,000`` that is seconds
    against hours.
    """
    k, D = centered.shape
    if d > min(k, D):
        raise ValueError(
            f"local_tangent_basis: d={d} exceeds min(k={k}, D={D}); cannot extract "
            f"a {d}-dimensional tangent basis from {k} neighbours in {D} dimensions."
        )
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    return Vt[:d]


def local_density_weights(X: np.ndarray, k_density: int, d: int) -> np.ndarray:
    """Per-point inverse local-density weight ``w_i = 1 / rho_i``, with the k-NN density
    estimate ``rho_i = k_density / (n * V_d * r_i^{d})``: ``r_i`` is the distance from
    ``i`` to its ``k_density``-th nearest neighbour and ``V_d = pi^{d/2} / Gamma(d/2 + 1)``
    the unit ``d``-ball volume.

    On a flat manifold, a neighbourhood with asymmetric sampling density still has a
    nonzero centroid displacement, which ``centroid_mean_curvature`` would read as
    ``||H||``. Weighting each neighbour by its inverse density removes that tangential
    bias from the centroid and second-moment averages.

    ``k_density`` is the only constant; there is no strength knob, so a weight is either
    the exact inverse density or not used. The weights are computed in log space with
    ``gammaln`` and shifted by their max before exponentiating, for numerical
    stability at large ``d``. They are normalized to mean 1,
    so they redistribute weight among neighbours without changing the overall scale.
    """
    n = X.shape[0]
    nbrs = NearestNeighbors(n_neighbors=k_density + 1).fit(X)
    dist, _ = nbrs.kneighbors(X)  # dist[:, 0] == 0 (self)
    r = dist[:, k_density]  # distance to the k_density-th nearest neighbour

    log_Vd = (d / 2.0) * np.log(np.pi) - gammaln(d / 2.0 + 1.0)
    log_w = np.log(n) + log_Vd + d * np.log(r) - np.log(k_density)
    log_w -= log_w.max()  # numerical stability before exponentiating
    w: np.ndarray = np.exp(log_w)
    return w / w.mean()


def centroid_mean_curvature(
    X: np.ndarray,
    k: int,
    d: int,
    density_correct: bool = False,
    k_density: Optional[int] = None,
) -> np.ndarray:
    """Centroid (Laplace-Beltrami) mean-curvature estimator.

    ``X``: ``(n, D)`` point cloud. ``k``: nearest neighbours per point, self excluded.
    ``d``: the working tangent dimension; it has no default so every caller chooses it.
    Returns ``(n, D)`` mean curvature vectors in the trace convention ``H = tr(II)``.

    Per point ``p``: ``centered = neigh - p``; ``gap = centered.mean(axis=0)``; ``Vt``
    from ``local_tangent_basis``; ``gap_normal = gap - Vt.T @ (Vt @ gap)`` (the
    ``(D, D)`` projector is never formed); ``r2 = mean(||centered||^2)``; and
    ``H[i] = gap_normal * (2*d / r2)``.

    Scale constant: for ``u`` uniform in a ``d``-ball of radius ``r``,
    ``E[c-p] = (r^2/(2(d+2))) * H`` and ``E[u_i u_j] = (r^2/(d+2)) delta_ij``, so
    ``r2 = d * r^2 / (d+2)``. Substituting gives ``H = (2*d/r2) * gap``, not
    ``2*(d+2)/r2``. On an exact symmetric neighbourhood of a unit ``d``-sphere, ``d`` in
    ``{2,3,5,8}``, ``2*(d+2)/r2`` returns ``H = d + 2`` and ``2*d/r2`` returns the true
    ``H = d``. ``test_centroid_estimator_known_curvature`` checks this; a Spearman rank
    check cannot, since it ignores constant factors.

    Caveats:
    1. The identity is exact only as the neighbourhood radius goes to zero; at finite
       ``k`` the recovered ``H`` has ``O(r^2)`` relative bias.
    2. Non-uniform sampling density gives a nonzero centroid gap even on a flat manifold.
       ``density_correct=False`` (the default) leaves this uncorrected.
    3. It recovers ``H`` and, via ``mean_curvature_norm``, ``||H||``, never the full
       second fundamental form ``II``.

    With ``density_correct=True``, ``k_density`` is required (``ValueError`` if
    ``None``). The weights ``local_density_weights(X, k_density, d)`` are computed once
    for the whole cloud; in each neighbourhood they replace the plain centroid and mean
    squared radius by ``c = sum(w_j q_j) / sum(w_j)`` and
    ``r2 = sum(w_j |q_j - p|^2) / sum(w_j)``. The tangent basis, the normal projection
    and the ``2*d/r2`` constant are unchanged.
    """
    if density_correct and k_density is None:
        raise ValueError("centroid_mean_curvature: k_density must be given when density_correct=True.")
    n, D = X.shape
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(X)
    _, idx = nbrs.kneighbors(X)  # idx[:, 0] is the point itself

    weights = local_density_weights(X, k_density, d) if density_correct else None  # type: ignore[arg-type]

    H_est = np.zeros((n, D), dtype=np.float64)
    for i in range(n):
        neigh_idx = idx[i, 1:]  # (k,), excludes self
        neigh = X[neigh_idx]  # (k, D)
        p = X[i]
        centered = neigh - p
        if density_correct:
            w = weights[neigh_idx]  # type: ignore[index]
            w_sum = w.sum()
            gap = (w[:, None] * centered).sum(axis=0) / w_sum
            r2 = (w * np.sum(centered**2, axis=1)).sum() / w_sum
        else:
            gap = centered.mean(axis=0)
            r2 = np.mean(np.sum(centered**2, axis=1))
        Vt = local_tangent_basis(centered, d)
        gap_normal = gap - Vt.T @ (Vt @ gap)
        H_est[i] = gap_normal * (2 * d / r2)
    return H_est


def mean_curvature_norm(H_vec: np.ndarray) -> np.ndarray:
    """The reportable scalar curvature field: ``||H||`` along the last axis.

    The vector norm is the only reportable scalar. Any reduction to a signed scalar along
    one chosen normal direction is sign-ambiguous in high codimension (there is no
    canonical "outward" direction once codimension exceeds 1), which is why
    ``curvature.py``'s own docstring and CURV-03 both mandate the norm over any signed
    projection.
    """
    return cast(np.ndarray, np.linalg.norm(H_vec, axis=-1))


def spearman_gate_statistic(h_est_norm: np.ndarray, h_true_norm: np.ndarray) -> float:
    """D-01's gating statistic: Spearman rank correlation between the estimated and
    analytic mean-curvature-norm fields.

    Ordering, not magnitude, is what this phase gates on: Phase 4 partitions the manifold
    by ``|H|`` quantiles, so it consumes the estimator's ORDERING of points by curvature,
    not the estimator's absolute scale (which the trace-vs-averaged convention question,
    OQ-CONV, only affects the magnitude of, never the rank).
    """
    return float(spearmanr(h_est_norm, h_true_norm).statistic)


def median_relative_error(h_est_norm: np.ndarray, h_true_norm: np.ndarray, floor: Optional[float] = None) -> float:
    """NON-GATING evidence under D-01; the gate is ``spearman_gate_statistic``, this
    function only reports magnitude agreement. Its correctness depends on both sides
    being in the trace convention (``CURVATURE_CONVENTION = "trace"``) and on the same
    ``global_std`` scale, which is exactly why ``swiss_roll_analytic_H_scaled`` and
    ``make_graph_of_function_fixture`` both rescale their ground truth before either
    side is ever compared here; a convention or scale mismatch would make this number
    meaningless without changing the gate.

    ``floor`` defaults to ``1e-3 * median(|h_true_norm|)``, so points with near-zero
    true curvature cannot dominate the statistic or produce a division-by-zero ``inf``.
    """
    h_est_norm = np.asarray(h_est_norm, dtype=np.float64)
    h_true_norm = np.asarray(h_true_norm, dtype=np.float64)
    if floor is None:
        floor = 1e-3 * np.median(np.abs(h_true_norm))
    denom = np.maximum(np.abs(h_true_norm), floor)
    return float(np.median(np.abs(h_est_norm - h_true_norm) / denom))


def swiss_roll_analytic_H_vector(t: np.ndarray, global_std: float) -> np.ndarray:
    """Analytic mean curvature VECTOR of the preprocessed Swiss roll surface, ``(n, 3)``.

    ``swiss_roll_analytic_H_scaled`` gives the magnitude; this function adds the
    direction, and its norm matches that magnitude
    (``test_swiss_roll_analytic_H_vector_norm_pins_sealed_module``).

    The surface ``X(t, y) = (t*cos(t), y, t*sin(t))`` is a ruled cylinder over the spiral
    ``c(t) = (t*cos(t), t*sin(t))``, so its mean curvature vector is the spiral's
    curvature vector, in the x-z plane. With ``d1 = c'(t)``, ``d2 = c''(t)`` and
    ``speed2 = |d1|^2``: ``k_vec = (d2 - (d2 . d1 / speed2) * d1) / speed2``, where
    ``d1 = [cos(t) - t*sin(t), sin(t) + t*cos(t)]`` and
    ``d2 = [-2*sin(t) - t*cos(t), 2*cos(t) - t*sin(t)]``.

    ``k_vec`` fills columns 0 (x) and 2 (z); column 1 (y, the ruling) is zero. Both are
    multiplied by ``global_std``, because dividing the cloud by ``global_std`` scales
    curvature up by the same factor.
    """
    t = np.asarray(t, dtype=np.float64)
    d1 = np.stack([np.cos(t) - t * np.sin(t), np.sin(t) + t * np.cos(t)], axis=1)
    d2 = np.stack([-2 * np.sin(t) - t * np.cos(t), 2 * np.cos(t) - t * np.sin(t)], axis=1)
    speed2 = np.sum(d1 * d1, axis=1)
    k_vec = (d2 - (np.sum(d2 * d1, axis=1) / speed2)[:, None] * d1) / speed2[:, None]

    n = t.shape[0]
    H_vec = np.zeros((n, 3), dtype=np.float64)
    H_vec[:, 0] = k_vec[:, 0] * global_std
    H_vec[:, 2] = k_vec[:, 1] * global_std
    return H_vec
