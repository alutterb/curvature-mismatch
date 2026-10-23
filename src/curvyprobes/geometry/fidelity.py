"""Curvature fidelity against a known field (spec 5.4 geometry/fidelity.py): curvature_fidelity_report of
pu_manifold/chart_curvature.py. The adjudication runner's axes and scorers join at step 8."""

from typing import Any, Dict

import numpy as np
import torch

from curvyprobes.geometry.conventions import CHART_CURVATURE_CONVENTION
from curvyprobes.geometry.point_cloud import median_relative_error, spearman_gate_statistic


def curvature_fidelity_report(H_est: Any, H_true: Any, min_true_norm: float = 1e-12) -> Dict[str, Any]:
    """Compare an estimated mean curvature FIELD against a known analytic one on three
    separate axes (direction, magnitude, and calibration) and deliberately never collapse
    them into a single score.

    ``H_est``, ``H_true``: ``(n, D)`` mean curvature vectors (numpy arrays or torch tensors),
    in the same ambient frame.

    **Why this function exists** (``02.5-NOTE-randomized-trace.md`` Addendum C and
    ``02.5-NOTE-high-d-curvature-approaches.md`` Section 2d). The decoder arm's curvature
    ``H_F`` is the exact curvature of the LEARNED manifold ``M_F = F(R^d)``, not of the data
    manifold. A decoder trained to reconstruct will happily regularize the bumps flatter than
    they are, producing a field that is smooth, well ordered, highly rank-correlated with the
    truth, and systematically wrong in amplitude. Both stage-1 gating statistics
    (``spearman_rho`` and ``quantile_bin_concordance``) are rank-based and score such a
    decoder a perfect ``1.0``. The worked example, recorded because it is the sharpest form of
    the point: a decoder learning ``y = 0.7 a x^2`` where the truth is ``y = a x^2`` has tiny
    reconstruction error wherever the sampled ``x`` sit near zero, while its second derivative
    is ``1.4a`` instead of ``2a``, i.e. 30% curvature attenuation with no reconstruction signal at
    all. **Reconstruction quality can never validate a curvature estimate.**

    **Why three numbers and not one.** ``H`` is vector-valued, so amplitude attenuation and
    orientation error are DISTINCT failure modes with different remedies; a single scalar
    would let either hide behind the other.

      1. ``direction``, the per-point cosine similarity between ``H_est`` and ``H_true``.
      2. ``magnitude``, the per-point ratio ``||H_est|| / ||H_true||``, reported as BOTH the
         median AND the coefficient of variation. Both are required and neither suffices:
         Section 1a measured the point-cloud estimator at ``d = 2`` giving median 0.905 at
         CV 0.250 ("a mild underestimate with modest scatter -- a correctable signature") and
         at ``d = 20`` giving CV 2.250 with a median that is not even monotone in ``d`` ("the
         scatter is 2.25x the mean ... there is no scale factor to calibrate out"). The pair
         separates *attenuated but calibratable* from *destroyed*; either number alone does
         not.
      3. ``calibration slope``, a least-squares regression of ``||H_est||`` on ``||H_true||``,
         checking ``a ~= 1`` and ``b ~= 0``. A rank statistic cannot see ``a = 0.5``; this can.

    Points where ``||H_true|| <= min_true_norm`` carry no direction and no meaningful ratio
    (a flat point has no curvature to get right), so they are excluded from all three
    statistics and counted in ``"n_excluded"`` rather than silently contributing a division by
    something near zero. The CV uses the sample standard deviation (``ddof=1``).

    Gates nothing on its own: it produces the numbers that a pre-registered stage-2 rule reads.
    """
    est = np.asarray(
        H_est.detach().cpu().numpy() if isinstance(H_est, torch.Tensor) else H_est,
        dtype=np.float64,
    )
    true = np.asarray(
        H_true.detach().cpu().numpy() if isinstance(H_true, torch.Tensor) else H_true,
        dtype=np.float64,
    )
    if est.shape != true.shape or est.ndim != 2:
        raise ValueError(
            f"curvature_fidelity_report: H_est and H_true must be the same (n, D) shape; got "
            f"{est.shape} and {true.shape}. Comparing curvature fields expressed in different "
            f"ambient frames is a category error, not a tolerance question."
        )

    norm_est = np.linalg.norm(est, axis=-1)
    norm_true = np.linalg.norm(true, axis=-1)

    keep = (norm_true > min_true_norm) & np.isfinite(norm_est) & np.isfinite(norm_true) & (norm_est > 0.0)
    n_total = int(est.shape[0])
    n_kept = int(keep.sum())
    if n_kept < 2:
        raise ValueError(
            f"curvature_fidelity_report: only {n_kept} of {n_total} points have a usable "
            f"analytic curvature (||H_true|| > {min_true_norm}) and a finite estimate. A "
            f"fidelity report over fewer than two points is not a measurement."
        )

    e, t = est[keep], true[keep]
    ne, nt = norm_est[keep], norm_true[keep]

    cosine = np.einsum("nd,nd->n", e, t) / (ne * nt)
    ratio = ne / nt

    # calibration: ||H_est|| = a * ||H_true|| + b
    design = np.stack([nt, np.ones_like(nt)], axis=1)
    (slope, intercept), *_ = np.linalg.lstsq(design, ne, rcond=None)
    residual = ne - (slope * nt + intercept)
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((ne - ne.mean()) ** 2))
    r2 = float("nan") if ss_tot == 0.0 else 1.0 - ss_res / ss_tot

    mean_ratio = float(np.mean(ratio))
    cv = float("nan") if mean_ratio == 0.0 else float(np.std(ratio, ddof=1) / mean_ratio)

    return {
        # 1. direction
        "cosine_similarity": cosine,
        "median_cosine_similarity": float(np.median(cosine)),
        # 2. magnitude, median AND CV, never one without the other
        "magnitude_ratio": ratio,
        "median_magnitude_ratio": float(np.median(ratio)),
        "mean_magnitude_ratio": mean_ratio,
        "magnitude_ratio_cv": cv,
        # 3. calibration
        "calibration_slope": float(slope),
        "calibration_intercept": float(intercept),
        "calibration_r2": r2,
        "n_points": n_kept,
        "n_excluded": n_total - n_kept,
        "curvature_convention": CHART_CURVATURE_CONVENTION,
    }


# --- scorer copied verbatim from synthetic_control_run.py (archived); definitions unchanged ---
CONSTANT_TRUTH_REL_TOL = 1e-9


MIN_TRUE_NORM = 1e-12


def fidelity_axes(H_est: np.ndarray, H_true: np.ndarray) -> Dict[str, Any]:
    """The four axes, kept as four. ``curvature_fidelity_report`` supplies direction,
    magnitude and calibration; ``spearman_gate_statistic`` supplies rank;
    ``median_relative_error`` is context. Nothing here combines them.

    **The flat control has no fidelity axes, and this is mathematics rather than a special
    case.** Its analytic ``H`` is the exactly-zero vector at every point, so cosine similarity
    against it is undefined, the magnitude ratio divides by zero, and a calibration regression
    on a constant-zero predictor has no slope. ``curvature_fidelity_report`` refuses such an
    input outright ("A fidelity report over fewer than two points is not a measurement"), and
    that refusal is correct. What the flat fixture measures instead is the pipeline's NOISE
    FLOOR: every value it reports is artifact, recorded under ``noise_floor``. Returning a
    not-applicable marker here keeps that distinction visible rather than manufacturing four
    numbers that would each be a division by zero wearing a float."""
    h_true_norm_all = np.linalg.norm(H_true, axis=-1)
    if not np.any(h_true_norm_all > MIN_TRUE_NORM):
        return {
            "applicable": False,
            "reason": (
                "analytic ||H|| is exactly zero at every point: cosine, magnitude ratio and "
                "calibration slope are all undefined against a zero field. This fixture "
                "measures the pipeline's noise floor instead -- see the noise_floor key."
            ),
            "curvature_convention": CHART_CURVATURE_CONVENTION,
        }
    report = curvature_fidelity_report(H_est, H_true)
    h_est_norm = np.linalg.norm(H_est, axis=-1)
    h_true_norm = np.linalg.norm(H_true, axis=-1)
    mre = median_relative_error(h_est_norm, h_true_norm)

    # A constant analytic field leaves rank and calibration undefined; see
    # CONSTANT_TRUTH_REL_TOL. Direction and magnitude remain well posed.
    scale = max(abs(float(np.median(h_true_norm))), MIN_TRUE_NORM)
    constant_truth = bool(float(np.ptp(h_true_norm)) / scale <= CONSTANT_TRUTH_REL_TOL)
    if constant_truth:
        rank_value: Any = None
        calib: Dict[str, Any] = {
            "calibration_slope": None,
            "calibration_intercept": None,
            "calibration_r2": None,
        }
    else:
        rank_value = float(spearman_gate_statistic(h_est_norm, h_true_norm))
        calib = {
            "calibration_slope": report["calibration_slope"],
            "calibration_intercept": report["calibration_intercept"],
            "calibration_r2": report["calibration_r2"],
        }
    return {
        "applicable": True,
        "constant_truth": constant_truth,
        "rank_calibration_applicable": not constant_truth,
        "rank_calibration_note": (
            "analytic ||H|| is constant over this fixture: Spearman rho has no ranks to "
            "correlate and the calibration regression has a zero-variance predictor, so both "
            "are UNDEFINED here and are reported as null rather than as numbers. Direction "
            "and magnitude remain well posed."
        )
        if constant_truth
        else "",
        "direction_median_cosine": report["median_cosine_similarity"],
        "magnitude_median_ratio": report["median_magnitude_ratio"],
        "magnitude_ratio_cv": report["magnitude_ratio_cv"],
        **calib,
        "rank_spearman_rho": rank_value,
        "median_relative_error": float(mre),
        "n_points": report["n_points"],
        "n_excluded": report["n_excluded"],
        "curvature_convention": report["curvature_convention"],
    }


def measure_r_over_R(X: np.ndarray, kth_distances: np.ndarray) -> Dict[str, float]:
    """The skill's pass-regime statistic: median k-th neighbour distance at the anchors over the
    median distance of every point to the cloud centroid."""
    r_knn = float(np.median(kth_distances))
    R = float(np.median(np.linalg.norm(X - X.mean(axis=0), axis=1)))
    return {"r_knn": r_knn, "R": R, "r_over_R": r_knn / R}
