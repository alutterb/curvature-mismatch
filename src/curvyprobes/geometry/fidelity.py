"""Curvature fidelity against a known field (spec 5.4 geometry/fidelity.py): curvature_fidelity_report of
pu_manifold/chart_curvature.py. The adjudication runner's axes and scorers join at step 8.
"""

from typing import Any

import numpy as np
import torch

from curvyprobes.geometry.conventions import CHART_CURVATURE_CONVENTION
from curvyprobes.geometry.point_cloud import median_relative_error, spearman_gate_statistic


def _as_float64(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def curvature_fidelity_report(H_est: np.ndarray | torch.Tensor, H_true: np.ndarray | torch.Tensor,
                              min_true_norm: float = 1e-12) -> dict[str, Any]:
    """Compare an estimated mean-curvature field with an analytic one on three separate axes, never collapsed:
    direction (cosine), magnitude (ratio ||H_est|| / ||H_true||) and calibration (||H_est|| = a ||H_true|| + b).

    A decoder's curvature is that of its learned manifold: a decoder learning y = 0.7 a x^2 for the truth y = a x^2
    reconstructs well near zero while its second derivative is 1.4a against 2a (30% attenuation with no reconstruction
    signal), so reconstruction cannot validate curvature, and rank statistics score it 1.0. Amplitude and orientation
    are separate failure modes: the point-cloud estimator gave median ratio 0.905 at CV 0.250 at d = 2 and CV 2.250 at
    d = 20, with a median not monotone in d; a rank statistic cannot see a = 0.5. Points with ||H_true|| <=
    min_true_norm are excluded and counted; the CV uses ddof=1. The function gates nothing: a pre-registered rule reads
    its numbers.
    """
    est, true = _as_float64(H_est), _as_float64(H_true)
    if est.shape != true.shape or est.ndim != 2:
        raise ValueError(
            f"curvature_fidelity_report: H_est and H_true must be the same (n, D) shape; got {est.shape} and "
            f"{true.shape}. Comparing curvature fields expressed in different ambient frames is a category error, not "
            "a tolerance question."
        )
    norm_est = np.linalg.norm(est, axis=-1)
    norm_true = np.linalg.norm(true, axis=-1)
    keep = (norm_true > min_true_norm) & np.isfinite(norm_est) & np.isfinite(norm_true) & (norm_est > 0.0)
    n_total = est.shape[0]
    n_kept = int(keep.sum())
    if n_kept < 2:
        raise ValueError(
            f"curvature_fidelity_report: only {n_kept} of {n_total} points have a usable analytic curvature "
            f"(||H_true|| > {min_true_norm}) and a finite estimate. A fidelity report over fewer than two points is "
            "not a measurement."
        )
    e, t, ne, nt = est[keep], true[keep], norm_est[keep], norm_true[keep]
    cosine = np.einsum("nd,nd->n", e, t) / (ne * nt)
    ratio = ne / nt
    design = np.stack([nt, np.ones_like(nt)], axis=1)
    slope, intercept = np.linalg.lstsq(design, ne, rcond=None)[0]
    residual = ne - (slope * nt + intercept)
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((ne - ne.mean()) ** 2))
    r2 = float("nan") if ss_tot == 0.0 else 1.0 - ss_res / ss_tot
    mean_ratio = float(np.mean(ratio))
    cv = float("nan") if mean_ratio == 0.0 else float(np.std(ratio, ddof=1) / mean_ratio)
    return {
        "cosine_similarity": cosine,
        "median_cosine_similarity": float(np.median(cosine)),
        "magnitude_ratio": ratio,
        "median_magnitude_ratio": float(np.median(ratio)),
        "mean_magnitude_ratio": mean_ratio,
        "magnitude_ratio_cv": cv,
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


def fidelity_axes(H_est: np.ndarray, H_true: np.ndarray) -> dict[str, Any]:
    """The four fidelity axes kept as four: direction, magnitude and calibration from curvature_fidelity_report, rank
    from spearman_gate_statistic (median_relative_error as context); nothing combines them.

    The flat control has no fidelity axes (analytic H zero everywhere: the cosine is undefined, the ratio divides by
    zero, a regression on a zero predictor has no slope); the flat fixture measures the pipeline's noise floor instead
    (recorded under noise_floor by the caller). A constant analytic field leaves rank and calibration undefined (null);
    direction and magnitude stay well posed.
    """
    h_true_norm = np.linalg.norm(H_true, axis=-1)
    h_est_norm = np.linalg.norm(H_est, axis=-1)
    if not np.any(h_true_norm > MIN_TRUE_NORM):
        return {
            "applicable": False,
            "reason": "analytic ||H|| is exactly zero at every point: cosine, magnitude ratio and calibration slope "
                      "are all undefined against a zero field. This fixture measures the pipeline's noise floor "
                      "instead -- see the noise_floor key.",
            "curvature_convention": CHART_CURVATURE_CONVENTION,
        }
    report = curvature_fidelity_report(H_est, H_true)
    mre = median_relative_error(h_est_norm, h_true_norm)
    scale = max(abs(float(np.median(h_true_norm))), MIN_TRUE_NORM)
    constant_truth = bool(float(np.ptp(h_true_norm)) / scale <= CONSTANT_TRUTH_REL_TOL)
    calibrated = not constant_truth
    return {
        "applicable": True,
        "constant_truth": constant_truth,
        "rank_calibration_applicable": calibrated,
        "rank_calibration_note": "" if calibrated else (
            "analytic ||H|| is constant over this fixture: Spearman rho has no ranks to correlate and the calibration "
            "regression has a zero-variance predictor, so both are UNDEFINED here and are reported as null rather "
            "than as numbers. Direction and magnitude remain well posed."),
        "direction_median_cosine": report["median_cosine_similarity"],
        "magnitude_median_ratio": report["median_magnitude_ratio"],
        "magnitude_ratio_cv": report["magnitude_ratio_cv"],
        "calibration_slope": report["calibration_slope"] if calibrated else None,
        "calibration_intercept": report["calibration_intercept"] if calibrated else None,
        "calibration_r2": report["calibration_r2"] if calibrated else None,
        "rank_spearman_rho": float(spearman_gate_statistic(h_est_norm, h_true_norm)) if calibrated else None,
        "median_relative_error": float(mre),
        "n_points": report["n_points"],
        "n_excluded": report["n_excluded"],
        "curvature_convention": report["curvature_convention"],
    }


def measure_r_over_R(X: np.ndarray, kth_distances: np.ndarray) -> dict[str, float]:
    """The skill's pass-regime statistic: median k-NN distance over median distance from the centroid."""
    r_knn = float(np.median(kth_distances))
    R = float(np.median(np.linalg.norm(X - X.mean(axis=0), axis=1)))
    return {"r_knn": r_knn, "R": R, "r_over_R": r_knn / R}
