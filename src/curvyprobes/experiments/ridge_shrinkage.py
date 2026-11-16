"""Part 4 of the review checks: the numbers behind "t* > 1 at alpha = 100 is ridge shrinkage" (theory report A,
Proposition 6), from the probe weights and the embeddings alone.

If ridge shrank every component of w by one factor, the counterfactual's t* at a strong penalty would equal the
calibration slope of the label on the probe's prediction. It does not shrink uniformly: on a thin manifold the
directions normal to the local chart carry the least variance, so the penalty shrinks the normal part w_N, which
alone sets the probe's bending K, more than the tangent part. This module measures both: the calibration slope of y
on the paper's out-of-fold prediction at each penalty, and, per anchor, how much the tangent and normal parts of w
shrink from the tuned penalty to alpha = 100 in two frames (the top 16 principal directions of the patch, as report
A; and the decoder's tangent frame). Definitions: curvature-experiment/results/review-checks/PREREGISTRATION.md,
section 9.
"""

from typing import Any, Dict

import numpy as np


def calibration_slope(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Least-squares slope of y on y_hat over the rows where both are finite (with an intercept)."""
    m = np.isfinite(y) & np.isfinite(y_hat)
    yc, pc = y[m] - y[m].mean(), y_hat[m] - y_hat[m].mean()
    return float((yc @ pc) / (pc @ pc))


def frame_parts(w: np.ndarray, Q: np.ndarray) -> Dict[str, np.ndarray]:
    """Per anchor, the norms of the tangent part Q Q^T w and the normal part w - Q Q^T w of one weight, Q (b, D, d)
    with orthonormal columns."""
    c = np.einsum("bai,a->bi", Q, w)
    tan = np.linalg.norm(c, axis=1)
    nor = np.sqrt(np.maximum(w @ w - tan**2, 0.0))
    return {"tan": tan, "nor": nor}


def shrinkage(w_fixed: np.ndarray, w_tuned: np.ndarray, Q: np.ndarray) -> Dict[str, float]:
    """How much each part of w shrinks from the tuned penalty to the fixed one, per anchor, in the frames Q: the
    median over anchors of tuned over fixed for the normal and tangent parts (and the ratio of their medians), and the
    median share of ||w|| that is normal to the frame at each penalty."""
    f, t = frame_parts(w_fixed, Q), frame_parts(w_tuned, Q)
    out: Dict[str, float] = {}
    for part in ("nor", "tan"):
        out[f"{part}_ratio_p50"] = float(np.median(t[part] / f[part]))
        out[f"{part}_ratio_of_medians"] = float(np.median(t[part]) / np.median(f[part]))
    out["normal_fraction_fixed_p50"] = float(np.median(f["nor"] / np.linalg.norm(w_fixed)))
    out["normal_fraction_tuned_p50"] = float(np.median(t["nor"] / np.linalg.norm(w_tuned)))
    return out


def prediction_shrinkage(X: np.ndarray, y: np.ndarray, w_fixed: np.ndarray, w_tuned: np.ndarray) -> float:
    """Standard deviation of X w at the tuned penalty over that at the fixed one, over the label's finite rows."""
    m = np.isfinite(y)
    return float(np.std(X[m] @ w_tuned) / np.std(X[m] @ w_fixed))


def shrinkage_row(
    X: np.ndarray,
    y: np.ndarray,
    oof_fixed: np.ndarray,
    oof_tuned: np.ndarray,
    w_fixed: np.ndarray,
    w_tuned: np.ndarray,
    frames: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """One label's part 4 numbers; ``frames`` maps a frame name to its Q (b, D, d)."""
    return {
        "calibration_slope_fixed": calibration_slope(y, oof_fixed),
        "calibration_slope_tuned": calibration_slope(y, oof_tuned),
        "prediction_shrinkage": prediction_shrinkage(X, y, w_fixed, w_tuned),
        "w_norm_ratio": float(np.linalg.norm(w_tuned) / np.linalg.norm(w_fixed)),
        "frames": {name: shrinkage(w_fixed, w_tuned, Q) for name, Q in frames.items()},
    }
