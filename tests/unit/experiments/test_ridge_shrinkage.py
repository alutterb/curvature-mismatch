"""Part 4's shrinkage numbers (experiments/ridge_shrinkage.py) on weights with a known tangent and normal split."""

import numpy as np

from curvyprobes.experiments import ridge_shrinkage as rs


def test_shrinkage_of_a_planted_split_and_the_calibration_slope():
    rng = np.random.default_rng(0)
    D, d, b = 20, 3, 5
    Q = np.stack([np.linalg.qr(rng.standard_normal((D, d)))[0] for _ in range(b)])
    t, n = rng.standard_normal(D), rng.standard_normal(D)
    P = Q[0] @ Q[0].T  # one anchor's frame: the tangent part grows 2 times, the normal part 6 times
    t, n = P @ t, n - P @ n
    w_fixed, w_tuned = (
        t / np.linalg.norm(t) + n / np.linalg.norm(n),
        2 * t / np.linalg.norm(t) + 6 * n / np.linalg.norm(n),
    )
    out = rs.shrinkage(w_fixed, w_tuned, Q[:1])
    assert np.isclose(out["tan_ratio_p50"], 2.0) and np.isclose(out["nor_ratio_p50"], 6.0)
    assert np.isclose(out["normal_fraction_tuned_p50"], 6.0 / np.sqrt(40.0))
    y_hat = rng.standard_normal(1000)
    y = 1.3 * y_hat + 0.1 * rng.standard_normal(1000)
    y[:10] = np.nan
    assert abs(rs.calibration_slope(y, y_hat) - 1.3) < 0.01
