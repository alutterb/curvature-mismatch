"""geometry/whitening.py: A whitens and is invertible; the tangent-frame turning rate is 0 for parallel frames and
the curvature on a circle."""

import numpy as np

from curvyprobes.geometry.whitening import turning_rate, whitening


def test_whitening_whitens_and_is_invertible():
    rng = np.random.default_rng(0)
    L = rng.standard_normal((6, 6))
    X = rng.standard_normal((20000, 6)) @ L.T + 3.0
    wh = whitening(X, rel_eps=1e-9)
    Xw = (X - wh["mean"]) @ wh["A"]
    assert np.allclose(np.cov(Xw, rowvar=False, bias=True), np.eye(6), atol=1e-6)
    assert np.allclose(wh["A"] @ wh["A_inv"], np.eye(6), atol=1e-9) and np.allclose(wh["A"], wh["A"].T)
    S = np.cov(X, rowvar=False, bias=True)
    assert np.isclose(float(wh["eps"]), 1e-9 * np.trace(S) / 6)
    assert np.isclose(float(wh["cond"]), np.linalg.cond(S + float(wh["eps"]) * np.eye(6)))


def test_turning_rate_is_zero_for_parallel_frames_and_the_curvature_on_a_circle():
    theta = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    pts = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=1)
    tang = np.stack([-np.sin(theta), np.cos(theta), np.zeros_like(theta)], axis=1)[:, :, None]
    rate = turning_rate(tang, pts, 4)
    assert np.allclose(rate, 1.0, atol=1e-3)  # unit circle: the angle per unit chord tends to the curvature 1
    flat = np.repeat(np.eye(3)[None, :, :1], 200, axis=0)
    assert np.allclose(turning_rate(flat, pts, 4), 0.0, atol=1e-7)
    assert np.allclose(turning_rate(tang, 3 * pts, 4), 1 / 3, atol=1e-3)  # radius 3: curvature 1/3
