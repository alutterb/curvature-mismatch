"""Unit tests for ``pu_manifold.physics_curvature_probe``, the Phase 9 statistics module: the radial-tangential decomposition. Split from curvature-experiment/tests/test_physics_curvature_probe.py (P3 step 14)."""
from _helpers.paths import CE  # noqa: E402  (P3 step 14)
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(CE))
from pu_manifold import physics_curvature_probe as pcp  # noqa: E402
from pu_manifold import linear_probe  # noqa: E402
from curvyprobes.geometry import algebra


# Tolerance literals are test-local, NOT pre-registered constants (D9-18 enumerates what the
# freeze covers; tolerances are in none of those categories).
RTOL_DECOMPOSITION = 1e-10


FRAC_SPHERE_TOLERANCE = 0.10


def test_radial_decomposition_identity():
    rng = np.random.default_rng(5)
    n, out_dim = 300, 12
    H_vec = rng.normal(size=(n, out_dim))
    image = rng.normal(size=(n, out_dim)) + 3.0  # keep norms comfortably away from 0

    result = algebra.decompose_radial_tangential(H_vec, image, min_image_norm=1e-9)
    lhs = result["H_rad"] ** 2 + result["H_tan_norm"] ** 2
    rhs = result["H_norm"] ** 2
    np.testing.assert_allclose(lhs, rhs, rtol=RTOL_DECOMPOSITION, atol=1e-12)
    assert result["n_excluded_low_norm"] == 0


def test_radial_decomposition_on_analytic_sphere():
    """Anchor-at-known-answer: points on a unit d-sphere with an analytically exact radial mean
    curvature vector H = -d * u (u the outward unit normal), plus a small tangential
    perturbation, so both H_rad and a nonzero H_tan are exercised."""
    rng = np.random.default_rng(6)
    d = 5
    ambient = d + 1
    n = 400
    raw = rng.normal(size=(n, ambient))
    image = raw / np.linalg.norm(raw, axis=1, keepdims=True)  # points on the unit d-sphere

    tangential_noise = rng.normal(scale=0.05, size=(n, ambient))
    radial_component = np.einsum("ij,ij->i", tangential_noise, image)
    tangential_noise = tangential_noise - radial_component[:, None] * image  # project to tangent

    H_vec = -d * image + tangential_noise

    result = algebra.decompose_radial_tangential(H_vec, image, min_image_norm=1e-9)
    h_rad_median = float(np.median(result["H_rad"]))
    assert abs(h_rad_median - (-d)) <= FRAC_SPHERE_TOLERANCE * d


def test_radial_decomposition_excludes_low_norm_rows():
    rng = np.random.default_rng(7)
    n, out_dim = 50, 4
    H_vec = rng.normal(size=(n, out_dim))
    image = rng.normal(size=(n, out_dim)) + 3.0
    low_norm_rows = np.array([2, 5, 9])
    image[low_norm_rows] = 1e-12

    result = algebra.decompose_radial_tangential(H_vec, image, min_image_norm=1e-6)
    assert result["n_excluded_low_norm"] == len(low_norm_rows)
    assert np.all(np.isnan(result["H_rad"][low_norm_rows]))
    kept = np.setdiff1d(np.arange(n), low_norm_rows)
    assert np.all(np.isfinite(result["H_rad"][kept]))
