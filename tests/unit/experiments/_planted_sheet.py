"""Synthetic sheets with known answers for the planted-label tests (planted_labels, planted_k1, planted_k2).

A patch of the sheet x = T u + sum_a n_a (1/2) u^T Q_a u around the anchor x = 0: T an orthonormal tangent frame, n_a
orthonormal normal directions, Q_a the bending pattern along n_a, u isotropic Gaussian chart coordinates. On such a
patch the chart coordinate of a point is u exactly, and a linear probe reads a quadratic label through the heights
(1/2) u^T Q_a u only. For an isotropic Gaussian chart the covariance of two heights is (s^4 / 2) tr(A B), so the gain
of the label (1/2) u^T H u on a one-pattern sheet is cos^2 of the Frobenius angle between H and Q."""

import numpy as np

from curvyprobes.geometry.ii_spectrum import sym_flatten
from curvyprobes.geometry.local_fit import sym_unflatten


def unit_sym(rng, d):
    """A random symmetric d x d matrix of unit Frobenius norm."""
    A = rng.standard_normal((d, d))
    A = A + A.T
    return A / np.linalg.norm(A)


def sym_basis(first, rng):
    """An orthonormal basis of the symmetric matrices, flattened as columns (m, m), whose leading columns span the
    given flattened matrices (m, c) in order."""
    m = first.shape[0]
    return np.linalg.qr(np.concatenate([first, rng.standard_normal((m, m - first.shape[1]))], axis=1))[0] * 1.0


def orthonormal_patterns(rng, d, count):
    """``count`` Frobenius-orthonormal symmetric matrices (count, d, d) and a full flattened basis that starts with
    them (m, m)."""
    m = d * (d + 1) // 2
    V = np.linalg.qr(rng.standard_normal((m, m)))[0]
    return sym_unflatten(V[:, :count].T, d), V


def patch(patterns, n=4000, D=12, s=0.3, seed=0, centre=None):
    """(X (n, D), T (D, d), u (n, d)): n points of the sheet bending as ``patterns`` (c, d, d), anchor at the origin.
    ``centre`` shifts the chart's centre off the anchor."""
    rng = np.random.default_rng(seed)
    patterns = np.asarray(patterns)
    d = patterns.shape[-1]
    frame = np.linalg.qr(rng.standard_normal((D, D)))[0]
    T, N = frame[:, :d], frame[:, d : d + patterns.shape[0]]
    u = s * rng.standard_normal((n, d)) + (0.0 if centre is None else centre)
    h = 0.5 * np.einsum("ni,aij,nj->na", u, patterns, u)
    return u @ T.T + h @ N.T, T, u


def at_angle(Q, theta, rng):
    """A unit symmetric matrix at Frobenius angle ``theta`` to the unit matrix Q."""
    P = unit_sym(rng, Q.shape[0])
    P = P - (P * Q).sum() * Q
    return np.cos(theta) * Q + np.sin(theta) * P / np.linalg.norm(P)


def flat(S):
    return sym_flatten(np.asarray(S))


def two_regions(seed=0, n=3000, D=12, s=0.3, c=3.0):
    """Two patches of one sheet, far apart along the first chart direction, each bending in every pattern around its
    own centre. Returns X (2n + 2, D), the latents u (2n + 2, 3), the tangent frame T, the two anchors (the patch
    centres) and their neighbour rows (2, n + 1). A probe on one patch can read any quadratic of the local chart; one
    weight for both patches can read it only if its curvature is the same in both."""
    rng = np.random.default_rng(seed)
    d, m = 3, 6
    patterns = sym_unflatten(np.linalg.qr(rng.standard_normal((m, m)))[0].T, d)
    frame = np.linalg.qr(rng.standard_normal((D, D)))[0]
    T, N = frame[:, :d], frame[:, d : d + m]
    rows, latents = [], []
    for centre in (np.array([-c, 0.0, 0.0]), np.array([c, 0.0, 0.0])):
        v = np.concatenate([np.zeros((1, d)), s * rng.standard_normal((n, d))])  # first row: the anchor
        rows.append((v + centre) @ T.T + 0.5 * np.einsum("ni,aij,nj->na", v, patterns, v) @ N.T)
        latents.append(v + centre)
    neigh = np.stack([np.arange(0, n + 1), np.arange(n + 1, 2 * n + 2)])
    return np.concatenate(rows), np.concatenate(latents), T, np.array([0, n + 1]), neigh
