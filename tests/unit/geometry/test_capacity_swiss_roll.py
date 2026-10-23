"""Test 1 Swiss roll check (CLAUDE.md, spec "Checks"): on the analytic roll x = (t cos t, h, t sin t) the batched fit and
G reproduce the analytic values to 1e-6, a label curved along the arc length s is aligned with the roll's bending, one
curved along h is not. s is the arc length s(t) = (t sqrt(1 + t^2) + asinh t) / 2, not the angle t: the exact values
hold only in arc length. The roll is not on a sphere, so the radial step is off."""
import numpy as np

from curvyprobes.geometry.ii_spectrum import sym_flatten
from curvyprobes.geometry.local_fit import ii_frames, local_fit
from curvyprobes.stats import alignment_terms, ratio_of_sums


def roll(t, h):
    return np.stack([t * np.cos(t), h, t * np.sin(t)], axis=-1)


def arc(t):
    return 0.5 * (t * np.sqrt(1 + t**2) + np.arcsinh(t))


def roll_geometry(t):
    """Analytic J (b, 3, 2) and Hess (b, 3, 2, 2) in the (t, h) chart."""
    b = t.size
    J = np.zeros((b, 3, 2))
    J[:, :, 0] = np.stack([np.cos(t) - t * np.sin(t), np.zeros(b), np.sin(t) + t * np.cos(t)], axis=1)
    J[:, 1, 1] = 1.0
    H = np.zeros((b, 3, 2, 2))
    H[:, :, 0, 0] = np.stack([-2 * np.sin(t) - t * np.cos(t), np.zeros(b), 2 * np.cos(t) - t * np.sin(t)], axis=1)
    return J, H


LABELS = {  # name: (f(s, h), its Hessian in arc-length coordinates (s, h))
    "s2": (lambda s, h: s**2, np.array([[2.0, 0.0], [0.0, 0.0]])),
    "h2": (lambda s, h: h**2, np.array([[0.0, 0.0], [0.0, 2.0]])),
    "s2-h2": (lambda s, h: s**2 - h**2, np.array([[2.0, 0.0], [0.0, -2.0]])),
    "sh": (lambda s, h: s * h, np.array([[0.0, 1.0], [1.0, 0.0]])),
}


def _patches(t0, h0, rng, n_pairs=200, radius=1e-4):
    """Points exactly on the roll in +-pairs around each anchor (the pairs cancel the cubic term's leak), with their
    arc-length offsets (ds, dh) from their own anchor. A label is evaluated on these offsets, which leaves its Hessian
    unchanged and avoids the cancellation of f(s) ~ 1e4 against a quadratic part ~ 1e-8."""
    pts, local, neigh, start = [roll(t0, h0)], [np.zeros((t0.size, 2))], [], t0.size
    for t, h in zip(t0, h0):
        ds = radius * rng.standard_normal((n_pairs, 2))
        tt = t + np.concatenate([ds[:, 0], -ds[:, 0]]) / np.sqrt(1 + t**2)
        hh = h + np.concatenate([ds[:, 1], -ds[:, 1]])
        pts.append(roll(tt, hh))
        local.append(np.stack([arc(tt) - arc(t), hh - h], axis=1))
        neigh.append(np.arange(start, start + 2 * n_pairs))
        start += 2 * n_pairs
    return np.concatenate(pts), np.concatenate(local), np.stack(neigh)


def _setup():
    rng = np.random.default_rng(20261014)
    t0 = rng.uniform(1.5 * np.pi, 4.5 * np.pi, 8)
    h0 = rng.uniform(0.0, 21.0, 8)
    X, local, neigh = _patches(t0, h0, rng)
    J, H = roll_geometry(t0)
    return X, neigh, local[:, 0], local[:, 1], J, H


def _analytic_in_fit_frame(Q, J, hess_sh):
    """The (s, h) Hessian in the frame Q of the fit: the frames agree up to the signs QR gives the columns."""
    E = J / np.linalg.norm(J, axis=1, keepdims=True)
    S = np.sign(np.einsum("bai,bai->bi", Q, E))
    return sym_flatten(S[:, :, None] * hess_sh[None] * S[:, None, :])


def _G(h, V, traceless, k=1):
    t = alignment_terms(h[None], h[None], V, [k], traceless=traceless)
    return ratio_of_sums(t["num"][k], t["den"])


def test_fit_reproduces_the_analytic_hessians_and_g_on_the_roll():
    X, neigh, s_all, h_all, J, H = _setup()
    b = J.shape[0]
    full = ii_frames(J, H, np.zeros((b, 3)), radial=False, traceless=False)
    trl = ii_frames(J, H, np.zeros((b, 3)), radial=False, traceless=True)
    T = np.stack([f(s_all, h_all) for f, _ in LABELS.values()], axis=1)
    fit = local_fit(X, np.arange(b), neigh, full["Q"], T, min_rows=10)
    exact = np.stack([_analytic_in_fit_frame(full["Q"], J, hs) for _, hs in LABELS.values()], axis=1)
    assert np.abs(fit["hess"] - exact).max() / np.abs(exact).max() < 1e-6
    want = {"s2": (True, 1.0), "h2": (True, 0.0), "s2-h2": (False, 1.0), "sh": (False, 0.0)}
    for j, name in enumerate(LABELS):
        full_variant, value = want[name]
        V = full["V"] if full_variant else trl["V"]
        g_exact = _G(exact[:, j : j + 1], V, traceless=not full_variant)
        g_fit = _G(fit["hess"][:, j : j + 1], V, traceless=not full_variant)
        assert abs(g_exact[0] - value) < 1e-12, name
        assert abs(g_fit[0] - value) < 1e-6, name


def test_the_roll_bends_only_along_s():
    _, _, _, _, J, H = _setup()
    fr = ii_frames(J, H, np.zeros((J.shape[0], 3)), radial=False, traceless=False)
    assert (fr["s"][:, 1:] < 1e-12 * fr["s"][:, :1]).all()  # II has rank one: ds (x) ds
    e_ss = _analytic_in_fit_frame(fr["Q"], J, np.array([[1.0, 0.0], [0.0, 0.0]]))
    assert np.allclose(np.abs(np.einsum("bm,bm->b", fr["V"][:, :, 0], e_ss)), 1.0, atol=1e-12)
