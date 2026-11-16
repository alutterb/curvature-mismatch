"""The numerics of the review checks (experiments/review_checks_fit.py) on inputs with known answers.

1. The HC2 floor: on a chart quadratic with known Hessian B and heteroscedastic noise, ||h||^2 - floor averages to
   ||B||^2 over noise draws, and the HC2 variance of a linear functional <h, k> matches its spread across draws.
2. Keep against remove: the sums give SSE(0) - SSE(1) with the intercept refit, exactly.
3. The frame: on a random sheet, the orthonormal-frame bends and inner products equal the paper-chart ones of
   ``probe_facing.split_columns`` (pf_full, pf_tan, cross_full, cross_tan).
4. The halves are hess-denoise's, and the runner imports no torch.
"""

import subprocess
import sys

import numpy as np

from curvyprobes.experiments import review_checks_fit as rf
from curvyprobes.experiments.hessian_denoise import random_halves
from curvyprobes.geometry.algebra import quad_design
from curvyprobes.geometry.ii_spectrum import sym_flatten


def _design(rng, n=1500, d=3):
    u = rng.standard_normal((n, d))
    return u, quad_design(u)


def test_hc2_floor_is_unbiased_and_its_linear_variance_matches_the_spread():
    rng = np.random.default_rng(0)
    d = 3
    u, A = _design(rng, d=d)
    B = rng.standard_normal((d, d))
    B = 0.5 * (B + B.T)
    signal = 0.3 + u @ rng.standard_normal(d) + 0.5 * np.einsum("ni,ij,nj->n", u, B, u)
    sd = 0.5 * (1.0 + 0.5 * np.abs(u[:, 0]))  # noise that changes across the patch
    k = rng.standard_normal(d * (d + 1) // 2)
    corrected, lin, var = [], [], []
    for _ in range(400):
        y = signal + sd * rng.standard_normal(u.shape[0])
        fit = rf.quad_fit(A, y[:, None], d)
        h = fit["h"][0]
        corrected.append(h @ h - rf.floor(fit)[0])
        lin.append(h @ k)
        var.append(rf.linear_var(fit, k[None])[0])
    truth = float(sym_flatten(B) @ sym_flatten(B))
    assert abs(np.mean(corrected) - truth) < 0.03 * truth
    assert abs(np.mean(var) / np.var(lin) - 1.0) < 0.15


def test_floor_of_a_band_is_the_floor_of_its_projection():
    rng = np.random.default_rng(1)
    d = 3
    u, A = _design(rng, d=d)
    y = rng.standard_normal(u.shape[0])
    fit = rf.quad_fit(A, np.column_stack([y, 2.0 * y]), d)
    P = np.linalg.qr(rng.standard_normal((6, 2)))[0]
    full, band = rf.floor(fit), rf.floor(fit, P)
    assert np.allclose(full[1], 4.0 * full[0]) and 0.0 < band[0] < full[0]
    assert np.isclose(rf.floor(fit, np.eye(6))[0], full[0])


def test_keep_remove_is_the_sse_difference_with_the_intercept_refit():
    rng = np.random.default_rng(2)
    y, base, q = rng.standard_normal((3, 200))

    def sse(t):
        r = y - base - t * q
        return float(((r - r.mean()) ** 2).sum())

    eq, qq = rf.keep_remove(y, base, q)
    assert np.isclose(sse(0.0) - sse(1.0), 2.0 * eq - qq)
    assert np.isclose(eq / qq, min(np.linspace(-3, 3, 6001), key=sse), atol=1e-3)


def _sheet(rng, D=12, d=3):
    J = rng.standard_normal((D, d))
    Hess = rng.standard_normal((D, d, d))
    Hess = 0.5 * (Hess + Hess.transpose(0, 2, 1))
    image = rng.standard_normal(D)
    return J, Hess, image


def test_the_frame_reproduces_the_paper_chart_bends():
    from curvyprobes.geometry.decoder import geometry_from_arrays
    from curvyprobes.probes.probe_facing import split_columns

    rng = np.random.default_rng(3)
    J, Hess, image = _sheet(rng)
    w = rng.standard_normal(J.shape[0])
    geo = geometry_from_arrays(J[None], Hess[None], image[None])
    Hy = rng.standard_normal((3, 3))
    Hy = 0.5 * (Hy + Hy.T)
    cols = split_columns(geo, w, 0.0, Hy[None], Hy[None], 3)["cols"]
    frame = rf.anchor_frame(J, Hess, image)
    sp = rf.split_weights(w[None], frame)
    R = np.linalg.qr(J)[1]
    Rinv = np.linalg.inv(R)
    h = sym_flatten(Rinv.T @ Hy @ Rinv)  # the paper chart's Hessian in the orthonormal frame
    assert np.isclose(np.linalg.norm(sp["K"][0]), cols["pf_full"][0])
    assert np.isclose(np.linalg.norm(sp["KS"][0]), cols["pf_tan"][0])
    assert np.isclose(h @ sp["K"][0], cols["cross_full"][0])
    assert np.isclose(h @ sp["KS"][0], cols["cross_tan"][0])


def test_patterns_are_orthonormal_and_the_random_bend_is_reproducible():
    rng = np.random.default_rng(4)
    J, Hess, image = _sheet(rng)
    frame = rf.anchor_frame(J, Hess, image)
    assert np.allclose(frame["V"].T @ frame["V"], np.eye(6), atol=1e-10)
    assert np.all(np.diff(frame["s"]) <= 1e-12)
    kv = rf.random_direction(frame, np.random.default_rng(0))
    kv2 = rf.random_direction(frame, np.random.default_rng(0))
    assert np.array_equal(kv, kv2) and kv.shape == (6,)


def test_patch_halves_are_hess_denoises_halves():
    neigh = np.arange(40).reshape(4, 10) + 100
    in_A = rf.patch_halves(4, 10, 7)
    nA, nB, half = random_halves(neigh, 7)
    assert half == 5
    for i in range(4):
        assert set(neigh[i][in_A[i]]) == set(nA[i]) and set(neigh[i][~in_A[i]]) == set(nB[i])


def test_the_runner_imports_no_torch():
    code = "import sys, curvyprobes.experiments.review_checks; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"


def test_anchor_label_matches_the_committed_intervention_code():
    from curvyprobes.experiments import normal_scaling_controls as nsc
    from curvyprobes.experiments.normal_scaling import scaling_at_anchor
    from curvyprobes.geometry.decoder import geometry_from_arrays

    rng = np.random.default_rng(5)
    J, Hess, image = _sheet(rng)
    D, k = J.shape[0], 120
    x0 = rng.standard_normal(D)
    Xn = x0 + rng.standard_normal((k, D))
    y = rng.standard_normal(k)
    fold = rng.integers(0, 5, k)
    probe = rf.Probe(w=rng.standard_normal(D), b=0.3, W=rng.standard_normal((5, D)), bf=rng.standard_normal(5))
    T = np.column_stack([y, y, y])
    cfg = rf.ChecksConfig(min_full=20, min_half=20)
    frame = rf.anchor_frame(J, Hess, image)
    got = rf.anchor_label(Xn, x0, frame, T, fold, np.arange(k) < k // 2, ((probe, probe),), np.zeros(6), cfg)
    geo = geometry_from_arrays(J[None], Hess[None], image[None])
    xhat = image / np.linalg.norm(image)
    args = (Xn, y, x0, probe.w, geo["J"][0], geo["g"][0], geo["ginv"][0], geo["II"][0], xhat)
    ref = scaling_at_anchor(*args, np.random.default_rng(0))["S_model"]
    ctl = nsc.controls_at_anchor(
        *args, nsc.in_sphere(geo["II"][0], xhat), probe.W, probe.bf, fold, np.random.default_rng(0)
    )["oof:S_model"]
    assert np.isclose(got["eq_in"][0, 0, 0], ref["eq"]) and np.isclose(got["qq"][0, 0, 0], ref["qq"])
    assert np.isclose(got["eq_oof"][0, 0, 0], ctl[0]) and np.isclose(got["qq_oof"][0, 0, 0], ctl[1])
    assert np.isnan(got["eq_in"][0, 2, 0]) and np.isfinite(got["HK"][0, 2, 0])
