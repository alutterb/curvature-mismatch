"""tools/animation/out_of_sample_probe_animation.py: the math behind the out-of-sample animation (numpy only).

K' = <w_N, II'> and H' on the sheet M' are checked against intrinsic Hessians built from finite differences of the
sheet's embedding alone. The scored errors are checked against the paper's finite-sample identity, and the
counterfactual fractions over random anchors are checked for the paper's ordering.
"""
import sys
from pathlib import Path

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "animation"))
import manifold_probe_animation as mpa  # noqa: E402
import out_of_sample_probe_animation as oos  # noqa: E402


ANCHORS = [mpa.ANCHOR, (0.0, 0.0), (-0.9, 0.4), (1.1, -1.0)]
W, B0 = np.array([0.7, -1.3, 0.9]), 0.4
BEND = np.array([[0.8, -0.3], [-0.3, 0.5]])


@pytest.fixture(scope="module")
def fitted():
    prob = mpa.make_problem()
    return prob["W"][-1], prob["B"][-1]


@pytest.fixture(scope="module")
def summary(fitted):
    return oos.counterfactual_summary(*fitted)


def fd_intrinsic_hessian(phi, embed, h=1e-3, hg=1e-4):
    """Intrinsic Hessian at s = 0 of phi(s) on the surface s -> embed(s), every derivative a finite difference."""
    e = np.eye(2)

    def metric(p):
        J = np.array([(embed(p + hg * e[i]) - embed(p - hg * e[i])) / (2 * hg) for i in range(2)])
        return J @ J.T

    p0 = np.zeros(2)
    dg = np.array([(metric(p0 + hg * e[m]) - metric(p0 - hg * e[m])) / (2 * hg) for m in range(2)])
    lower = 0.5 * (np.einsum("ijl->lij", dg) + np.einsum("jil->lij", dg) - dg)
    gamma = np.einsum("kl,lij->kij", np.linalg.inv(metric(p0)), lower)
    grad = np.array([(phi(h * e[i]) - phi(-h * e[i])) / (2 * h) for i in range(2)])
    hess = np.array([[(phi(h * (e[i] + e[j])) - phi(h * (e[i] - e[j])) - phi(h * (e[j] - e[i]))
                       + phi(-h * (e[i] + e[j]))) / (4 * h * h) for j in range(2)] for i in range(2)])
    return hess - np.einsum("kij,k->ij", gamma, grad)


@pytest.mark.parametrize("anchor", ANCHORS)
def test_probe_and_label_hessians_on_the_sheet_match_finite_differences(anchor):
    def embed(s):
        return oos.sheet(W, anchor, BEND, s)

    K = oos.sheet_probe_hessian(W, anchor, BEND)
    np.testing.assert_allclose(K, fd_intrinsic_hessian(lambda s: embed(s) @ W + B0, embed), atol=2e-5)
    # the same tensor as <w_N, II'>: II'_ij is the normal part of the second derivative of the embedding
    n = mpa.unit_normal(*anchor)
    np.testing.assert_allclose(K, np.einsum("ijk,k->ij", BEND[:, :, None] * n[None, None, :], W), atol=1e-12)
    H = oos.sheet_label_hessian(anchor)
    np.testing.assert_allclose(H, fd_intrinsic_hessian(lambda s: oos.sheet_label(anchor, s), embed), atol=2e-5)


@pytest.mark.parametrize("anchor", ANCHORS)
def test_toward_bend_makes_the_probe_facing_curvature_equal_the_label_hessian(anchor, fitted):
    w, _ = fitted
    BT = oos.toward_bend(w, anchor)
    np.testing.assert_allclose(oos.sheet_probe_hessian(w, anchor, BT), oos.sheet_label_hessian(anchor), atol=1e-12)
    np.testing.assert_allclose(oos.sheet_probe_hessian(w, anchor, -BT), -oos.sheet_label_hessian(anchor), atol=1e-12)
    # M's own bend reproduces the first animation's K_a
    np.testing.assert_allclose(oos.sheet_probe_hessian(w, anchor, oos.own_bend(anchor)), mpa.probe_hessian(w, *anchor),
                               atol=1e-12)


def test_the_frozen_probe_on_the_sheet_is_the_papers_surrogate(fitted):
    """yhat on M' bent by tB = yhat(a) + (J^T w).s + t q, q = 1/2 K'(s, s): the displacement alone changes nothing."""
    w, b = fitted
    a = mpa.ANCHOR
    assert w @ oos.offset_direction(w, *a) == pytest.approx(0.0, abs=1e-12)
    s = oos.neighbours(np.random.default_rng(3))
    BT = oos.toward_bend(w, a)
    q = oos.local_quadratic(w, a, BT, s)
    base = mpa.predict(w, b, *a) + s @ (oos.tangent_frame(*a).T @ w)
    for t in (-1.0, 0.0, 0.5, 1.0):
        np.testing.assert_allclose(oos.sheet(w, a, t * BT, s) @ w + b, base + t * q, atol=1e-12)


def test_scored_error_follows_the_papers_finite_sample_identity(fitted):
    """SSE(t) - SSE(0) = |q_c|^2 (t^2 - 2 t t*) with t* = <r_0, q_c>/|q_c|^2."""
    w, b = fitted
    a = mpa.ANCHOR
    rng = np.random.default_rng(4)
    s = oos.neighbours(rng)
    for B in (oos.toward_bend(w, a), oos.random_bend(w, a, s, rng, oos.toward_bend(w, a))):
        flat = oos.local_fit(w, b, a, np.zeros((2, 2)), s)
        y = oos.sheet_label(a, s)
        r0 = y - (oos.sheet(w, a, np.zeros((2, 2)), s) @ w + b)
        r0 -= r0.mean()
        qc = oos.local_quadratic(w, a, B, s)
        qc -= qc.mean()
        t_star = r0 @ qc / (qc @ qc)
        for t in (-1.0, 1.0, 2.0):
            got = oos.local_fit(w, b, a, t * B, s)["sse"] - flat["sse"]
            assert got == pytest.approx((qc @ qc) * (t * t - 2 * t * t_star), rel=1e-9, abs=1e-12)


def test_random_bend_matches_the_centred_amplitude(fitted):
    w, _ = fitted
    rng = np.random.default_rng(5)
    for _ in range(20):
        a = rng.uniform(-1, 1, 2)
        s = oos.neighbours(rng)
        BT = oos.toward_bend(w, a)
        BR = oos.random_bend(w, a, s, rng, BT)
        qt, qr = oos.local_quadratic(w, a, BT, s), oos.local_quadratic(w, a, BR, s)
        assert np.linalg.norm(qr - qr.mean()) == pytest.approx(np.linalg.norm(qt - qt.mean()), rel=1e-12)
        np.testing.assert_allclose(BR, BR.T)


def test_toward_helps_and_away_hurts_at_nearly_every_anchor(summary):
    T, O = summary["toward"], summary["own"]
    assert T["help"] >= 0.95 and T["hurt"] >= 0.97
    # the paper's literal setting, M's own bend at the anchor, sits in the paper's 79-99% / 97-100% band
    assert O["help"] >= 0.79 and O["hurt"] >= 0.97


def test_random_bend_shows_no_asymmetry_between_its_signs(summary):
    R = summary["random"]
    # either sign helps about as often, and both usually lose to flat, as in the paper's 22-36%
    assert abs(R["help"] - R["minus_help"]) < 0.1
    assert R["help"] < 0.5 and R["minus_help"] < 0.5


def test_errors_are_ordered_toward_flat_random_away(summary):
    flat = summary["flat"]
    T, R = summary["toward"], summary["random"]
    med = {k: np.median(v / flat) for k, v in
           dict(toward=T["plus"], random_plus=R["plus"], random_minus=R["minus"], away=T["minus"]).items()}
    assert med["toward"] < 1.0 < med["random_plus"] < med["away"]
    assert 1.0 < med["random_minus"] < med["away"]
    assert abs(np.log(med["random_plus"] / med["random_minus"])) < 0.1


@pytest.mark.parametrize("seed", [2, 3, 4])
def test_fractions_hold_over_seeds(fitted, seed):
    out = oos.counterfactual_summary(*fitted, n_anchors=256, seed=seed)
    assert out["toward"]["help"] >= 0.95 and out["toward"]["hurt"] >= 0.97
    assert abs(out["random"]["help"] - out["random"]["minus_help"]) < 0.12
