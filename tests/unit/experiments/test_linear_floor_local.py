"""experiments/linear_floor.py, the local design and the geometry test: the projected-decoder check, the whitened II
of a sphere against the ellipsoid's closed form, the two sides of the partition read only their own labels, a planted
predictor is found by the held-out test, the primary reading, and run_label end to end on the smoke fixture."""

import numpy as np
import pytest
from _floor_fixture import Floor

from curvyprobes.experiments import linear_floor as lf


@pytest.fixture(scope="module")
def fl(tmp_path_factory):
    return Floor(tmp_path_factory.mktemp("floor"))


def test_the_projected_decoder_check(fl):
    from curvyprobes.probes.probe_facing import split_columns

    b, _, d = fl.geo["J"].shape
    Z = np.zeros((b, d, d))
    checks = split_columns(fl.geo, np.ones(fl.X.shape[1]), 0.0, Z, Z, d)["checks"]
    assert lf.geometry_check(fl.geo, checks)["ok"]
    with pytest.raises(SystemExit, match="not that of the projected decoder"):
        lf.geometry_check({**fl.geo, "image": 2 * fl.geo["image"]}, checks)


def test_the_whitened_sphere_is_the_ellipsoid():
    """The unit 2-sphere in R^3 (chart (theta, phi)) under A = diag(a): II' from whitened_geometry equals the
    ellipsoid's closed form II(u, v) = -(u^T M v) / |M x| n, n = M x / |M x|, M = A^-2, x = A phi(theta, phi)."""
    th, ph = np.meshgrid(np.linspace(0.4, 2.6, 5), np.linspace(0.1, 6.0, 6))
    th, ph = th.ravel(), ph.ravel()
    st, ct, sp, cp = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)
    img = np.stack([st * cp, st * sp, ct], axis=1)
    J = np.stack([np.stack([ct * cp, ct * sp, -st], 1), np.stack([-st * sp, st * cp, 0 * st], 1)], axis=2)
    H = np.zeros((th.size, 3, 2, 2))
    H[:, :, 0, 0] = -img
    H[:, :, 0, 1] = H[:, :, 1, 0] = np.stack([-ct * sp, ct * cp, 0 * st], 1)
    H[:, :, 1, 1] = np.stack([-st * cp, -st * sp, 0 * st], 1)
    a = np.array([1.0, 2.0, 0.5])
    geo = lf.whitened_geometry(J, H, img, {"A": np.diag(a), "mean": np.zeros(3)})
    M = np.diag(a**-2)
    x = img * a
    Mx = x @ M
    nrm = np.linalg.norm(Mx, axis=1)
    Jw = J * a[None, :, None]
    h = -np.einsum("bai,ac,bcj->bij", Jw, M, Jw) / nrm[:, None, None]
    want = h[:, None] * (Mx / nrm[:, None])[:, :, None, None]
    assert np.allclose(geo["II"], want, atol=1e-10)
    raw = lf.whitened_geometry(J, H, img, {"A": np.eye(3), "mean": np.zeros(3)})
    assert np.allclose(raw["II"], -np.einsum("bij,ba->baij", raw["g"], img), atol=1e-12)  # the sphere: II = -g x


def test_the_whitened_k_star_is_the_direct_contraction():
    """Plan review F5: ||K*'|| from split_columns on the whitened geometry is ||<(I - P_T') w', II'>||_g', computed here
    with P_T' = J' (J'^T J')^-1 J'^T, and does not depend on the image (no longer a normal after whitening)."""
    from curvyprobes.geometry.whitening import whitening

    rng = np.random.default_rng(4)
    b, D, d = 6, 10, 3
    J = rng.standard_normal((b, D, d))
    H = rng.standard_normal((b, D, d, d))
    H = 0.5 * (H + np.swapaxes(H, 2, 3))
    img = rng.standard_normal((b, D))
    wh = whitening(rng.standard_normal((500, D)) @ rng.standard_normal((D, D)))
    w = wh["A_inv"] @ rng.standard_normal(D)
    geo = lf.whitened_geometry(J, H, img, wh)
    Q = lf.frames(geo, False)["Q"]
    got = lf.readout_predictors(geo, Q, w, 0.0, split=False)["K"]
    Jw = geo["J"]
    PT = np.einsum("bai,bij,bcj->bac", Jw, np.linalg.inv(np.einsum("bai,baj->bij", Jw, Jw)), Jw)
    wN = w[None] - np.einsum("bac,c->ba", PT, w)
    K = np.einsum("baij,ba->bij", geo["II"], wN)
    gi = geo["ginv"]
    want = np.sqrt(np.einsum("bij,bjk,bkl,bli->b", gi, K, gi, K))
    assert np.allclose(got, want, rtol=1e-10) and np.allclose(lf.k_norm(geo, Q, w), want, rtol=1e-10)
    other = lf.readout_predictors({**geo, "image": rng.standard_normal((b, D))}, Q, w, 0.0, split=False)["K"]
    assert np.array_equal(other, got)


def test_each_side_reads_only_its_own_labels(fl):
    """Changing P_1's labels leaves P_0's predictors unchanged; changing P_0's labels leaves the local floor computed
    on P_1 unchanged."""
    from curvyprobes.geometry.whitening import whitening

    part = fl.frozen["part"]
    wh = whitening(fl.X)
    geo_w = lf.whitened_geometry(fl.geo["J"], fl.geo["Hess"], fl.geo["image"], wh)
    fr, fr_w = lf.frames(fl.geo, True), lf.frames(geo_w, False)
    turn = (np.zeros(fl.a.size), np.zeros(fl.a.size))

    def preds(y):
        return lf.part_predictors(
            fl.X, y, part, 0, fl.a, fl.panel, fl.geo, geo_w, fr, fr_w, wh, fl.frozen["halves"][0], fl.dist10, turn, 32
        )

    y1 = fl.y.copy()
    y1[part == 1] = np.random.default_rng(1).standard_normal((part == 1).sum())
    a, b = preds(fl.y), preds(y1)
    assert np.array_equal(a["pred"], b["pred"], equal_nan=True) and np.array_equal(a["base"], b["base"], equal_nan=True)
    assert np.isfinite(a["pred"]).mean() > 0.9 and a["pred"].shape == (fl.a.size, len(lf.PREDICTORS))
    y0 = fl.y.copy()
    y0[part == 0] = np.random.default_rng(2).standard_normal((part == 0).sum())
    t, u = (
        lf.local_terms(lf.side_readouts(fl.X, yy, part, 1, 0.1, fl.cfg, 7), fl.panel["indices"]) for yy in (fl.y, y0)
    )
    for k in t:
        assert np.array_equal(t[k], u[k], equal_nan=True), k
    assert np.isfinite(t["G"]).all() and (t["count"] > 0).all()


def test_a_planted_predictor_is_found_and_noise_is_not():
    rng = np.random.default_rng(3)
    b = 256
    blocks = np.repeat(np.arange(32), 8)
    halvings = np.array([rng.permutation(np.repeat([0, 1], 16)) for _ in range(6)])
    base = [rng.standard_normal((b, 4)) for _ in range(2)]
    signal = [rng.standard_normal(b) for _ in range(2)]
    target = [signal[e] + 0.5 * rng.standard_normal(b) for e in range(2)]
    pred = [np.stack([signal[e], rng.standard_normal(b)], axis=1) for e in range(2)]
    gt = lf.geometry_test(base, pred, target, blocks, halvings, 100, 4)
    assert gt["delta"][0] > 0.5 and abs(gt["delta"][1]) < 0.05
    lo, hi = np.percentile(gt["draws"][:, 0], [1.25, 98.75])
    assert lo > 0.3 and gt["draws"].shape == (100, 2)


def test_the_primary_reading():
    assert lf.primary_reading(False, 0.2, 0.4) == "not interpretable: local floor not reliably measured"
    assert lf.primary_reading(True, 0.01, 0.2) == "adds held-out information about the floor"
    assert lf.primary_reading(True, -0.05, 0.019) == "no added value"
    assert lf.primary_reading(True, -0.05, 0.05) == "inconclusive"
