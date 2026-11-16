"""normal-scaling --controls (experiments/normal_scaling_controls.py): each control variant on a synthetic patch whose
answer is known, the shared helpers, and the runner with and without the flag.

The patch is an exactly quadratic sheet x = x0 + J z + (1/2) sum_a N_a z^T B_a z with normals N_a orthogonal to the
tangent columns and to x0, a non-identity metric, and a label that is exactly linear in x. There the chart coordinate
is u = z, the data-side normal readout X w_S equals the decoder quadratic q, and S_model has t* = 1."""

import json

import numpy as np
import pytest
from scipy.stats import binomtest, ortho_group
from sklearn.linear_model import Ridge

from curvyprobes import runtime
from curvyprobes.experiments import normal_scaling
from curvyprobes.experiments import normal_scaling_controls as nc
from curvyprobes.stats import overlap_matrix


D, d, N = 12, 3, 400


def _patch(seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    frame = np.linalg.qr(rng.standard_normal((D, D)))[0]
    x0, T, Nrm = frame[:, 0], frame[:, 1 : 1 + d], frame[:, 1 + d :]
    J = T @ (np.eye(d) + 0.3 * rng.standard_normal((d, d)))
    g = J.T @ J
    B = rng.standard_normal((Nrm.shape[1], d, d))
    B = B + B.transpose(0, 2, 1)
    II = np.einsum("an,nij->aij", Nrm, B)
    z = 0.2 * rng.standard_normal((N, d))
    X = x0 + z @ J.T + 0.5 * np.einsum("ki,aij,kj->ka", z, II, z)
    w = J @ rng.standard_normal(d) + Nrm @ rng.standard_normal(Nrm.shape[1])
    y = X @ w + noise * rng.standard_normal(N)
    B2 = rng.standard_normal(B.shape)
    II_other = np.einsum("an,nij->aij", Nrm, B2 + B2.transpose(0, 2, 1))
    return {"X": X, "y": y, "x0": x0, "w": w, "J": J, "g": g, "ginv": np.linalg.inv(g), "II": II, "xhat": x0,
            "II_other": II_other, "z": z, "Nrm": Nrm}  # fmt: skip


def _score(p, II_other=None, W=None, b=None, fold=None, y=None, seed=1):
    W = np.tile(p["w"], (5, 1)) if W is None else W
    b = np.zeros(len(W)) if b is None else b
    fold = np.arange(N) % len(W) if fold is None else fold
    return nc.controls_at_anchor(
        p["X"], p["y"] if y is None else y, p["x0"], p["w"], p["J"], p["g"], p["ginv"], p["II"], p["xhat"],
        nc.in_sphere(p["II_other"] if II_other is None else II_other, p["xhat"]), W, b, fold, np.random.default_rng(seed),
    )  # fmt: skip


def _reference(p, y=None):
    return normal_scaling.scaling_at_anchor(
        p["X"], p["y"] if y is None else y, p["x0"], p["w"], p["J"], p["g"], p["ginv"], p["II"], p["xhat"],
        np.random.default_rng(0),
    )  # fmt: skip


def test_the_control_path_scores_the_papers_quadratic():
    p = _patch(noise=0.3)
    sc, ref = _score(p), _reference(p)
    for v in ("S", "S_model"):
        assert sc[v][0] == pytest.approx(ref[v]["eq"], rel=1e-10)
        assert sc[v][1] == pytest.approx(ref[v]["qq"], rel=1e-10)
        assert sc[v][2] == pytest.approx(ref["sst"], rel=1e-12)
    assert set(sc) == set(nc.VARIANTS)


def test_on_an_exact_sheet_the_real_geometry_has_t_star_one_and_every_control_less():
    sc = _score(_patch())
    eq, qq, _ = sc["S_model"]
    assert eq / qq == pytest.approx(1.0, abs=1e-9)
    for v in ("shuffle", "rot_normal", "rot_tangent"):
        assert sc[v][1] == pytest.approx(qq, rel=1e-10)  # matched centred amplitude on the actual neighbours
        assert sc[v][0] / sc[v][1] < 0.9  # Cauchy-Schwarz: only q itself reaches t* = 1


def test_shuffle_with_the_anchors_own_form_is_the_real_row_and_a_foreign_form_is_not():
    p = _patch(noise=0.3)
    same = _score(p, II_other=p["II"])
    assert same["shuffle"][0] == pytest.approx(same["S_model"][0], rel=1e-10)
    other = _score(p)
    assert abs(other["shuffle"][0] - other["S_model"][0]) > 1e-3 * abs(other["S_model"][0])
    # the foreign form is contracted with this anchor's w_S and evaluated on this anchor's chart coordinates
    _, _, (wS,) = nc.split_weight(p["w"][None, :], p["J"], p["ginv"], p["xhat"])
    q = nc.matched(nc.quadratic(p["z"], np.einsum("aij,a->ij", p["II_other"], wS)), nc.quadratic(p["z"], np.einsum("aij,a->ij", p["II"], wS)))  # fmt: skip
    e0 = nc.centred(p["y"] - p["X"] @ (p["w"] - wS))
    assert other["shuffle"][0] == pytest.approx(float(e0 @ q), rel=1e-9)


def test_rot_normal_is_a_haar_rotation_of_the_in_sphere_normal_space():
    p = _patch()
    _, _, (wS,) = nc.split_weight(p["w"][None, :], p["J"], p["ginv"], p["xhat"])
    v = nc.normal_direction(wS, p["J"], p["ginv"], p["xhat"], np.random.default_rng(3))
    assert np.linalg.norm(v) == pytest.approx(np.linalg.norm(wS))
    assert np.abs(p["J"].T @ v).max() < 1e-12 and abs(v @ p["xhat"]) < 1e-12
    # an explicit rotation R of that space: <w_S, R II^S> = <R^T w_S, II^S>, and R^T w_S keeps |w_S| inside the space
    R = p["Nrm"] @ ortho_group.rvs(p["Nrm"].shape[1], random_state=np.random.default_rng(4)) @ p["Nrm"].T
    lhs = np.einsum("aij,a->ij", np.einsum("ab,bij->aij", R, p["II"]), wS)
    assert np.allclose(lhs, np.einsum("aij,a->ij", p["II"], R.T @ wS))
    assert np.linalg.norm(R.T @ wS) == pytest.approx(np.linalg.norm(wS))


def test_rot_tangent_keeps_the_metric_norm_and_the_principal_curvatures():
    p = _patch()
    A = np.einsum("aij,a->ij", p["II"], p["w"])
    Q = ortho_group.rvs(d, random_state=np.random.default_rng(5))
    A_rot = nc.rotate_tangent(A, p["g"], Q)
    gnorm = lambda M: np.einsum("ij,jk,kl,li->", p["ginv"], M, p["ginv"], M)
    assert gnorm(A_rot) == pytest.approx(gnorm(A))
    shape = lambda M: np.sort(np.linalg.eigvals(p["ginv"] @ M).real)
    assert np.allclose(shape(A_rot), shape(A))
    assert not np.allclose(A_rot, A)
    assert np.allclose(nc.rotate_tangent(A, p["g"], np.eye(d)), A)


def test_placebo_scores_the_probes_own_prediction_and_ignores_the_label():
    p = _patch()
    noise = np.random.default_rng(6).standard_normal(N)
    sc, sc_noise = _score(p), _score(p, y=noise)
    _, _, (wS,) = nc.split_weight(p["w"][None, :], p["J"], p["ginv"], p["xhat"])
    for v in nc.GEOMETRIES:
        assert sc[f"placebo:{v}"] == pytest.approx(sc_noise[f"placebo:{v}"])  # y enters only through w
        assert sc[f"placebo:{v}"][2] == pytest.approx(float((nc.centred(p["X"] @ p["w"]) ** 2).sum()))
    # y := X w run through the paper's row gives the placebo row
    ref = _reference(p, y=p["X"] @ p["w"] + 0.7)
    assert sc_noise["placebo:S_model"][0] == pytest.approx(ref["S_model"]["eq"], rel=1e-9)
    assert sc["placebo:S_model"][0] / sc["placebo:S_model"][1] == pytest.approx(1.0, abs=1e-9)  # an exact decoder
    # the real row's cross term is the placebo's plus the full probe's residual against q
    q = nc.centred(nc.quadratic(p["z"], np.einsum("aij,a->ij", p["II"], wS)))
    resid = nc.centred(noise - p["X"] @ p["w"])
    assert sc_noise["S_model"][0] == pytest.approx(sc_noise["placebo:S_model"][0] + float(resid @ q), rel=1e-9)


def test_out_of_fold_rows_use_the_fit_that_excluded_each_neighbour():
    p = _patch(noise=0.3)
    same = _score(p)
    for v in ("S", "S_model"):
        assert same[f"oof:{v}"] == pytest.approx(same[v], rel=1e-9)  # every fold fit equal to the full fit
    rng = np.random.default_rng(7)
    W, b, fold = p["w"] + 0.2 * rng.standard_normal((5, D)), rng.standard_normal(5), rng.integers(0, 5, N)
    sc = _score(p, W=W, b=b, fold=fold)
    base, q_data, q_model = np.zeros(N), np.zeros(N), np.zeros(N)
    for k in range(N):  # one neighbour at a time, with its own fold's weight split at the anchor
        (wT,), (w_rad,), (wS,) = nc.split_weight(W[fold[k]][None, :], p["J"], p["ginv"], p["xhat"])
        base[k] = p["X"][k] @ (wT + w_rad) + b[fold[k]]
        q_data[k] = p["X"][k] @ wS
        q_model[k] = 0.5 * p["z"][k] @ np.einsum("aij,a->ij", nc.in_sphere(p["II"], p["xhat"]), wS) @ p["z"][k]
    e0 = nc.centred(p["y"] - base)
    for v, q in (("oof:S", nc.centred(q_data)), ("oof:S_model", nc.centred(q_model))):
        assert sc[v] == pytest.approx((float(e0 @ q), float(q @ q), float((nc.centred(p["y"]) ** 2).sum())), rel=1e-9)


def test_fold_fits_hold_each_finite_row_out_of_exactly_one_fit():
    rng = np.random.default_rng(8)
    X = rng.standard_normal((300, 6))
    y = X @ rng.standard_normal(6) + 0.1 * rng.standard_normal(300)
    y[::17] = np.nan
    W, b, fold = nc.fold_fits(X, y, 1.0, 5, 11)
    fin = np.isfinite(y)
    assert (fold[~fin] == -1).all() and set(fold[fin]) == set(range(5))
    for f in range(5):
        ridge = Ridge(alpha=1.0).fit(X[fin & (fold != f)], y[fin & (fold != f)])
        assert np.allclose(W[f], ridge.coef_) and b[f] == pytest.approx(ridge.intercept_)


def test_partners_are_other_anchors_with_no_shared_neighbour():
    ov = np.array([[1.0, 0.0, 0.2, 0.0], [0.0, 1.0, 0.0, 0.0], [0.2, 0.0, 1.0, 0.3], [0.5, 0.4, 0.3, 1.0]])
    ov[0, 0] = ov[1, 1] = ov[2, 2] = ov[3, 3] = 0.0  # stats.overlap_matrix leaves the diagonal at zero
    for seed in range(20):
        partner = nc.pick_partners(ov, np.random.default_rng(seed))
        assert (partner != np.arange(4)).all()
        assert ov[0, partner[0]] == 0 and ov[1, partner[1]] == 0 and partner[2] == 1
        assert partner[3] == 2  # every other anchor overlaps: the least-overlapping one
    neigh = np.array([[0, 1, 2], [2, 3, 4], [5, 6, 7], [8, 9, 10]])
    prep = nc.prepare(neigh, 0)
    assert np.array_equal(prep["overlap"], overlap_matrix(neigh)) and (prep["partner_overlap"] == 0).all()
    assert prep["keep"].sum() == 3  # anchors 0 and 1 share a point


def test_summarise_gives_the_papers_columns_and_the_sign_tests():
    eq = np.array([2.0, 1.0, 0.1, -1.0, np.nan, 3.0])
    qq, sst = np.ones(6), np.full(6, 10.0)
    keep = np.array([True, True, True, True, True, False])
    ref = np.array([0.5, 0.05, 0.0, 0.0, 0.0, 0.0])
    s = nc.summarise(eq, qq, sst, keep, ref)
    assert s["n"] == 5 and s["help"] == pytest.approx(3 / 5) and s["hurt"] == pytest.approx(4 / 5)
    assert s["dR2_pos_p50"] == pytest.approx(0.1) and s["dR2_neg_p50"] == pytest.approx(-0.3)
    assert s["t_star_p50"] == pytest.approx(1.0)
    assert (s["thin_n"], s["thin_help"], s["thin_hurt"]) == (4, 0.5, 0.75)
    assert s["thin_p_help"] == pytest.approx(binomtest(2, 4, 0.5, alternative="greater").pvalue)
    assert s["thin_p_hurt"] == pytest.approx(binomtest(3, 4, 0.5, alternative="greater").pvalue)
    assert s["thin_real_beats"] == 0.75 and s["thin_p_real_beats"] == pytest.approx(binomtest(3, 4, 0.5).pvalue)
    assert "thin_real_beats" not in nc.summarise(eq, qq, sst, keep)


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_flag_adds_rows_and_leaves_every_existing_value_as_it_was(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_applied", 8)
    out = {}
    for tag, extra in (("plain", []), ("ctl", ["--controls"])):
        rec, arr = tmp_path / f"{tag}.jsonl", tmp_path / f"{tag}.npz"
        normal_scaling.main(["--mode", "smoke", "--record-path", str(rec), "--arrays-out", str(arr), "--threads", "8"] + extra)  # fmt: skip
        out[tag] = (_rows(rec), dict(np.load(arr)))
    (plain, plain_arr), (ctl, ctl_arr) = out["plain"], out["ctl"]
    strip = lambda r: {k: v for k, v in r.items() if k not in ("timestamp", "controls")}
    assert [strip(r) for r in plain] == [strip(r) for r in ctl if r["row"] != "control"]
    assert "controls" not in plain[0] and ctl[0]["controls"]["variants"] == list(nc.VARIANTS)
    assert all(np.array_equal(v, ctl_arr[k], equal_nan=True) for k, v in plain_arr.items())
    assert not any(":ctl:" in k for k in plain_arr)
    rows = [r for r in ctl if r["row"] == "control"]
    assert [r["label"] for r in rows] == [r["label"] for r in plain if r["row"] == "result"]
    for r in rows:
        assert set(r["variants"]) == set(nc.VARIANTS)
        lab = r["label"]
        assert np.allclose(ctl_arr[f"{lab}:ctl:S_model:eq"], ctl_arr[f"{lab}:S_model:eq"], equal_nan=True)
        assert np.allclose(ctl_arr[f"{lab}:ctl:S:qq"], ctl_arr[f"{lab}:S:qq"], equal_nan=True)
        for v in ("shuffle", "rot_normal", "rot_tangent"):
            assert np.allclose(ctl_arr[f"{lab}:ctl:{v}:qq"], ctl_arr[f"{lab}:ctl:S_model:qq"], equal_nan=True)


def test_the_flag_is_off_unless_asked_for():
    cfg = lambda argv: normal_scaling.config_from_args(normal_scaling.build_parser().parse_args(argv))
    assert cfg(["--mode", "smoke"]).controls is False and cfg(["--mode", "smoke", "--controls"]).controls is True
