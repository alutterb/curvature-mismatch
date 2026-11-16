"""experiments/affine_witness.py on a synthetic cloud (spec docs/superpowers/specs/2026-10-20-affine-witness-design.md):
the three-way split, near-duplicates, label masking, the discovery-only instrument, the controls and their stops, the
circle pair, the freeze and the confirmation stage."""

import dataclasses
import json
from typing import Dict

import numpy as np
import pytest

from curvyprobes.experiments import affine_witness as aw


N, D, d = 3000, 24, 4


def synthetic_inputs(seed: int = 0) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((D - d, d, d))
    A = 0.3 * (A + A.transpose(0, 2, 1))
    O, _ = np.linalg.qr(rng.standard_normal((D, D)))
    z = rng.uniform(-1.0, 1.0, (N, d))
    X = np.concatenate([z, 0.5 * np.einsum("jab,na,nb->nj", A, z, z)], axis=1) @ O.T + 2.0 * O[:, -1]
    X += 1e-3 * rng.standard_normal(X.shape)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    mag = z[:, 0] + 0.5 * z[:, 1] ** 2 + 0.1 * rng.standard_normal(N)
    pz = 0.5 * z[:, 2] + 0.4 * z[:, 3] ** 2 + 0.1 * rng.standard_normal(N)
    pz[rng.choice(N, 300, replace=False)] = np.nan
    return {"X": X, "labels": {"mag_r": mag, "photo_z": pz}, "z": z}


CFG = aw.Config(
    d=d,
    max_epochs=2,
    n_anchors=32,
    k_ball=200,
    multiscale_ks=(8, 32, 64, 128, 200),
    min_cal=30,
    min_conf=30,
    n_null_a=400,
    n_null_b=40,
    n_pos=40,
    n_boot=100,
    n_boot_a_sens=50,
)


@pytest.fixture(scope="module")
def inputs() -> Dict[str, object]:
    return synthetic_inputs()


def test_split_is_seeded_disjoint_and_complete(inputs):
    X = np.asarray(inputs["X"])
    s = aw.three_way_split(N, 20261020, X)
    assert (len(s["disc"]), len(s["cal"]), len(s["conf"])) == (1500, 600, 900)
    allr = np.concatenate([s["disc"], s["cal"], s["conf"]])
    assert np.array_equal(np.sort(allr), np.arange(N))
    assert aw.three_way_split(N, 20261020, X)["sha"] == s["sha"]
    assert aw.three_way_split(N, 20261021, X)["sha"] != s["sha"]


def test_near_duplicates_land_in_one_part(inputs):
    X = np.asarray(inputs["X"]).copy()
    X[2999] = X[5] + 1e-9
    s = aw.three_way_split(N, 20261020, X)
    part = {int(i): k for k in ("disc", "cal", "conf") for i in s[k]}
    assert part[5] == part[2999]
    assert s["dup_pairs"] == [[5, 2999]]


def test_masked_labels_hide_confirmation_values_only(inputs):
    labels = inputs["labels"]
    conf = np.arange(100, 200)
    m = aw.masked_labels(labels, conf)
    for k, v in labels.items():
        assert np.isnan(m[k][conf]).all()
        keep = np.setdiff1d(np.arange(N), conf)
        assert np.array_equal(m[k][keep], v[keep], equal_nan=True)
        assert not np.isnan(v[conf[:10]]).all() or k == "photo_z"


def test_prepare_uses_discovery_features_only(tmp_path, inputs):
    X = np.asarray(inputs["X"])
    s = aw.three_way_split(N, CFG.split_seed, X)
    out1, out2 = tmp_path / "a", tmp_path / "b"
    aw.prepare(X, inputs["labels"], CFG, out1, {"test": True})
    X2 = X.copy()
    other = np.concatenate([s["cal"], s["conf"]])
    X2[other] = X2[other][::-1]  # permute non-discovery rows among themselves: the split by row index is unchanged
    aw.prepare(X2, inputs["labels"], CFG, out2, {"test": True})
    a, b = np.load(out1 / "instrument.npz"), np.load(out2 / "instrument.npz")
    for k in ("J", "Hess", "radii", "anchor_idx", "multiscale"):
        assert np.array_equal(a[k], b[k]), k
    assert np.isin(a["anchor_idx"], s["disc"]).all()
    from curvyprobes.geometry.witness_operator import ball_radii

    Xd = X[s["disc"]]
    assert np.allclose(a["radii"], ball_radii(Xd, X[a["anchor_idx"]], 200))
    p = json.loads((out1 / "prepare.json").read_text())
    assert p["holdout_matches_fit"] and set(p["timing_keys"]) >= {"wall_s"}


# ---------------------------------------------------------------- Task 4: probes, scores, controls


@pytest.fixture(scope="module")
def controlled(tmp_path_factory, inputs):
    out = tmp_path_factory.mktemp("wit")
    X = np.asarray(inputs["X"])
    aw.prepare(X, inputs["labels"], CFG, out, {"test": True})
    s = np.load(out / "split.npz")
    rec = aw.controls_stage(X, aw.masked_labels(inputs["labels"], s["conf"]), CFG, out)
    return out, rec


def test_control_a_passes_on_the_synthetic_cloud(controlled):
    _, rec = controlled
    for lab in ("mag_r", "photo_z"):
        ca = rec["control_a"][lab]
        assert ca["ok"], ca
        assert all(r["U"] <= r["tol"] for r in ca["targets"].values())


def test_identities_hold_on_the_cloud(controlled):
    _, rec = controlled
    bad = {lab: [k for k, v in ids.items() if not v["ok"]] for lab, ids in rec["identities"].items()}
    assert all(not v for v in bad.values()), bad


def test_null_test_a_rates_are_not_flagged_on_the_cloud(controlled):
    _, rec = controlled
    assert not rec["control_b"]["flag_a"], rec["control_b"]["test_a"]
    assert set(rec["control_b"]["test_b"]) == {"homoskedastic", "pc1", "fu2"}


def test_scores_on_finite_rows_for_photo_z(controlled, inputs):
    out, rec = controlled
    s = np.load(out / "split.npz")
    pz = np.asarray(inputs["labels"]["photo_z"])
    assert rec["labels"]["photo_z"]["n_A"] == int(np.isfinite(pz[s["disc"]]).sum())
    z = np.load(out / "scores_pre.npz")
    assert np.isfinite(z["photo_z.fU_conf"]).all() and np.isfinite(z["photo_z.fU_cal"]).all()
    assert rec["controls_ok"] is True


def test_positive_control_detects_a_large_floor(controlled, inputs):
    out, _ = controlled
    X = np.asarray(inputs["X"])
    s = np.load(out / "split.npz")
    ctx = aw.control_context(X, aw.masked_labels(inputs["labels"], s["conf"]), CFG, out)
    c = aw.control_c(ctx, CFG, levels=(0.3,))
    lv = c["levels"][0]
    assert lv["eq12_ok"] and lv["efficiency"] > 0 and lv["detect_rate"] >= 0.8


def test_control_c_failure_stops_before_freeze(tmp_path, inputs, monkeypatch):
    X = np.asarray(inputs["X"])
    aw.prepare(X, inputs["labels"], CFG, tmp_path, {"test": True})
    s = np.load(tmp_path / "split.npz")
    monkeypatch.setattr(aw, "control_c", lambda ctx, cfg, levels=None: {"pass": False, "levels": []})
    small = dataclasses.replace(CFG, n_null_a=20, n_null_b=2, n_boot=20)
    with pytest.raises(SystemExit, match="control C"):
        aw.controls_stage(X, aw.masked_labels(inputs["labels"], s["conf"]), small, tmp_path)
    assert json.loads((tmp_path / "controls.json").read_text())["controls_ok"] is False


def test_null_inflation_stops_before_freeze(tmp_path, inputs, monkeypatch):
    X = np.asarray(inputs["X"])
    aw.prepare(X, inputs["labels"], CFG, tmp_path, {"test": True})
    s = np.load(tmp_path / "split.npz")
    real = aw.witness_test

    def always(*args, **kw):
        t = real(*args, **kw)
        return {**t, "L_lo": 1.0, "alpha": 10.0, "se_hc3": 1.0, "ci": (5.0, 15.0)}

    monkeypatch.setattr(aw, "witness_test", always)
    small = dataclasses.replace(CFG, n_null_a=40, n_null_b=2, n_boot=20)
    with pytest.raises(SystemExit, match="control B"):
        aw.controls_stage(X, aw.masked_labels(inputs["labels"], s["conf"]), small, tmp_path)
    assert json.loads((tmp_path / "controls.json").read_text())["controls_ok"] is False


def test_broken_operator_stops_before_freeze(tmp_path, inputs):
    from curvyprobes.geometry.algebra import quad_design

    X = np.asarray(inputs["X"])
    aw.prepare(X, inputs["labels"], CFG, tmp_path, {"test": True})
    s = np.load(tmp_path / "split.npz")
    broken = dataclasses.replace(CFG, design=lambda u: quad_design(u)[:, 1:], n_null_a=20, n_null_b=2, n_boot=20)
    with pytest.raises(SystemExit, match="identity|control A"):
        aw.controls_stage(X, aw.masked_labels(inputs["labels"], s["conf"]), broken, tmp_path)


def test_seed_streams_are_disjoint():
    b = {tuple(aw.rng_b(CFG, c, t, r).standard_normal(4)) for c in range(3) for t in range(2) for r in range(50)}
    c = {tuple(aw.rng_c(CFG, lv, r).standard_normal(4)) for lv in range(4) for r in range(50)}
    assert len(b) == 300 and len(c) == 200 and not (b & c)


def test_circle_pair_end_to_end():
    from curvyprobes.experiments import witness_inference as wi
    from curvyprobes.geometry import witness_operator as wo

    rng = np.random.default_rng(14)
    n = 6000
    t = rng.uniform(0, 2 * np.pi, n)
    a = b = 1 / np.sqrt(5)
    F1 = np.column_stack([np.cos(t), np.sin(t)])
    F2 = np.column_stack([a * np.cos(t), a * np.sin(t), b * np.cos(2 * t), b * np.sin(2 * t)])
    dF1 = np.column_stack([-np.sin(t), np.cos(t)])
    dF2 = np.column_stack([-a * np.sin(t), a * np.cos(t), -2 * b * np.sin(2 * t), 2 * b * np.cos(2 * t)])
    m = np.cos(2 * t)
    disc, conf = np.arange(3000), np.arange(4200, n)
    anchors = rng.choice(disc, 16, replace=False)
    res = {}
    for name, F, dF in (("F1", F1, dF1), ("F2", F2, dF2)):
        Xd = F[disc] - F[disc].mean(0)
        ax = F[anchors] - F[disc].mean(0)
        Q = (dF[anchors] / np.linalg.norm(dF[anchors], axis=1, keepdims=True))[:, :, None]
        r = wo.ball_radii(Xd, ax, 300)
        op = wo.build_operator(Xd, ax, Q, r, np.ones(16, bool))
        B = wo.stacked(wo.apply(op, Xd))
        cs = wo.column_space(B)
        h = wo.stacked(wo.apply(op, (m[disc] - m[disc].mean())[:, None]))[:, 0]
        U = wo.project(cs["Q"], h, h)["U"]
        Xc = F[conf] - F[disc].mean(0)
        f = wo.evaluate(op, U.reshape(16, -1), Xc, wo.membership(Xc, ax, r))
        Phi = np.column_stack([np.ones(len(conf)), F[conf]])
        oracle = np.mean((m[conf] - Phi @ np.linalg.lstsq(Phi, m[conf], rcond=None)[0]) ** 2)
        tol = (
            100
            * np.finfo(float).eps
            * op.cond.max()
            * np.linalg.norm(wo.stacked(wo.apply(op, np.abs(m[disc])[:, None])))
        )
        res[name] = (np.abs(U).max(), tol, wi.witness_test(wi.affine_space(F[conf]), f, m[conf], 0.05, 0.05), oracle)
    U2, tol2, t2, _ = res["F2"]
    assert U2 <= tol2 and t2["L_hat"] < 1e-12
    _, _, t1, o1 = res["F1"]
    assert 0 < t1["L_hat"] <= o1 + 1e-12 and abs(o1 - 0.5) < 0.05


# ---------------------------------------------------------------- Task 5: freeze, confirm, command

SMALL = dataclasses.replace(CFG, n_null_a=20, n_null_b=2, n_pos=5, n_boot=30, n_boot_a_sens=10)
PRE = ("prepare", "controls", "freeze")


def v1_stage(st, X, labels, cfg, out, manifest):
    """aw.stage, except that ``controls`` runs the v1 stage: freeze and confirm still implement the v1 protocol."""
    if st == "controls":
        return aw.controls_stage(X, aw.masked_labels(labels, aw.load_prepared(out)["conf"]), cfg, out)
    return aw.stage(st, X, labels, cfg, out, manifest)


def comparable(path):
    if path.suffix == ".json":
        rec = json.loads(path.read_text())
        return {k: v for k, v in rec.items() if k not in set(rec.get("timing_keys", []))}
    return aw.file_digest(path)  # .npz: array content (the zip container carries write times)


def test_confirm_refuses_without_a_matching_freeze(tmp_path, inputs):
    X = np.asarray(inputs["X"])
    for st in ("prepare", "controls"):
        v1_stage(st, X, inputs["labels"], SMALL, tmp_path, {"test": True})
    with pytest.raises(SystemExit, match="frozen_config"):
        v1_stage("confirm", X, inputs["labels"], SMALL, tmp_path, {"test": True})
    v1_stage("freeze", X, inputs["labels"], SMALL, tmp_path, {"test": True})
    (tmp_path / "frozen_config.sha256").write_text("0" * 64 + "\n")
    with pytest.raises(SystemExit, match="frozen_config"):
        v1_stage("confirm", X, inputs["labels"], SMALL, tmp_path, {"test": True})


def test_confirmation_values_never_reach_pre_confirm_stages(tmp_path, inputs):
    X = np.asarray(inputs["X"])
    s = aw.three_way_split(N, SMALL.split_seed, X)
    other = {k: np.array(v, copy=True) for k, v in inputs["labels"].items()}
    rng = np.random.default_rng(99)
    for v in other.values():
        v[s["conf"]] = rng.standard_normal(len(s["conf"]))
    outs = []
    for i, labs in enumerate((inputs["labels"], other)):
        out = tmp_path / str(i)
        for st in PRE:
            v1_stage(st, X, labs, SMALL, out, {"test": True})
        outs.append(out)
    names = sorted(p.name for p in outs[0].iterdir())
    assert names == sorted(p.name for p in outs[1].iterdir())
    for nm in names:
        assert comparable(outs[0] / nm) == comparable(outs[1] / nm), nm
    assert "timing_keys" not in json.loads((outs[0] / "frozen_config.json").read_text())


def test_full_synthetic_run_writes_every_output(tmp_path, inputs):
    X = np.asarray(inputs["X"])
    for st in PRE + ("confirm",):
        v1_stage(st, X, inputs["labels"], SMALL, tmp_path, {"test": True})
    for f in ("global_results.csv", "anchor_results.csv", "control_results.json", "witness.json", "spectrum.npz"):
        assert (tmp_path / f).exists(), f
    import csv

    rows = list(csv.DictReader((tmp_path / "global_results.csv").open()))
    assert {(r["label"], r["score"]) for r in rows} >= {
        (lab, sc) for lab in ("mag_r", "photo_z") for sc in ("f_U", "f_D", "rbar")
    }
    w = json.loads((tmp_path / "witness.json").read_text())
    for lab in ("mag_r", "photo_z"):
        assert isinstance(w["labels"][lab]["decision_rows"], list)
        assert w["labels"][lab]["test_a"]["primary"]["alpha_lstsq_diff"] < 1e-8
        assert "primary" in w["labels"][lab]["test_b"]
    arows = list(csv.DictReader((tmp_path / "anchor_results.csv").open()))
    assert len(arows) == 2 * CFG.n_anchors


def test_cli_lists_witness():
    from curvyprobes import cli

    assert cli.COMMANDS["witness"] == ("curvyprobes.experiments.affine_witness", "main", "RUNNER", None)
