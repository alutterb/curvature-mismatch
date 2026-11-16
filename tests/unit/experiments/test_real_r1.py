"""The real-r1 command (experiments/real_r1.py) on a small synthetic world: a random smooth sheet on the unit sphere,
its own auto-encoder weights, eight anchors, and two labels held in memory. One label is linear in the embedding plus
noise; the other adds a quadratic in the sheet's latent. The command must stop at a failed gate before any label is
read, and its records must hold what the pre-registration says they hold."""

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from curvyprobes.config import prereg_labels, prereg_stats
from curvyprobes.config.schema import AEConfig
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments import curvature_capacity
from curvyprobes.experiments import real_r1 as rr
from curvyprobes.experiments import real_r1_fit as rf
from curvyprobes.geometry.decoder import decoder_geometry
from curvyprobes.geometry.local_fit import ii_frames
from curvyprobes.models.autoencoder import PlainAutoEncoder
from curvyprobes.models.fit import SphereProjectedDecoder
from curvyprobes.probes.alpha_star import oof_fold_alphas
from curvyprobes.probes.panels import knn_panel, local_r2_panel
from curvyprobes.probes.ridge import global_probe, oof_ridge_predictions
from curvyprobes.storage.records import sha256_file


N, D, DIM, N_ANCHORS = 1500, 12, 3, 8
R1 = rf.R1Config(
    n_splits=2, min_finite=120, bands=((0, 2), (2, 6)), strong=(0, 2), weak=(4, 6), alpha_fixed=1.0, alpha_ols=1e-8,
    gate_principal=(0, 1, 2), gate_n_random=3, gate_n_draws=2, gate_tol_all=10.0, gate_tol_band=10.0, n_twins=3,
)  # fmt: skip
HIDDEN = (16, 16)
SMALL = rr.RunConfig(
    n_anchors=N_ANCHORS, k=200, n_blocks=4, n_boot=50, labels=("lin", "own"), r1=R1,
    ae=dataclasses.replace(AEConfig(), hidden=HIDDEN),
)  # fmt: skip
FOLD_ALPHAS = (1e-3, 1e-2, 1e-3, 1e-3, 1e-2)
TABLE_SCRIPT = Path(__file__).resolve().parents[3] / "curvature-experiment" / "results" / "real-r1" / "make_table.py"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Embeddings on the unit sphere, decoder weights, stored geometry, labels, and the committed references."""
    root = tmp_path_factory.mktemp("real_r1")
    torch.manual_seed(0)
    model = PlainAutoEncoder(in_dim=D, latent_dim=DIM, hidden=HIDDEN, activation=AEConfig().activation)
    torch.save(model.state_dict(), root / "decoder.pt")
    model = model.eval().double()
    rng = np.random.default_rng(0)
    z = rng.standard_normal((N, DIM))
    with torch.no_grad():
        X = model.decode(torch.as_tensor(z)).numpy()
    X = X + 0.01 * rng.standard_normal(X.shape)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    np.savez(root / "embeddings.npz", X=X)
    anchors = anchor_indices(N, prereg_stats.SPLIT_SEED, prereg_stats.HOLDOUT_FRACTION, N_ANCHORS, prereg_stats.ANCHOR_DRAW_SEED)["anchor_idx"]
    np.savez(root / "anchors.npz", anchor_idx=anchors)
    np.savez(root / "anchors_other.npz", anchor_idx=anchors[::-1])
    with torch.no_grad():
        za = model.encode(torch.as_tensor(X[anchors]))
    geo = decoder_geometry(SphereProjectedDecoder(model).eval(), za, forward_mode=True)
    np.savez(root / "geometry.npz", J=geo["J"], Hess=geo["Hess"], image=geo["image"], anchor_idx=anchors)
    np.savez(root / "geometry_other.npz", J=geo["J"], Hess=geo["Hess"], image=geo["image"], anchor_idx=anchors[::-1])
    s = ii_frames(geo["J"], geo["Hess"], geo["image"], radial=True, traceless=False)["s"]
    np.savez(root / "spectra.npz", s_insphere=s.astype(np.float32))
    np.savez(root / "spectra_wrong.npz", s_insphere=(1.5 * s).astype(np.float32))

    linear = rf.standardise(X @ rng.standard_normal(D))
    own = rf.standardise(linear + 0.6 * rf.standardise(0.5 * np.einsum("ni,ij,nj->n", z, np.diag([1.0, -1.0, 0.5]), z)))
    labels = {"lin": linear + 0.6 * rng.standard_normal(N), "own": own + 0.6 * rng.standard_normal(N)}
    labels["own"][rng.permutation(N)[:60]] = np.nan
    rows = [{"row": "environment", "n": N, "in_dim": D}]
    for name, y in labels.items():
        fin = np.isfinite(y)
        p = rf.oof_probe(X[fin], y[fin, None], [FOLD_ALPHAS], R1)[0, :, 0]
        rows.append({"row": "result", "label": name, "alpha_star": 1e-3, "fold_alphas": list(FOLD_ALPHAS), "oof_r2": rf.r2(y[fin], p)})
    (root / "alpha.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "alpha_lin_only.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:2]))
    shifted = [*rows[:2], {**rows[2], "oof_r2": rows[2]["oof_r2"] + 1e-3}]
    (root / "alpha_own_shifted.jsonl").write_text("".join(json.dumps(r) + "\n" for r in shifted))
    rows[0] = {"row": "environment", "n": N + 1, "in_dim": D}
    (root / "alpha_other.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root, X, labels


def _args(root, out, *extra, spectra="spectra.npz", alpha="alpha.jsonl", anchors="anchors.npz", geometry=None, labels="lin,own", stage="all"):
    source = ["--geometry", str(root / geometry)] if geometry else ["--decoder-weights", str(root / "decoder.pt")]
    argv = ["--encoder", "toy", "--d", str(DIM), "--embeddings", str(root / "embeddings.npz"), *source, "--out", str(out),
            "--threads", "2", "--spectra", str(root / spectra), "--alpha-table", str(root / alpha),
            "--anchor-reference", str(root / anchors), "--labels", labels, "--stage", stage, *extra]  # fmt: skip
    return rr.build_parser().parse_args(argv)


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture(scope="module")
def full_run(world, tmp_path_factory):
    root, _, labels = world
    out = tmp_path_factory.mktemp("full")
    return out, _rows(rr.run(_args(root, out), SMALL, labels))


def test_the_run_writes_the_gate_then_each_label_with_its_marks(world, full_run):
    out, rows = full_run
    assert [r["row"] for r in rows] == ["environment", "gate", "mark"] + (["label"] + ["mark"] * 6) * 2 + ["done"]
    env = rows[0]
    assert env["encoder"] == "toy" and env["n"] == N and env["in_dim"] == D and env["threads"] == 2
    assert env["decoder"] == "weights" and len(env["decoder_sha256"]) == 64 and env["gate_median"] < 1e-6
    assert env["constants"]["split_seed"] == 20261201 and env["constants"]["twin_seed"] == 20261204
    assert env["views"] == ["1-2", "3-6", "strong", "weak", "all"] and env["labels"] == ["lin", "own"]
    assert env["stage"] == "all" and env["n_blocks"] == 4
    assert [m["id"] for m in rows if m["row"] == "mark"] == ["G"] + [
        f"{k}:{name}" for name in ("lin", "own") for k in ("P1", "F3", "P2", "F4", "O1", "O2")
    ]
    gate = rows[1]
    assert gate["checks"]["noise_free_max_gap"] < 1e-5 and rows[2]["result"] == "held"
    assert len(gate["probe_gap_vs_paper_path"]) == 2 and max(gate["probe_gap_vs_paper_path"]) < 1e-6
    z = np.load(out / "real_r1_toy_d3.npz")
    assert z["gate_HH"].shape == (2, 2, N_ANCHORS, 5) and z["gate_N"].shape == (3, 2, 2, N_ANCHORS, 5)
    assert z["lin_HH"].shape == (N_ANCHORS, 5, 5) and z["lin_N"].shape == (2, N_ANCHORS, 5, 5)
    assert z["own_pattern_N"].shape == (2, 5, 6) and z["boot_counts"].shape == (50, N_ANCHORS)
    assert np.array_equal(z["positions"], np.arange(N_ANCHORS))


def test_each_label_row_holds_the_probe_checks_and_a_twin_at_the_labels_r2(full_run):
    _, rows = full_run
    for row in (r for r in rows if r["row"] == "label"):
        assert max(row["probe_gap_vs_paper_path"]) < 1e-6
        assert row["oof_r2_tuned"] == pytest.approx(row["oof_r2_committed"], abs=1e-9)
        np.testing.assert_allclose(row["twin_oof_r2_tuned"], row["oof_r2_tuned"], atol=1e-6)
        assert row["n_anchors_entered"] == N_ANCHORS and len(row["twin_noise_sd_over_label_sd"]) == 3
        assert set(row["penalties"]) == {"fixed", "tuned"}
        tuned = row["penalties"]["tuned"]
        assert tuned["linear_part"]["capture"]["value"][-1] == pytest.approx(1.0, abs=0.05)  # s is its own tuned fit
    assert [r["n_finite"] for r in rows if r["row"] == "label"] == [N, N - 60]


def test_each_targets_local_r2_is_the_reliability_panels_at_both_penalties(world, full_run):
    """Every target's stored local R^2 is ``local_r2_panel`` of the paper's own out-of-fold probe of that target, at
    the fixed penalty and at the tuned fold penalties. The targets are built here, not from the run's columns: the
    label; its linear part, the label's tuned ridge fit; and each twin, the linear part plus the run's seeded noise at
    the label row's recorded level."""
    _, X, labels = world
    out, rows = full_run
    z = np.load(out / "real_r1_toy_d3.npz")
    neigh = knn_panel(X, z["anchor_idx"], SMALL.k)["indices"]
    for row in (r for r in rows if r["row"] == "label"):
        name, y = row["label"], labels[row["label"]]
        assert z[f"{name}_local_r2"].shape == (2, 2 + R1.n_twins, N_ANCHORS)
        assert z[f"{name}_local_lv"].shape == (2 + R1.n_twins, N_ANCHORS)
        assert np.isfinite(z[f"{name}_local_r2"]).all()
        fin = np.isfinite(y)
        coef, intercept = global_probe(X, y, row["alpha_star"])
        s = X[fin] @ coef + intercept
        seeds = [(R1.twin_seed, SMALL.labels.index(name), j) for j in range(R1.n_twins)]
        noise = rf.noise_columns(int(fin.sum()), seeds)
        sds = np.asarray(row["twin_noise_sd_over_label_sd"]) * y[fin].std()
        targets = [y[fin], s, *(s + sd * noise[:, j] for j, sd in enumerate(sds))]
        for t, target in enumerate(targets):
            paper = [oof_ridge_predictions(X[fin], target, R1.alpha_fixed, R1.n_folds, R1.fold_seed)]
            paper.append(oof_fold_alphas(X[fin], target, FOLD_ALPHAS, R1.n_folds, R1.fold_seed))
            y_t = np.full(N, np.nan)
            y_t[fin] = target
            for a, p in enumerate(paper):
                y_hat = np.full(N, np.nan)
                y_hat[fin] = p
                panel = local_r2_panel(y_t, y_hat, neigh, prereg_stats.MIN_FINITE_NEIGHBOURS)
                np.testing.assert_allclose(z[f"{name}_local_r2"][a, t], panel["r2"], rtol=0, atol=1e-6)
                np.testing.assert_allclose(z[f"{name}_local_lv"][t], panel["local_label_variance"], rtol=1e-6)
        assert not np.allclose(z[f"{name}_local_r2"][1, 2], z[f"{name}_local_r2"][1, 0])  # a twin is not the label


def test_the_same_seeds_give_the_same_numbers(world, full_run, tmp_path):
    root, _, labels = world
    out, first = full_run
    second = _rows(rr.run(_args(root, tmp_path), SMALL, labels))
    drop = lambda r: {k: v for k, v in r.items() if k not in ("wall_s", "timestamp")}
    assert [drop(r) for r in first[1:]] == [drop(r) for r in second[1:]]
    a, b = np.load(out / "real_r1_toy_d3.npz"), np.load(tmp_path / "real_r1_toy_d3.npz")
    assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in a.files)


def test_a_failed_gate_stops_before_any_label_is_read(world, tmp_path, monkeypatch):
    root, _, _ = world
    monkeypatch.setattr(rr, "load_labels", lambda *a, **k: pytest.fail("the label table was opened"))
    strict = dataclasses.replace(SMALL, r1=dataclasses.replace(R1, gate_tol_all=0.0))
    with pytest.raises(SystemExit, match="the gate failed: no real label was read"):
        rr.run(_args(root, tmp_path, "--label-table", str(root / "no_such_table.parquet"), "--commit", "abc1234"), strict)
    rows = _rows(tmp_path / "real_r1_toy_d3.jsonl")
    assert [r["row"] for r in rows] == ["environment", "gate", "mark"] and rows[2]["result"] == "failed"
    assert not any(k.startswith(("lin_", "own_")) for k in np.load(tmp_path / "real_r1_toy_d3.npz").files)


def test_wrong_spectra_stop_the_run_before_the_gate(world, tmp_path):
    root, _, labels = world
    with pytest.raises(SystemExit, match="decoder gate failed"):
        rr.run(_args(root, tmp_path, spectra="spectra_wrong.npz"), SMALL, labels)
    assert not (tmp_path / "real_r1_toy_d3.jsonl").exists()


def test_an_alpha_table_made_on_other_embeddings_stops_the_run(world, tmp_path):
    root, _, labels = world
    with pytest.raises(SystemExit, match="selected on embeddings of shape"):
        rr.run(_args(root, tmp_path, alpha="alpha_other.jsonl"), SMALL, labels)


def test_stage_all_without_labels_or_a_table_is_refused(world, tmp_path):
    with pytest.raises(SystemExit, match="needs --label-table"):
        rr.run(_args(world[0], tmp_path), SMALL)


def test_the_gate_stage_reads_no_label_and_a_subset_reproduces_the_full_runs_sums(world, full_run, tmp_path, monkeypatch):
    root, _, _ = world
    monkeypatch.setattr(rr, "load_labels", lambda *a, **k: pytest.fail("the label table was opened"))
    rows = _rows(rr.run(_args(root, tmp_path, "--anchors", "0:6", stage="gate"), SMALL))
    assert [r["row"] for r in rows] == ["environment", "gate", "mark", "done"] and rows[0]["positions"] == "0:6"
    sub, full = np.load(tmp_path / "real_r1_toy_d3_gate.npz"), np.load(full_run[0] / "real_r1_toy_d3.npz")
    for k in ("gate_HH", "gate_N", "gate_KK"):
        np.testing.assert_array_equal(sub[k], full[k][..., :6, :])


def test_stored_geometry_gives_the_same_gate_as_decoder_weights(world, full_run, tmp_path):
    root, _, _ = world
    rr.run(_args(root, tmp_path, geometry="geometry.npz", stage="gate"), SMALL)
    stored, weights = np.load(tmp_path / "real_r1_toy_d3_gate.npz"), np.load(full_run[0] / "real_r1_toy_d3.npz")
    np.testing.assert_allclose(stored["gate_N"], weights["gate_N"], rtol=1e-4, atol=1e-7)
    env = _rows(tmp_path / "real_r1_toy_d3_gate.jsonl")[0]
    assert len(env["geometry_sha256"]) == 64 and "decoder" not in env


def test_an_existing_record_is_not_overwritten(world, full_run):
    root, _, labels = world
    with pytest.raises(SystemExit, match="refusing to write over"):
        rr.run(_args(root, full_run[0]), SMALL, labels)


def test_load_labels_joins_by_the_papers_column_map_and_refuses_another_table(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 4))
    frame = pd.DataFrame({raw: rng.standard_normal(50) for raw in prereg_labels.LABEL_COLUMN_MAP.values()})
    frame.loc[3, prereg_labels.LABEL_COLUMN_MAP["photo_z"]] = prereg_labels.SENTINEL_VALUES[0]
    path = tmp_path / "labels.parquet"
    frame.to_parquet(path)
    with pytest.raises(SystemExit, match="is not the paper's"):
        rr.load_labels(str(path), ("mag_r", "photo_z"), X)
    monkeypatch.setattr(curvature_capacity, "LABEL_TABLE_SHA", sha256_file(path))
    got = rr.load_labels(str(path), ("mag_r", "photo_z"), X)
    np.testing.assert_array_equal(got["mag_r"], frame[prereg_labels.LABEL_COLUMN_MAP["mag_r"]].to_numpy())
    assert np.isnan(got["photo_z"][3]) and np.isfinite(got["photo_z"]).sum() == 49
    with pytest.raises(RuntimeError, match="rows, expected"):
        rr.load_labels(str(path), ("mag_r",), X[:40])


def test_a_label_run_alone_draws_the_twins_of_the_full_run(world, full_run, tmp_path):
    root, _, labels = world
    alone = _rows(rr.run(_args(root, tmp_path, labels="own"), SMALL, labels))
    drop = lambda r: {k: v for k, v in r.items() if k not in ("wall_s", "timestamp")}
    mine = next(r for r in alone if r["row"] == "label")
    full = next(r for r in full_run[1] if r["row"] == "label" and r["label"] == "own")
    assert mine["twin_seed_index"] == 1 and drop(mine) == drop(full)


def test_a_label_outside_the_preregistered_list_is_refused(world, tmp_path):
    with pytest.raises(SystemExit, match="not in the pre-registered list"):
        rr.run(_args(world[0], tmp_path, labels="lin,other"), SMALL, world[2])


def test_labels_are_never_read_on_a_subset_of_anchors(world, tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "load_labels", lambda *a, **k: pytest.fail("the label table was opened"))
    with pytest.raises(SystemExit, match="use --stage gate with --anchors"):
        rr.run(_args(world[0], tmp_path, "--anchors", "0:4", "--label-table", "x.parquet", "--commit", "abc1234"), SMALL)
    assert not list(tmp_path.iterdir())


def test_a_run_that_reads_labels_needs_its_commit(world, tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "git_rev_parse", lambda repo: None)
    monkeypatch.setattr(rr, "load_labels", lambda *a, **k: pytest.fail("the label table was opened"))
    with pytest.raises(SystemExit, match="records its commit and the pre-registration"):
        rr.run(_args(world[0], tmp_path, "--label-table", "x.parquet"), SMALL)
    assert not list(tmp_path.iterdir())


def test_a_stop_at_a_later_label_keeps_the_sums_so_far(world, tmp_path):
    root, _, labels = world
    with pytest.raises(SystemExit, match="own: out-of-fold R.2 .* is not the committed"):
        rr.run(_args(root, tmp_path, alpha="alpha_own_shifted.jsonl"), SMALL, labels)
    rows = _rows(tmp_path / "real_r1_toy_d3.jsonl")
    assert [r["row"] for r in rows] == ["environment", "gate", "mark", "label"] + ["mark"] * 6
    files = np.load(tmp_path / "real_r1_toy_d3.npz").files
    assert "gate_HH" in files and "lin_HH" in files and not any(k.startswith("own_") for k in files)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"alpha": "alpha_lin_only.jsonl"}, "no alpha\\* for"),
        ({"anchors": "anchors_other.npz"}, "differs from the committed anchors"),
        ({"geometry": "geometry_other.npz"}, "stored geometry's anchors differ"),
    ],
    ids=["label missing from the alpha table", "another anchor draw", "geometry of other anchors"],
)
def test_inputs_that_are_not_the_committed_ones_stop_the_run(world, tmp_path, kwargs, message):
    with pytest.raises(SystemExit, match=message):
        rr.run(_args(world[0], tmp_path, **kwargs), SMALL, world[2])
    assert not (tmp_path / "real_r1_toy_d3.jsonl").exists()


def test_a_probe_off_the_papers_path_stops_the_run_before_any_label(world, tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "PROBE_GAP_MAX", -1.0)
    monkeypatch.setattr(rr, "load_labels", lambda *a, **k: pytest.fail("the label table was opened"))
    with pytest.raises(SystemExit, match="differs from the paper's code path on a label-free target"):
        rr.run(_args(world[0], tmp_path, "--label-table", "x.parquet", "--commit", "abc1234"), SMALL)
    assert [r["row"] for r in _rows(tmp_path / "real_r1_toy_d3.jsonl")] == ["environment", "gate", "mark"]


def test_a_label_whose_probe_is_off_the_papers_path_stops_at_that_label(world, tmp_path, monkeypatch):
    real, calls = rr.paper_gaps, []

    def gaps(*args, **kwargs):  # the gate's label-free check passes; the first label's check reports a difference
        calls.append(1)
        return real(*args, **kwargs) if len(calls) == 1 else [1.0, 1.0]

    monkeypatch.setattr(rr, "paper_gaps", gaps)
    with pytest.raises(SystemExit, match="lin: predictions differ from the paper's code path"):
        rr.run(_args(world[0], tmp_path), SMALL, world[2])
    assert [r["row"] for r in _rows(tmp_path / "real_r1_toy_d3.jsonl")] == ["environment", "gate", "mark"]


def test_the_default_sizes_are_the_preregistered_ones():
    cfg = rr.RunConfig()
    assert (cfg.n_anchors, cfg.k, cfg.n_blocks, cfg.n_boot) == (512, 2048, 32, 2000)
    assert cfg.labels == ("mag_r", "photo_z", "smooth_fraction", "stellar_mass") and rr.BOOT_SEED == 20261125
    assert (rr.PROBE_GAP_MAX, rr.R2_GAP_MAX) == (1e-6, 1e-4)
    minimal = ["--encoder", "e", "--embeddings", "x", "--geometry", "g", "--out", "o"]
    assert rr.build_parser().parse_args([*minimal, "--stage", "gate"]).labels is None  # None: the domain's whole list
    with pytest.raises(SystemExit):  # the stage is never a silent default: the label-reading run is asked for by name
        rr.build_parser().parse_args(minimal)


def test_the_table_is_written_from_the_records_alone(full_run, tmp_path):
    out, rows = full_run
    target = tmp_path / "TABLE.md"
    subprocess.run([sys.executable, str(TABLE_SCRIPT), str(out), str(target)], check=True, capture_output=True)
    text = target.read_text()
    assert "## `real_r1_toy_d3.jsonl`" in text and "### lin" in text and "### own" in text and "### The gate" in text
    for m in (r for r in rows if r["row"] == "mark"):
        assert f"| {m['id']} |" in text and f"**{m['result']}**" in text
    own = next(r for r in rows if r["row"] == "label" and r["label"] == "own")
    for pen in ("fixed", "tuned"):
        cap, diff = own["penalties"][pen]["label"]["capture"], own["penalties"][pen]["label_minus_twin"]
        assert f"| all | {cap['value'][-1]:.3f} [{cap['lo'][-1]:.3f}, {cap['hi'][-1]:.3f}] |" in text
        assert f"{diff['value'][-1]:.3f} [{diff['lo'][-1]:.3f}, {diff['hi'][-1]:.3f}]" in text
    assert "Curvature energy per pattern" in text
    again = tmp_path / "again.md"
    subprocess.run([sys.executable, str(TABLE_SCRIPT), str(out), str(again)], check=True, capture_output=True)
    assert again.read_text() == text


def test_the_command_is_registered():
    from curvyprobes import cli

    assert cli.COMMANDS["real-r1"] == ("curvyprobes.experiments.real_r1", "main", "RUNNER", None)
