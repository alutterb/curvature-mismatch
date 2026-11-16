"""The planted-k command (experiments/planted_k.py): the decoder gate, the anchor check, and the whole run on a small
synthetic world (a random smooth sheet on the unit sphere, its own auto-encoder weights, eight anchors)."""

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from curvyprobes.config import prereg_stats
from curvyprobes.config.schema import AEConfig
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments import planted_k as pk
from curvyprobes.experiments.planted_k1 import K1Config
from curvyprobes.experiments.planted_k2 import K2Config
from curvyprobes.geometry.decoder import decoder_geometry
from curvyprobes.geometry.local_fit import ii_frames
from curvyprobes.models.autoencoder import PlainAutoEncoder
from curvyprobes.models.fit import SphereProjectedDecoder


N, D, DIM, N_ANCHORS = 1500, 12, 3, 8
SMALL = pk.PlantedConfig(
    n_anchors=N_ANCHORS, k=120, n_blocks=4, n_boot=50,
    k1=K1Config(strong=(0, 2), weak=(4, 6), bands=((0, 2), (2, 6)), n_tenth=1),
    k2=K2Config(n_draws=2, min_side=30),
    ae=dataclasses.replace(AEConfig(), hidden=(16, 16)),
)  # fmt: skip
TABLE_SCRIPT = Path(__file__).resolve().parents[3] / "curvature-experiment" / "results" / "planted-k" / "make_table.py"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Embeddings on the unit sphere, decoder weights, and the four committed references the command reads."""
    root = tmp_path_factory.mktemp("planted")
    torch.manual_seed(0)
    model = PlainAutoEncoder(in_dim=D, latent_dim=DIM, hidden=SMALL.ae.hidden, activation=SMALL.ae.activation)
    torch.save(model.state_dict(), root / "decoder.pt")
    model = model.eval().double()
    rng = np.random.default_rng(0)
    with torch.no_grad():
        X = model.decode(torch.as_tensor(rng.standard_normal((N, DIM)))).numpy()
    X = X + 0.01 * rng.standard_normal(X.shape)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    np.savez(root / "embeddings.npz", X=X)
    anchors = anchor_indices(N, prereg_stats.SPLIT_SEED, prereg_stats.HOLDOUT_FRACTION, N_ANCHORS, prereg_stats.ANCHOR_DRAW_SEED)["anchor_idx"]
    np.savez(root / "anchors.npz", anchor_idx=anchors)
    with torch.no_grad():
        z = model.encode(torch.as_tensor(X[anchors]))
    geo = decoder_geometry(SphereProjectedDecoder(model).eval(), z, forward_mode=True)
    s = ii_frames(geo["J"], geo["Hess"], geo["image"], radial=True, traceless=False)["s"]
    np.savez(root / "spectra.npz", s_insphere=s.astype(np.float32))
    np.savez(root / "spectra_wrong.npz", s_insphere=(1.5 * s).astype(np.float32))
    (root / "alpha.jsonl").write_text("".join(json.dumps({"row": "result", "label": l, "alpha_star": 10.0**-0.5}) + "\n" for l in "ab"))
    (root / "alpha_two.jsonl").write_text("".join(json.dumps({"row": "result", "label": l, "alpha_star": a}) + "\n" for l, a in (("a", 0.1), ("b", 10.0**-0.5))))
    (root / "noise.jsonl").write_text(
        "".join(json.dumps({"row": "denoise", "floor": {"sigma_share_sst_p50": v}}) + "\n" for v in (0.40, 0.44, 0.46, 0.60))
    )
    return root


def _args(world, out, *extra, spectra="spectra.npz", anchors="anchors.npz", alpha="alpha.jsonl"):
    argv = ["--encoder", "toy", "--d", str(DIM), "--embeddings", str(world / "embeddings.npz"), "--decoder-weights", str(world / "decoder.pt"),
            "--out", str(out), "--threads", "2", "--spectra", str(world / spectra), "--alpha-table", str(world / alpha),
            "--noise-record", str(world / "noise.jsonl"), "--anchor-reference", str(world / anchors), *extra]  # fmt: skip
    return pk.build_parser().parse_args(argv)


def _rows(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def _table(records, target):
    """TABLE.md as make_table.py writes it from a records directory."""
    subprocess.run([sys.executable, str(TABLE_SCRIPT), str(records), str(target)], check=True, capture_output=True)
    return target.read_text()


def _cells(text, heading):
    """The Markdown table right under a heading of the written table, one dict per row from column name to cell."""
    lines = text.split(f"{heading}\n\n", 1)[1].split("\n\n", 1)[0].splitlines()
    head, _, *body = ([c.strip() for c in l.strip().strip("|").split("|")] for l in lines)
    return [dict(zip(head, r)) for r in body]


def _stat(x, key):
    return f"{x[key]:.3f} [{x['interval'][0]:.3f}, {x['interval'][1]:.3f}]"


@pytest.fixture(scope="module")
def full_run(world, tmp_path_factory):
    out = tmp_path_factory.mktemp("full")
    return out, _rows(pk.run(_args(world, out), SMALL))


def test_the_run_writes_an_environment_row_a_row_per_stage_the_marks_and_the_arrays(world, full_run):
    out, rows = full_run
    assert [r["row"] for r in rows] == ["environment", "k1"] + ["mark"] * 7 + ["k2"] + ["mark"] * 8 + ["done"]
    env = rows[0]
    assert env["encoder"] == "toy" and env["n"] == N and env["in_dim"] == D and env["threads"] == 2
    assert env["decoder"] == "weights" and len(env["decoder_sha256"]) == 64 and len(env["embeddings_sha256"]) == 64
    assert env["gate_median"] < 1e-6 and env["alpha_stars"] == [pytest.approx(10.0**-0.5)]
    assert env["noise_target"] == pytest.approx(0.45)  # the median of the four labels
    assert env["k1"]["fold_seed"] == 20261121 and env["k2"]["label_seed"] == 20261122
    assert env["n_blocks"] == 4 and env["repo_tracked_changes"] in (True, False)
    assert all(p["num_threads"] <= 2 for p in env["threadpools"] if p["user_api"] == "blas")
    assert [m["id"] for m in rows if m["row"] == "mark"] == [
        "K1-P1", "K1-P2", "K1-P3", "K1-P4", "K1-P5", "K1-P6", "F1", "K2-P1", "K2-P2", "K2-P3", "K2-P4", "K2-N2", "K2-N1", "F2", "K2-N3"]  # fmt: skip
    k1 = np.load(out / "planted_k_toy_d3_k1.npz")
    assert k1["gain"].shape == (N_ANCHORS, 2, 6) and k1["best"].shape == (N_ANCHORS, 2)
    assert np.array_equal(k1["positions"], np.arange(N_ANCHORS))
    k2 = np.load(out / "planted_k_toy_d3_k2.npz")
    assert k2["den"].shape == (N_ANCHORS, 2, 6) and k2["num_global"].shape == (N_ANCHORS, 2, 3, 12)
    assert k2["num_local"].shape == (N_ANCHORS, 2, 11, 12)
    control = [r for r in rows if r["row"] == "k2"][0]["shares"]["clean"]["full"]["linear"]
    assert control["global_ols"]["mean"] == pytest.approx(1.0, abs=5e-3)  # a linear label is read whole near least squares


def test_the_same_seeds_give_the_same_numbers(world, full_run, tmp_path):
    _, first = full_run
    second = _rows(pk.run(_args(world, tmp_path), SMALL))
    for a, b in zip(first, second):
        if a["row"] in ("k1", "k2"):
            drop = lambda r: {k: v for k, v in r.items() if k not in ("wall_s", "timestamp")}
            assert drop(a) == drop(b)
        if a["row"] == "mark":
            assert a == b


def test_a_subset_of_anchors_reproduces_the_full_run_at_those_anchors(world, full_run, tmp_path):
    out, _ = full_run
    pk.run(_args(world, tmp_path, "--anchors", "2:5", "--stage", "k1"), SMALL)
    sub, full = np.load(tmp_path / "planted_k_toy_d3_k1.npz"), np.load(out / "planted_k_toy_d3_k1.npz")
    assert [r["row"] for r in _rows(tmp_path / "planted_k_toy_d3_k1.jsonl")] == ["environment", "k1"] + ["mark"] * 7 + ["done"]
    assert np.array_equal(sub["positions"], [2, 3, 4]) and np.array_equal(sub["anchor_idx"], full["anchor_idx"][2:5])
    for k in ("gain", "gain_eval", "best", "worst"):
        assert np.allclose(sub[k], full[k][2:5], atol=1e-6), k


def test_a_k2_only_run_writes_its_own_record_and_a_failed_control_keeps_the_other_marks_out_of_the_log(world, tmp_path, capsys):
    rows = _rows(pk.run(_args(world, tmp_path, "--stage", "k2"), SMALL))
    assert [r["row"] for r in rows] == ["environment", "k2"] + ["mark"] * 8 + ["done"]
    assert (tmp_path / "planted_k_toy_d3_k2.jsonl").exists() and (tmp_path / "planted_k_toy_d3_k2.npz").exists()
    assert not (tmp_path / "planted_k_toy_d3_k1.npz").exists()
    control = [m for m in rows if m.get("id") == "K2-P1"][0]
    assert control["result"] == "failed"  # this random sheet is not the galaxies: the control reads 0.76
    log = capsys.readouterr().out
    assert "K2-P1: failed" in log and "not to be read until the cause is found" in log
    assert "K2-P3" not in log and "F2" not in log  # in the record, not in the log


def test_without_weights_the_decoder_is_refit_by_the_production_call_and_saved(world, tmp_path):
    X = np.load(world / "embeddings.npz")["X"]
    cfg = dataclasses.replace(SMALL, ae=dataclasses.replace(SMALL.ae, max_epochs=2))
    args = pk.build_parser().parse_args(["--encoder", "toy", "--d", str(DIM), "--embeddings", "x.npz", "--out", "o",
                                         "--save-decoder", str(tmp_path / "refit.pt")])  # fmt: skip
    model, source = pk.load_decoder(args, X, cfg)
    assert source["decoder"] == "refit" and 0.0 < source["var_explained"] <= 1.0 and source["wallclock_fit_s"] > 0
    assert source["decoder_sha256"] == pk.sha256_file(tmp_path / "refit.pt")
    assert next(model.parameters()).dtype == torch.float64 and not model.training
    args.decoder_weights = str(tmp_path / "refit.pt")
    loaded, loaded_source = pk.load_decoder(args, X, cfg)
    assert loaded_source["decoder"] == "weights" and loaded_source["decoder_sha256"] == source["decoder_sha256"]
    z = torch.as_tensor(X[:5])
    with torch.no_grad():
        assert torch.allclose(model.encode(z), loaded.encode(z), atol=1e-6)  # the saved weights are the refit's


def test_the_table_has_the_shares_ratios_and_marks_of_every_alpha_star(world, tmp_path):
    rows = _rows(pk.run(_args(world, tmp_path / "records", "--stage", "k2", alpha="alpha_two.jsonl"), SMALL))
    k2, stars = [r for r in rows if r["row"] == "k2"][0], ("0.1", "0.316")
    assert rows[0]["alpha_stars"] == [0.1, pytest.approx(10.0**-0.5)]
    text = _table(tmp_path / "records", tmp_path / "TABLE.md")
    for title, version, against in (("noise-free", "clean", "local at 0.01"), ("with label noise at the real level", "noisy", "local at its selected penalty")):
        for name, scoring in (("full patch", "full"), ("the anchor's own side", "side")):
            got = {r["kind"]: r for r in _cells(text, f"### {title}, scored on {name}")}
            for star in stars:
                for kind in ("even", "flip", "linear"):
                    assert got[kind][f"global, alpha* = {star}"] == _stat(k2["shares"][version][scoring][kind][f"global_star_{star}"], "mean")
                    assert got[kind][f"R at alpha* = {star}, against {against}"] == _stat(k2["ratios"][star][version][scoring][kind], "value")
    draws = _cells(text, "### per draw, scored on the anchor's own side")
    assert sorted({(r["labels"], r["alpha*"]) for r in draws}) == [(v, a) for v in ("clean", "noisy") for a in stars]
    marks = {r["id"] for r in _cells(text, "## toy: pre-registered statements")}
    assert marks == {f"{m}@{a}" for m in ("K2-P1", "K2-P2", "K2-P3", "K2-P4", "K2-N1", "K2-N2", "F2") for a in stars} | {"K2-N3"}


def test_the_table_of_a_refit_whose_weights_were_not_saved_says_so(full_run, tmp_path):
    _, rows = full_run
    env = {k: v for k, v in rows[0].items() if k != "decoder_sha256"} | {"decoder": "refit"}
    (tmp_path / "planted_k_toy_d3.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [env, *rows[1:]]))
    run = _cells(_table(tmp_path, tmp_path / "TABLE.md"), "## toy: the run")
    assert run[0]["decoder"] == "refit (weights not saved)"


def test_a_decoder_whose_spectra_differ_from_the_committed_ones_stops_the_run(world, tmp_path):
    with pytest.raises(SystemExit, match="decoder gate failed"):
        pk.run(_args(world, tmp_path, spectra="spectra_wrong.npz"), SMALL)
    assert not (tmp_path / "planted_k_toy_d3.jsonl").exists()


def test_the_gate_passes_identical_spectra_and_reports_the_difference():
    s = np.linspace(1.0, 0.01, 60).reshape(3, 20)
    assert pk.decoder_gate(s, s) == {"gate_median": 0.0, "gate_p95": 0.0}
    got = pk.decoder_gate(s * (1 + 5e-4), s)
    assert got["gate_median"] == pytest.approx(5e-4)
    with pytest.raises(SystemExit, match="decoder gate failed"):
        pk.decoder_gate(s * (1 + 2e-3), s)  # median above 1e-3
    bad = s.copy()
    bad[0, :4] *= 1.05  # under the median limit, over the 95th percentile limit
    with pytest.raises(SystemExit, match="95th percentile"):
        pk.decoder_gate(bad, s)


def test_an_anchor_draw_that_differs_from_the_committed_anchors_stops_the_run(world, tmp_path):
    np.savez(tmp_path / "other.npz", anchor_idx=np.arange(N_ANCHORS))
    with pytest.raises(SystemExit, match="anchor draw differs"):
        pk.run(_args(world, tmp_path / "out", anchors=str(tmp_path / "other.npz")), SMALL)


def test_an_existing_record_is_not_appended_to(world, full_run):
    out, _ = full_run
    with pytest.raises(SystemExit, match="refusing to write over"):
        pk.run(_args(world, out), SMALL)
    with pytest.raises(SystemExit, match="planted_k_toy_d3_k1.npz"):  # a one-stage run would replace the arrays
        pk.run(_args(world, out, "--stage", "k1"), SMALL)


def test_positions_alpha_stars_and_the_noise_target_are_read_as_stated(tmp_path):
    assert pk.parse_positions(None, 5).tolist() == [0, 1, 2, 3, 4]
    assert pk.parse_positions("1:3", 5).tolist() == [1, 2] and pk.parse_positions(":2", 5).tolist() == [0, 1]
    assert pk.parse_positions("4,0", 5).tolist() == [4, 0]
    table = tmp_path / "alpha.jsonl"
    table.write_text("".join(json.dumps(r) + "\n" for r in (
        {"row": "environment"}, {"row": "result", "alpha_star": 0.316}, {"row": "result", "alpha_star": 0.1}, {"row": "result", "alpha_star": 0.316})))  # fmt: skip
    assert pk.read_alpha_stars(table) == (0.1, 0.316)  # an encoder whose labels selected two values runs at both


def test_the_committed_vit_base_references_give_the_pre_registered_alpha_star_and_noise_target():
    args = pk.build_parser().parse_args(["--encoder", "vit_base", "--embeddings", "x.npz", "--out", "o"])
    refs = pk.reference_paths(args)
    assert all(p.exists() for p in refs.values())
    assert pk.read_alpha_stars(refs["alpha_table"]) == (pytest.approx(10.0**-0.5),)
    assert pk.read_noise_target(refs["noise_record"]) == pytest.approx(0.4774, abs=5e-5)
    assert np.load(refs["spectra"])["s_insphere"].shape == (512, 136)
    assert (pk.GATE_MEDIAN, pk.GATE_P95) == (1e-3, 1e-2)
    cfg = pk.PlantedConfig()
    assert (cfg.n_anchors, cfg.k, cfg.n_blocks, cfg.n_boot) == (512, 2048, 32, 2000)
