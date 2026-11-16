"""The local-probes command (experiments/local_probes.py) on stage R1's synthetic world (test_real_r1.world): a smooth
sheet on the unit sphere, its auto-encoder, eight anchors, a label linear in the embedding and one with a quadratic in
the sheet's latent. The command must stop at a failed gate before any label is read; its optimal probe must be stage
R1's; and its records must hold what the pre-registration says they hold."""

import dataclasses
import json

import numpy as np
import pytest
from test_real_r1 import N_ANCHORS, R1, SMALL, _args, full_run, world  # noqa: F401  (pytest fixtures)

from curvyprobes.experiments import local_probes as lp
from curvyprobes.experiments import local_probes_hypothesis as lh
from curvyprobes.experiments.local_probes_fit import ARMS, PENALTIES, REFITS, LocalConfig
from curvyprobes.experiments.local_probes_summary import GateTolerances, gate_row
from curvyprobes.experiments.real_r1_summary import view_names


LOOSE = GateTolerances(linear_gain_max=1.0, straight_share_max=10.0, straight_floor=10.0, removed_clean_min=-10.0,
                       removed_noisy_min=-10.0, predicted_within=10.0, split_within=10.0)  # fmt: skip
CFG = lp.RunConfig(
    n_anchors=N_ANCHORS, k=200, n_blocks=4, n_boot=50, labels=SMALL.labels,
    local=LocalConfig(r1=R1), gate=lp.GateConfig(n_planted=1), tolerances=LOOSE, ae=SMALL.ae,
)  # fmt: skip


def _lp_args(root, out, r1_record, *extra, stage="all", **kw):
    base = _args(root, out, *extra, stage=stage, **kw)
    argv = [f"--{k.replace('_', '-')}={v}" for k, v in vars(base).items() if v is not None and k != "stage"]
    return lp.build_parser().parse_args([*argv, "--stage", stage, "--r1-record", str(r1_record)])


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture(scope="module")
def local_run(world, full_run, tmp_path_factory):  # noqa: F811
    root, _, labels = world
    out = tmp_path_factory.mktemp("local")
    r1_record = full_run[0] / "real_r1_toy_d3.jsonl"
    return out, _rows(lp.run(_lp_args(root, out, r1_record), CFG, labels))


def test_the_run_writes_the_gate_then_each_label_with_its_marks(local_run):
    out, rows = local_run
    kinds = [r["row"] for r in rows]
    assert kinds == ["environment", "gate"] + ["mark"] * 7 + (["label"] + ["mark"] * 11) * 2 + ["done"]
    ids = [m["id"] for m in rows if m["row"] == "mark"]
    assert ids[:7] == ["G1", "G2", "G3", "G4", "G5", "D1", "D2"]
    assert ids[7:18] == [f"{k}:lin" for k in ("T1", "T2", "N1", "N2", "N3", "N4", "N5", "N6", "F1", "F2", "W1")]
    wall = next(r for r in rows if r["row"] == "label")["wall"]
    assert len(wall["reach"]) == len(wall["height_share"]) == len(wall["band_read"]) == len(R1.bands)
    z = np.load(out / "local_probes_toy_d3.npz")
    assert z["gate_sse"].shape == (N_ANCHORS, 2, len(ARMS), 6)  # the six gate groups, each pooled over its targets
    assert z["gate_oracle_split"].shape == (N_ANCHORS, 2, 2, 3, 4)
    assert z["gate_normal_shares"].shape == z["gate_heldout_shares"].shape == (N_ANCHORS, 3, 6)
    assert z["lin_gain"].shape == (N_ANCHORS, 2, len(REFITS), 3, 2 + R1.n_twins)
    assert z["log_radius"].shape == (N_ANCHORS, 2)  # the multi-scale sizes up to k = 200: 16 and 64
    assert z["own_n_finite"].max() <= 200


def test_the_optimal_probe_is_stage_r1s(local_run):
    _, rows = local_run
    for row in (r for r in rows if r["row"] == "label"):
        cap = row["optimal_capture_vs_r1"]
        for k in ("label", "twin"):
            assert cap["this_run"][k] == pytest.approx(cap["stage_r1"][k], abs=1e-6)
        assert max(row["probe_gap_vs_paper_path"]) < 1e-6
    assert all(m["result"] == "held" for m in rows if m["row"] == "mark" and m["id"].startswith("T2"))


def test_a_failed_gate_stops_before_any_label_is_read(world, full_run, tmp_path, monkeypatch):  # noqa: F811
    root, _, _ = world
    monkeypatch.setattr(lp, "load_labels", lambda *a, **k: pytest.fail("the label table was opened"))
    strict = dataclasses.replace(CFG, tolerances=dataclasses.replace(LOOSE, linear_gain_max=-1.0))
    with pytest.raises(SystemExit, match="the gate failed: no real label was read"):
        lp.run(_lp_args(root, tmp_path, full_run[0] / "real_r1_toy_d3.jsonl", "--label-table", "none.parquet",
                        "--commit", "abc1234"), strict)  # fmt: skip
    rows = _rows(tmp_path / "local_probes_toy_d3.jsonl")
    assert [r["row"] for r in rows] == ["environment", "gate"] + ["mark"] * 5 and rows[2]["result"] == "failed"
    assert not any(k.startswith(("lin_", "own_")) for k in np.load(tmp_path / "local_probes_toy_d3.npz").files)


def test_a_subset_of_anchors_reproduces_the_full_runs_gate(world, full_run, local_run, tmp_path):  # noqa: F811
    root, _, _ = world
    lp.run(_lp_args(root, tmp_path, full_run[0] / "real_r1_toy_d3.jsonl", "--anchors", "0:5", stage="gate"), CFG)
    sub, full = np.load(tmp_path / "local_probes_toy_d3_gate.npz"), np.load(local_run[0] / "local_probes_toy_d3.npz")
    for k in ("gate_sse", "gate_gain", "gate_N", "gate_unread", "gate_oracle_split", "gate_arg"):
        # equal to round-off: the decoder's geometry is computed on a batch of 5 anchors here and of 8 there, and on
        # some CPUs the batch size changes an anchor's last bits, which reach near-zero gains as about 1e-14
        np.testing.assert_allclose(sub[k], full[k][:5], rtol=1e-6, atol=1e-9)


def test_stage_all_on_a_subset_is_refused(world, full_run, tmp_path):  # noqa: F811
    with pytest.raises(SystemExit, match="reads the labels on every anchor"):
        lp.run(_lp_args(world[0], tmp_path, full_run[0] / "real_r1_toy_d3.jsonl", "--anchors", "0:4"), CFG, world[2])


def test_the_owners_test_runs_on_the_records(local_run):
    out, rows = local_run
    z = dict(np.load(out / "local_probes_toy_d3.npz"))
    W = z["boot_counts"].astype(np.float64)
    views = lh.views_of(view_names(R1))
    per = lh.owner_rows(z, "lin", W, views, R1.n_twins, R1.n_splits, n_perm=20)
    summary = lh.summarise(per, R1.n_twins)
    assert set(summary) >= {"shape_gap:all", "length_error:weak", "bend_curved_gain:alignment", "quad_gain:unread"}
    marks = lh.hypothesis_marks("lin", summary)
    assert [m["id"] for m in marks] == ["H1:lin", "H2:lin", "H3:lin", "H4:lin"]
    quick = lh.owner_rows(z, "lin", W, views, R1.n_twins, R1.n_splits, n_perm=0, with_p=False)
    for key, value in per["label"].items():  # without p the same partials, as the replication notebook reads them
        assert (
            np.array_equal(quick["label"][key]["partial"], value["partial"], equal_nan=True)
            and "p" not in quick["label"][key]
        )


def test_the_default_constants_are_the_preregistered_ones():
    cfg = lp.RunConfig()
    assert (cfg.gate.n_planted, cfg.gate.seed, cfg.gate.share) == (4, 20261301, 0.06)
    assert dataclasses.asdict(cfg.tolerances) == {
        "linear_gain_max": 0.002, "straight_share_max": 0.10, "straight_floor": 0.0005, "removed_clean_min": 0.9,
        "removed_noisy_min": 0.3, "predicted_within": 0.15, "split_within": 0.10,
    }  # fmt: skip
    assert cfg.local == LocalConfig() and PENALTIES == ("fixed", "tuned")


@pytest.mark.parametrize(
    "change, held",
    [
        ({}, True),
        ({"partial": 0.2}, False),  # the wrong sign
        ({"p": 0.2}, False),  # not significant
        ({"interval": [-0.3, 0.01]}, False),  # the interval reaches zero
        ({"twin_range": [-0.3, 0.1]}, False),  # inside what a twin gives
    ],
)
def test_an_owners_statement_is_established_only_when_all_four_conditions_hold(change, held):
    good = {"partial": -0.2, "p": 0.01, "interval": [-0.3, -0.1], "twin_range": [-0.1, 0.1]}
    summary = {key: dict(good) for _, key, _, _ in lh.H_STATEMENTS}
    summary["shape_gap:all"].update(change)
    h1 = lh.hypothesis_marks("lab", summary)[0]
    assert h1["id"] == "H1:lab" and (h1["result"] == "held") is held
    positive = {**good, "partial": 0.2, "interval": [0.1, 0.3], "twin_range": [-0.1, 0.1]}
    assert lh.hypothesis_marks("lab", {**summary, "quad_gain:unread": positive})[3]["result"] == "held"  # H4: positive


@pytest.mark.parametrize(
    "mark_id, tighten",
    [
        ("G1", {"linear_gain_max": -1.0}),
        ("G2", {"straight_share_max": 0.0, "straight_floor": 0.0}),
        ("G3", {"removed_clean_min": 10.0}),
        ("G4", {"predicted_within": 0.0}),
        ("G5", {"split_within": 0.0}),
    ],
)
def test_each_gate_statement_fails_alone_when_its_tolerance_is_tightened(local_run, mark_id, tighten):
    out, rows = local_run
    z = dict(np.load(out / "local_probes_toy_d3.npz"))
    sums = {k[len("gate_") :]: v for k, v in z.items() if k.startswith("gate_")}
    W = z["boot_counts"].astype(np.float64)
    _, marks = gate_row(sums, W, {}, CFG, dataclasses.replace(LOOSE, **tighten))
    assert {m["id"]: m["result"] for m in marks} == {
        f"G{i}": "failed" if f"G{i}" == mark_id else "held" for i in range(1, 6)
    }


def test_a_label_with_missing_rows_has_finite_gains(local_run):
    out, _ = local_run
    z = np.load(out / "local_probes_toy_d3.npz")
    entered = np.isfinite(z["own_sst"][:, 0])
    assert entered.any() and np.isfinite(z["own_gain"][entered]).all() and np.isfinite(z["own_unread"][entered]).all()
