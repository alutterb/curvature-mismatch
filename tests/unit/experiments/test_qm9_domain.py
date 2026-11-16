"""The --domain switch of stage R1, the local probes and alpha-select (experiments/real_r1_inputs.py): galaxy keeps
every committed default; qm9 selects the molecule labels, the committed molecule table, and the references and the
pre-registration under results/qm9-local-probes/. The QM9 anchor reference is the paper's draw at n = 130,744."""

import argparse

import numpy as np
import pandas as pd
import pytest
import yaml

from curvyprobes.config import prereg_stats
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments import alpha_select, local_probes, real_r1
from curvyprobes.experiments import real_r1_inputs as ri
from curvyprobes.storage.paths import experiment_root


RESULTS = experiment_root() / "results"


def _args(domain):
    return argparse.Namespace(
        encoder="molformer_xl", d=16, domain=domain, spectra=None, alpha_table=None, anchor_reference=None
    )


def test_galaxy_references_are_the_committed_ones():
    refs = ri.reference_paths(_args("galaxy"))
    assert refs["spectra"] == RESULTS / "ii-rank" / "ii_rank_molformer_xl_d16_spectra.npz"
    assert refs["alpha_table"] == RESULTS / "alpha-star" / "records" / "12_alpha_select_molformer_xl.jsonl"
    assert refs["anchor_reference"] == experiment_root().parent / "results" / "reliability" / "anchor_labels.npz"
    assert ri.preregistration("galaxy", "real-r1") == RESULTS / "real-r1" / "PREREGISTRATION.md"
    assert ri.domain_labels("galaxy", real_r1.LABELS) == real_r1.LABELS


def test_qm9_references_and_labels():
    refs = ri.reference_paths(_args("qm9"))
    qm9 = RESULTS / "qm9-local-probes"
    assert refs["spectra"] == qm9 / "inputs" / "ii_rank_molformer_xl_d16_spectra.npz"
    assert refs["alpha_table"] == qm9 / "records" / "12_alpha_select_molformer_xl.jsonl"
    assert refs["anchor_reference"] == qm9 / "inputs" / "anchors_qm9.npz"
    for experiment in ("real-r1", "local-probes"):
        assert ri.preregistration("qm9", experiment) == qm9 / "PREREGISTRATION.md"
    assert ri.domain_labels("qm9", real_r1.LABELS) == ("gap", "mu", "alpha", "cv")


def test_a_flag_overrides_a_qm9_reference(tmp_path):
    args = _args("qm9")
    args.spectra = str(tmp_path / "s.npz")
    assert ri.reference_paths(args)["spectra"] == tmp_path / "s.npz"


@pytest.mark.parametrize("module", [real_r1, local_probes])
def test_the_runners_default_to_galaxy_and_accept_qm9(module):
    base = ["--encoder", "e", "--embeddings", "x.npz", "--geometry", "g.npz", "--stage", "gate", "--out", "o"]
    assert module.build_parser().parse_args(base).domain == "galaxy"
    args = module.build_parser().parse_args([*base, "--domain", "qm9"])
    assert args.domain == "qm9" and args.labels is None


def test_alpha_select_accepts_qm9():
    args = alpha_select.build_parser().parse_args(["--record-path", "r.jsonl", "--domain", "qm9"])
    assert args.domain == "qm9" and args.labels is None


def test_the_qm9_table_sha_is_the_manifest_one():
    manifest = yaml.safe_load((experiment_root() / "molecules.yaml").read_text())
    assert ri.QM9_LABEL_TABLE_SHA == manifest["label_table_sha256"]
    assert alpha_select.QM9_ROWS == manifest["expected_rows"]
    assert tuple(manifest["labels"]) == ri.QM9_LABELS


def test_qm9_refuses_another_table_before_reading_it(tmp_path):
    path = tmp_path / "t.parquet"
    pd.DataFrame({name: np.zeros(3) for name in ri.QM9_LABELS}).to_parquet(path)
    with pytest.raises(SystemExit, match="is not the paper's c74aba84"):
        ri.load_labels(str(path), ri.QM9_LABELS, np.zeros((3, 2)), "qm9")


def test_the_qm9_anchor_reference_is_the_paper_draw():
    draw = anchor_indices(
        130744, prereg_stats.SPLIT_SEED, prereg_stats.HOLDOUT_FRACTION, prereg_stats.N_ANCHORS,
        prereg_stats.ANCHOR_DRAW_SEED,
    )["anchor_idx"]  # fmt: skip
    stored = np.load(RESULTS / "qm9-local-probes" / "inputs" / "anchors_qm9.npz")
    assert list(stored) == ["anchor_idx"] and np.array_equal(stored["anchor_idx"], draw)
