"""The decoder-fit command (experiments/decoder_fit.py) on a small synthetic sheet: it writes the weights, the geometry
at the paper's anchor draw in the layout ii-rank reads, and spectra that equal the in-sphere strengths a later run
computes from the same weights."""

import argparse
import dataclasses
import json

import numpy as np
import pytest

from curvyprobes.config import prereg_stats
from curvyprobes.config.schema import AEConfig
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments import decoder_fit
from curvyprobes.experiments.real_r1_inputs import load_frames


N, D, DIM, N_ANCHORS = 600, 10, 2, 6
AE = dataclasses.replace(AEConfig(), hidden=(8, 8), max_epochs=3)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    root = tmp_path_factory.mktemp("decoder_fit")
    rng = np.random.default_rng(0)
    X = rng.standard_normal((N, D))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    np.savez(root / "embeddings.npz", X=X)
    out = root / "out"
    args = decoder_fit.build_parser().parse_args(
        ["--encoder", "toy", "--embeddings", str(root / "embeddings.npz"), "--d", str(DIM), "--out", str(out),
         "--threads", "2", "--commit", "abc"]
    )  # fmt: skip
    record = decoder_fit.run(args, AE, N_ANCHORS)
    return root, out, X, args, json.loads(record.read_text().splitlines()[0])


def test_it_writes_weights_geometry_spectra_and_a_record(fitted):
    _, out, _, _, row = fitted
    names = {p.name for p in out.iterdir()}
    assert names == {
        "decoder_toy_d2_seed0.pt",
        "09_probe_facing_geometry_d2_seed0.npz",
        "ii_rank_toy_d2_spectra.npz",
        "decoder_fit_toy_d2_seed0.jsonl",
    }
    assert row["row"] == "fit" and row["n"] == N and row["in_dim"] == D and row["n_anchors"] == N_ANCHORS
    assert row["repo_head"] == "abc" and row["hidden"] == [8, 8] and np.isfinite(row["var_explained"])
    assert len(row["decoder_sha256"]) == len(row["geometry_sha256"]) == 64


def test_the_geometry_sits_at_the_paper_anchor_draw(fitted):
    _, out, _, _, _ = fitted
    z = np.load(out / "09_probe_facing_geometry_d2_seed0.npz")
    draw = anchor_indices(
        N, prereg_stats.SPLIT_SEED, prereg_stats.HOLDOUT_FRACTION, N_ANCHORS, prereg_stats.ANCHOR_DRAW_SEED
    )["anchor_idx"]
    assert np.array_equal(z["anchor_idx"], draw)
    assert z["J"].shape == (N_ANCHORS, D, DIM) and z["Hess"].shape == (N_ANCHORS, D, DIM, DIM)
    assert z["J"].dtype == np.float32


def test_the_spectra_match_a_later_run_from_the_weights(fitted):
    _, out, X, _, _ = fitted
    draw = np.load(out / "09_probe_facing_geometry_d2_seed0.npz")["anchor_idx"]
    later = argparse.Namespace(decoder_weights=str(out / "decoder_toy_d2_seed0.pt"), d=DIM, geometry=None)
    frames, _ = load_frames(later, X, draw, np.arange(N_ANCHORS), AE)
    s = np.load(out / "ii_rank_toy_d2_spectra.npz")["s_insphere"]
    np.testing.assert_allclose(s, frames["s"], rtol=1e-5)


def test_it_refuses_to_write_over_a_fit(fitted):
    _, _, _, args, _ = fitted
    with pytest.raises(SystemExit, match="refusing"):
        decoder_fit.run(args, AE, N_ANCHORS)
