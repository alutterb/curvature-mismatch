"""config/: the pre-registration modules hold the values pcp and pl had; pcp and pl copy them (fresh dicts), so an
assignment to pcp.X stays local as before; the dataclass defaults are those values (spec 4.3 step 4, 5.3)."""
import dataclasses
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "curvature-experiment"))

from curvyprobes.config import prereg_labels, prereg_stats, schema, tensor_fidelity  # noqa: E402
from pu_manifold import physics_curvature_probe as pcp  # noqa: E402
from pu_manifold import physics_labels as pl  # noqa: E402

def test_an_assignment_to_a_pcp_global_changes_pcp_only(monkeypatch):
    monkeypatch.setattr(pcp, "ALPHA_RIDGE", 1.0)
    pcp.TRAIN_CFG["lr"]                                  # noqa: B018  (read only)
    assert prereg_stats.ALPHA_RIDGE == 100.0 and schema.ProbeConfig().alpha == 100.0


def test_the_sensitivity_literal_lives_in_config_only():
    lines = (ROOT / "src/curvyprobes/config/prereg_stats.py").read_text().splitlines()
    assert lines.count("ALPHA_RIDGE = 100.0") == 1
    assert "ALPHA_RIDGE = 100.0" not in (ROOT / "curvature-experiment/pu_manifold/physics_curvature_probe.py").read_text().splitlines()


def test_train_config_gives_the_dict_the_fit_reads():
    old = dict(pcp.TRAIN_CFG)
    old["max_epochs"] = 600
    new = schema.TrainConfig().as_cfg(600)
    assert list(new.items()) == list(old.items())
    assert [type(v) for v in new.values()] == [type(v) for v in old.values()]
    assert new["early_stop_patience"] == 601


def test_defaults_are_the_preregistered_values():
    ae, sp, an, pr, ge = schema.AEConfig(), schema.SplitConfig(), schema.AnchorConfig(), schema.ProbeConfig(), schema.GeometryConfig()
    assert (ae.hidden, ae.activation, ae.max_epochs, ae.torch_init_seed) == (pcp.AE_HIDDEN, pcp.AE_ACTIVATION, pcp.MAX_EPOCHS, pcp.TORCH_INIT_SEED)
    assert (sp.split_seed, sp.holdout_fraction) == (pcp.SPLIT_SEED, pcp.HOLDOUT_FRACTION)
    assert (an.n_anchors, an.anchor_seed, an.k, an.multiscale_ks) == (pcp.N_ANCHORS, pcp.ANCHOR_DRAW_SEED, pcp.K_NEIGHBOURS, (16, 64, 256, 1024, 2048))
    assert (pr.alpha, pr.n_folds, pr.fold_seed, pr.min_finite) == (pcp.ALPHA_RIDGE, pcp.N_OOF_FOLDS, pcp.OOF_FOLD_SEED, pcp.MIN_FINITE_NEIGHBOURS)
    assert (ge.projection, ge.min_image_norm) == (pcp.DECODER_IMAGE_PROJECTION, pcp.MIN_IMAGE_NORM)
    assert schema.NullConfig(10).permutation_seed == pcp.PERMUTATION_SEED
    lab = schema.LabelSource("hf_sharded")
    assert dict(lab.column_map) == pl.LABEL_COLUMN_MAP and lab.sentinels == pl.SENTINEL_VALUES
    assert (lab.repo, lab.revision, lab.split, lab.n_shards) == (pl.LABEL_REPO, pl.LABEL_REVISION, pl.LABEL_SPLIT, pl.LABEL_N_SHARDS)
    assert schema.DataConfig(schema.EmbeddingSource("hf_cached"), lab, ("mag_r",)).assumed_offset == pl.ALIGNMENT_ASSUMED_OFFSET


def test_dataclasses_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        schema.ProbeConfig().alpha = 1.0                 # type: ignore[misc]


def test_tensor_fidelity_constants_are_torch_free_and_the_runner_reads_them():
    import subprocess
    code = "import sys; import curvyprobes.config.tensor_fidelity as t; print('torch' in sys.modules, t.label_name(0.5))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["False", "lam0.5"]
    assert tensor_fidelity.TENSORS == ("pf_full", "pf_tan", "hess_y", "mismatch") and tensor_fidelity.FIXTURE_SEED == 20260905
