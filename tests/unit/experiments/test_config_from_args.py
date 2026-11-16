"""config_from_args per command (spec 4.3 step 12): pure (no IO: every path below does not exist), and the config holds
what the old global assignments set, with the persistence semantics of spec 5.3. The argv are the paper invocations
of tests/test_paper_invocations.py and the domain-flag cases of tests/test_domain_flags.py."""
import importlib

import pytest

from curvyprobes.config import prereg_labels, prereg_stats
from curvyprobes.config.schema import AEConfig, ProbeConfig

PAPER_ARGS = {
    "probe_facing_split": [
        ["--mode", "physics", "--d-values", "16,20", "--label-table", "x.parquet"],
        ["--mode", "physics", "--fit-seed", "1"],
        ["--mode", "physics", "--fit-seed", "0", "--hidden", "400,400,400"],
        ["--mode", "physics", "--hessian-xfit"],
        ["--mode", "physics", "--alpha", "1"],
        ["--mode", "physics", "--fit-seed", "0", "--hessian-xfit", "--parquet-path", "p.parquet",
         "--embedding-column", "clip_base_galaxies", "--geometry-out", "g.npz"],
    ],
    "normal_scaling": [["--mode", "physics", "--geometry-npz", "g.npz", "--arrays-out", "a.npz"]],
    "normal_scaling_thin": [["--parquet-path", "p.parquet", "--embedding-column", "c", "--arrays-npz", "a.npz", "--out", "o.npz"]],
    "fixture_probe_facing": [["--mode", "full"]],
    "fixture_probe_facing_split": [["--mode", "full"]],
    "fixture_decodability": [["--mode", "full", "--gammas", "-1,0,1"], ["--mode", "full", "--gammas", "0.4,0.6,0.8"]],
    "adjudication": [["--mode", "sphere-fixture", "--noise", "0"]],
    "review_robustness": [["--record-path", "r.jsonl", "--geometry-npz", "g.npz", "--parquet-path", "p.parquet",
                           "--embedding-column", "c", "--label-table", "t.parquet"]],
    "tensor_fidelity": [["--mode", "full", "--noise", "0.25", "--device", "cuda", "--deterministic"]],
    "probe_facing": [["--mode", "physics", "--d-values", "16,20", "--threads", "16"]],
}


def _cfg(name, argv):
    mod = importlib.import_module(f"curvyprobes.experiments.{name}")
    parser = (getattr(mod, "build_parser", None) or mod.build_arg_parser)()
    return mod.config_from_args(parser.parse_args(argv))


@pytest.mark.parametrize("name,argv", [(n, a) for n, v in PAPER_ARGS.items() for a in v])
def test_paper_invocations_build_a_config_without_io(name, argv):
    cfg = _cfg(name, argv)
    assert cfg.threads == 8 or "--threads" in argv
    if hasattr(cfg, "runtime"):
        assert cfg.runtime.threads == cfg.threads


def test_split_denoise_flags_default_off():
    cfg = _cfg("probe_facing_split", ["--mode", "smoke"])
    assert (cfg.xfit_product, cfg.phi_hessian) == (False, False)
    cfg = _cfg("probe_facing_split", ["--mode", "physics", "--xfit-product", "--phi-hessian"])
    assert (cfg.xfit_product, cfg.phi_hessian, cfg.floor_correction) == (True, True, False)
    assert _cfg("probe_facing_split", ["--mode", "physics", "--floor-correction"]).floor_correction is True


def test_split_alpha_fit_seed_and_hidden_semantics():
    assert _cfg("probe_facing_split", ["--mode", "physics", "--alpha", "1"]).probe == ProbeConfig(alpha=1.0)
    assert _cfg("probe_facing_split", ["--mode", "smoke", "--alpha", "1"]).probe.alpha == 1.0       # every reader
    refit = _cfg("probe_facing_split", ["--mode", "physics", "--fit-seed", "2", "--hidden", "400,400,400"])
    assert refit.ae == AEConfig(hidden=(400, 400, 400), torch_init_seed=2) and refit.hidden == "400,400,400"
    assert _cfg("probe_facing_split", ["--mode", "physics", "--fit-seed", "1"]).ae == AEConfig(torch_init_seed=1)
    # --fit-seed/--hidden apply to physics refits only (pfs:335-338): smoke keeps the defaults
    assert _cfg("probe_facing_split", ["--mode", "smoke", "--fit-seed", "1", "--hidden", "4,4"]).ae == AEConfig()
    assert _cfg("probe_facing_split", ["--mode", "physics", "--hidden", "4,4"]).ae == AEConfig()


def test_split_readers_follow_the_shim_flags_in_any_mode():
    d = _cfg("probe_facing_split", ["--mode", "smoke", "--parquet-path", "p.parquet", "--label-table", "t.parquet"]).data
    assert (d.embeddings.reader, d.embeddings.parquet_path, d.embeddings.column) == ("parquet_shim_pfs_ns", "p.parquet", prereg_labels.PHYSICS_COLUMN)
    assert (d.labels.reader, d.labels.label_table) == ("local_install_time", "t.parquet")
    d = _cfg("probe_facing_split", ["--mode", "physics", "--embedding-column", "c"]).data
    assert (d.embeddings.reader, d.embeddings.column) == ("hf_cached", prereg_labels.PHYSICS_COLUMN)   # column needs a path
    assert d.labels.reader == "hf_sharded"


def test_normal_scaling_installs_its_shims_in_physics_mode_only():
    assert _cfg("normal_scaling", ["--mode", "smoke", "--parquet-path", "p", "--label-table", "t"]).data.embeddings.reader == "hf_cached"
    d = _cfg("normal_scaling", ["--mode", "physics", "--parquet-path", "p", "--label-table", "t"]).data
    assert (d.embeddings.reader, d.labels.reader) == ("parquet_shim_pfs_ns", "local_call_time")


def test_domain_flags_default_and_identity():
    d = _cfg("probe_facing_split", ["--mode", "physics"]).data
    assert d.embeddings.expected_rows == prereg_labels.EXPECTED_N_PHYSICS_ROWS
    assert dict(d.labels.column_map) == prereg_labels.LABEL_COLUMN_MAP and d.labels.sentinels == prereg_labels.SENTINEL_VALUES
    d = _cfg("probe_facing_split", ["--mode", "physics", "--labels", "gap,mu", "--label-map", "identity",
                                    "--expected-rows", "50", "--d-file-sha256", "ab" * 32]).data
    assert d.embeddings.expected_rows == d.labels.expected_rows == 50
    assert dict(d.labels.column_map) == {"gap": "gap", "mu": "mu"} and d.labels.sentinels == ()
    assert (d.domain.expected_rows, d.domain.label_map, d.domain.d_file_sha256) == (50, "identity", "ab" * 32)


def test_robustness_always_uses_its_shims_with_the_column_as_given():
    d = _cfg("review_robustness", ["--record-path", "r"]).data
    assert (d.embeddings.reader, d.embeddings.parquet_path, d.embeddings.column) == ("parquet_shim_rr", None, None)
    assert (d.labels.reader, d.labels.label_table) == ("local_call_time", None)


def test_probe_facing_reads_the_sealed_and_sharded_sources():
    d = _cfg("probe_facing", ["--mode", "physics"]).data
    assert (d.embeddings.reader, d.labels.reader) == ("hf_cached", "hf_sharded")
    assert d.embeddings.parquet_path == prereg_labels.PHYSICS_PARQUET_PATH


def test_tensor_fidelity_runtime():
    cfg = _cfg("tensor_fidelity", ["--mode", "full", "--device", "cuda", "--deterministic", "--threads", "8"])
    assert (cfg.runtime.device, cfg.runtime.deterministic) == ("cuda", True) and cfg.ae.max_epochs == prereg_stats.MAX_EPOCHS
