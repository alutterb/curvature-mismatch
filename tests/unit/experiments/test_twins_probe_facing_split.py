"""New-path twins for probe-facing-split (spec 4.3 step 13): the domain-flag loaders of tests/test_domain_flags.py:75-93
and the CUDA refusal of tests/test_device_flags.py, through config_from_args, the package readers and main(argv)."""
import pandas as pd
import pytest
import torch
from _twins import _load, _toy_files

from curvyprobes import runtime
from curvyprobes.experiments import probe_facing_split


@pytest.fixture
def threads8(monkeypatch):
    """The thread count a policy would have applied (cli.py applies it before the import; here it is set directly)."""
    monkeypatch.setattr(runtime, "_applied", 8)


def test_split_label_table_reader_keeps_its_install_time_row_count(tmp_path):
    _, e, t = _toy_files(tmp_path)
    args = probe_facing_split.build_parser().parse_args(
        ["--mode", "physics", "--labels", "gap,mu", "--label-map", "identity", "--expected-rows", "50",
         "--parquet-path", str(e), "--embedding-column", "toy_molecules", "--label-table", str(t)])
    cfg = probe_facing_split.config_from_args(args)
    assert _load(cfg, pd.read_parquet(t))["X"].shape == (50, 8)


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the no-GPU refusal")
def test_cuda_without_gpu_refuses(tmp_path, threads8):
    with pytest.raises(SystemExit, match="CUDA is not available"):
        probe_facing_split.main(["--mode", "smoke", "--device", "cuda", "--threads", "8",
                                 "--record-path", str(tmp_path / "r.jsonl")])
