"""Tensor fidelity: full probe-facing tensors vs exact truth on the in-sphere fixture: in-process runs of the runner file (new-path twins: tests/unit/experiments/test_twins_tensor_fidelity.py). Split from curvature-experiment/tests/test_tensor_fidelity.py (P3 step 14)."""
from _helpers.paths import CE  # noqa: E402  (P3 step 14)
import importlib.util
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
import json


RUNNERS = CE / "runners"


def _load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), RUNNERS / name)
    mod = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, [name]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    return mod


tf = _load("10_tensor_fidelity_run.py")


def test_refuses_production_record(tmp_path, monkeypatch):
    bad = tmp_path / f"{tf.ppf.PRODUCTION_STEMS[0]}_x.jsonl"
    monkeypatch.setattr(sys, "argv", ["x", "--mode", "small", "--threads", "8", "--record-path", str(bad)])
    with pytest.raises(SystemExit, match="refusing"):
        tf.main()
    assert not bad.exists()


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the no-GPU refusal")
def test_cuda_without_gpu_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--mode", "small", "--threads", "8", "--device", "cuda",
                                      "--record-path", str(tmp_path / "r.jsonl")])
    with pytest.raises(SystemExit, match="CUDA is not available"):
        tf.main()
