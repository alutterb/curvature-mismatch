"""New-path twins for tensor-fidelity (spec 4.3 step 13): the in-process tf.main() checks of tests/test_tensor_fidelity.py
and the CUDA refusal of tests/test_device_flags.py, through experiments.tensor_fidelity.main(argv)."""
import pytest
import torch

from curvyprobes import runtime
from curvyprobes.experiments import tensor_fidelity


@pytest.fixture
def threads8(monkeypatch):
    """The thread count a policy would have applied (cli.py applies it before the import; here it is set directly)."""
    monkeypatch.setattr(runtime, "_applied", 8)


def test_threads_assert_when_the_applied_count_differs(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_applied", 4)
    with pytest.raises(AssertionError, match=r"\(4, 8\)"):
        tensor_fidelity.main(["--mode", "small", "--threads", "8", "--record-path", str(tmp_path / "r.jsonl")])


def test_tf_refuses_production_record(tmp_path, threads8):
    bad = tmp_path / f"{tensor_fidelity.PRODUCTION_STEMS[0]}_x.jsonl"
    with pytest.raises(SystemExit, match="refusing"):
        tensor_fidelity.main(["--mode", "small", "--threads", "8", "--record-path", str(bad)])
    assert not bad.exists()


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the no-GPU refusal")
def test_cuda_without_gpu_refuses(tmp_path, threads8):
    with pytest.raises(SystemExit, match="CUDA is not available"):
        tensor_fidelity.main(["--mode", "small", "--threads", "8", "--device", "cuda",
                              "--record-path", str(tmp_path / "r.jsonl")])
