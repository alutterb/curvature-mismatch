"""storage/paths.py against pu_manifold/cache.py and pcp.resolve_output_root (spec 4.3 steps 1 and 6): same
directories, same files, and the adapters still read their globals at call time."""
import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "curvature-experiment"))

from curvyprobes.storage import paths  # noqa: E402
from pu_manifold import cache  # noqa: E402
from pu_manifold import physics_curvature_probe as pcp  # noqa: E402


def test_experiment_root_and_default_record_path(monkeypatch):
    assert paths.experiment_root() == (ROOT / "curvature-experiment").resolve()
    monkeypatch.delenv("EFFDIM_CACHE_DIR", raising=False)
    assert paths.default_record_path("x.jsonl") == (ROOT / "curvature-experiment").resolve() / ".cache" / "x.jsonl"
    monkeypatch.setenv("EFFDIM_CACHE_DIR", "/elsewhere")
    assert paths.default_record_path("x.jsonl") == Path("/elsewhere/x.jsonl")


def test_cache_dir_is_what_cache_dir_is_at_import(monkeypatch, tmp_path):
    # cache.CACHE_DIR is computed once, when pu_manifold.cache is imported, and another test may have reloaded it under
    # another environment, so reload it here under each environment and compare
    try:
        monkeypatch.setenv("EFFDIM_CACHE_DIR", str(tmp_path / "records"))
        assert paths.cache_dir() == importlib.reload(cache).CACHE_DIR == (tmp_path / "records").resolve()
        monkeypatch.delenv("EFFDIM_CACHE_DIR")
        assert paths.cache_dir() == importlib.reload(cache).CACHE_DIR
    finally:
        monkeypatch.undo()
        importlib.reload(cache)


def test_npz_cache_writes_the_same_files_and_creates_the_directory(tmp_path, monkeypatch):
    cfg = {"b": 2, "a": [1, 2]}
    arrays = {"X": np.arange(6.0).reshape(2, 3), "n": np.array(3)}
    calls = []

    def compute():
        calls.append(1)
        return arrays

    new_dir = tmp_path / "new" / "not-yet"
    out = paths.npz_cache(new_dir, "stem_x", cfg, compute)
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "old")
    (tmp_path / "old").mkdir()
    out_old = cache.npz_cache("stem_x", cfg, compute)
    assert out is arrays and out_old is arrays and len(calls) == 2
    for name in ("stem_x.npz", "stem_x.meta.json"):
        assert (new_dir / name).read_bytes() == (tmp_path / "old" / name).read_bytes()
    again = paths.npz_cache(new_dir, "stem_x", cfg, compute)
    assert len(calls) == 2 and np.array_equal(again["X"], arrays["X"])
    assert cache.cache_path("s", "npz") == tmp_path / "old" / "s.npz"


def test_output_root_follows_the_env_var_then_the_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("EFFDIM_09_OUTPUT_ROOT", raising=False)
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "c")
    assert pcp.resolve_output_root() == tmp_path / "c" == paths.output_root(tmp_path / "c")
    monkeypatch.setenv("EFFDIM_09_OUTPUT_ROOT", str(tmp_path / "out"))
    assert pcp.resolve_output_root() == (tmp_path / "out").resolve() == paths.output_root(tmp_path / "c")
    assert (tmp_path / "out").is_dir()


def test_importing_storage_loads_no_numpy():
    # the reports and the sweep modules import storage.paths; their old entry points never loaded numpy, and the golden
    # thread dumps record which BLAS pools a process loaded (P3 Review Focus 1)
    code = ("import sys; import curvyprobes.storage.paths, curvyprobes.storage.records, curvyprobes.config.prereg_stats; "
            "print(sorted(m for m in ('numpy', 'torch', 'pandas', 'scipy') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
