"""Where things live: the experiment root and the default record paths (spec 5.4 storage/paths.py; the cache and the
output root join at P3 step 6).

`experiment_root()` replaces every `Path(__file__)`-relative anchor of the old runners (`NOTEBOOK_ROOT`, the
`curvature-experiment/` directory): the package is installed editable only (spec 5.5), so walking up from this file
finds the checkout. No environment variable is added (spec 4.3 step 6).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict

from curvyprobes.config import prereg_stats


if TYPE_CHECKING:
    import numpy as np


def experiment_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "curvature-experiment").is_dir():
            return parent / "curvature-experiment"
    raise RuntimeError(f"no curvature-experiment/ directory above {here}: install editable")


def default_record_path(name: str) -> Path:
    """`$EFFDIM_CACHE_DIR/<name>`, else `<experiment root>/.cache/<name>`: the old runners' DEFAULT_RECORD_PATH, read
    from the environment when the command module is imported (pfs:56)."""
    return Path(os.environ.get("EFFDIM_CACHE_DIR") or experiment_root() / ".cache") / name


def cache_dir() -> Path:
    """The cache directory (pu_manifold/cache.py:21), resolved at call time; creates nothing."""
    return Path(os.environ.get("EFFDIM_CACHE_DIR") or experiment_root() / ".cache").resolve()


# 16 hex characters (64 bits) rather than the 8 (32 bits) used in ARCHITECTURE.md's illustrative example. This is a
# deliberate, stated deviation: it is the collision margin for threat T-01-03.
KEY_LEN = 16


def config_key(cfg: Dict[str, Any]) -> str:
    """The first KEY_LEN hex characters of the sha256 of the cfg's JSON (sort_keys: independent of insertion order)."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:KEY_LEN]


def _assert_inside_cache(cache_dir: Path, path: Path) -> None:
    """T-01-01 mitigation: no '..' segment in a stem may escape CACHE_DIR."""
    resolved_cache_dir = cache_dir.resolve()
    resolved = path.resolve()
    if resolved_cache_dir != resolved and resolved_cache_dir not in resolved.parents:
        raise ValueError(f"Refusing to use path outside CACHE_DIR: {resolved} is not inside {resolved_cache_dir}.")


def cache_path(cache_dir: Path, stem: str, ext: str) -> Path:
    path = cache_dir / f"{stem}.{ext}"
    _assert_inside_cache(cache_dir=cache_dir, path=path)
    return path


def _manifest_path(cache_dir: Path, stem: str) -> Path:
    return cache_path(cache_dir, stem, "meta.json")


def _manifest_matches(cache_dir: Path, stem: str, cfg: Dict[str, Any]) -> bool:
    """True when the stored cfg equals cfg; a filename-key match alone is not sufficient trust (PITFALLS Pitfall 10)."""
    manifest = _manifest_path(cache_dir, stem)
    if not manifest.exists():
        return False
    stored_cfg = json.loads(manifest.read_text())
    if stored_cfg != cfg:
        raise ValueError(f"Cache manifest mismatch for stem '{stem}': stored cfg {stored_cfg!r} does not equal requested cfg {cfg!r}. Refusing to silently reuse a stale or incompatible artifact.")
    return True


def _write_manifest(cache_dir: Path, stem: str, cfg: Dict[str, Any]) -> None:
    _manifest_path(cache_dir, stem).write_text(json.dumps(cfg, indent=2, sort_keys=True))


def npz_cache(cache_dir: Path, stem: str, cfg: Dict[str, Any], compute_fn: Callable[[], Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """The cached arrays of `stem` when its manifest matches cfg, else compute_fn()'s, written with the manifest."""
    # numpy is imported where npz_cache runs: storage.paths is imported by numpy-free commands, thread state
    import numpy as np

    path = cache_path(cache_dir, stem, "npz")
    if path.exists() and _manifest_matches(cache_dir, stem, cfg):
        return dict(np.load(path))
    arrays = compute_fn()
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)  # type: ignore[arg-type]
    _write_manifest(cache_dir, stem, cfg)
    return arrays


def output_root(cache_dir: Path, env_var: str = prereg_stats.OUTPUT_ROOT_ENV_VAR) -> Path:
    """The execution-host knob: `$<env_var>` (created) when set, else cache_dir; the default is byte-identical to the
    old behaviour."""
    value = os.environ.get(env_var) if env_var else None
    if value:
        root = Path(value).resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root
    return cache_dir
