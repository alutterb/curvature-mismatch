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


if TYPE_CHECKING:  # numpy is imported where npz_cache runs: experiment_root() callers must not load it (thread state)
    import numpy as np


def experiment_root() -> Path:
    """The `curvature-experiment/` directory of the checkout this package is installed from."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "curvature-experiment").is_dir():
            return parent / "curvature-experiment"
    raise RuntimeError(f"no curvature-experiment/ directory above {Path(__file__).resolve()}: install editable")


def default_record_path(name: str) -> Path:
    """`$EFFDIM_CACHE_DIR/<name>`, else `<experiment root>/.cache/<name>`: the old runners' DEFAULT_RECORD_PATH, read
    from the environment when the command module is imported (pfs:56)."""
    return Path(os.environ.get("EFFDIM_CACHE_DIR") or experiment_root() / ".cache") / name


def cache_dir() -> Path:
    """`$EFFDIM_CACHE_DIR`, else `<experiment root>/.cache`, resolved (pu_manifold/cache.py:21), read at call time.
    Nothing is created here: npz_cache creates the directory on its first write."""
    return Path(os.environ.get("EFFDIM_CACHE_DIR") or experiment_root() / ".cache").resolve()


# 16 hex characters (64 bits) rather than the 8 (32 bits) used in ARCHITECTURE.md's
# illustrative example. This is a deliberate, stated deviation: it is the collision
# margin for threat T-01-03.
KEY_LEN = 16


def config_key(cfg: Dict[str, Any]) -> str:
    """First KEY_LEN hex chars of sha256(json.dumps(cfg, sort_keys=True)). sort_keys=True
    so the key does not depend on dict insertion order."""
    serialized = json.dumps(cfg, sort_keys=True).encode()
    return hashlib.sha256(serialized).hexdigest()[:KEY_LEN]


def _assert_inside_cache(cache_dir: Path, path: Path) -> None:
    """Raise ValueError unless path resolves inside CACHE_DIR (T-01-01 mitigation: every
    load path this module composes must not let a '..' segment in a stem escape
    CACHE_DIR)."""
    resolved = path.resolve()
    resolved_cache_dir = cache_dir.resolve()
    if resolved_cache_dir not in resolved.parents and resolved != resolved_cache_dir:
        raise ValueError(f"Refusing to use path outside CACHE_DIR: {resolved} is not inside {resolved_cache_dir}.")


def cache_path(cache_dir: Path, stem: str, ext: str) -> Path:
    """Containment-checked CACHE_DIR / f"{stem}.{ext}"."""
    path = cache_dir / f"{stem}.{ext}"
    _assert_inside_cache(cache_dir, path)
    return path


def _manifest_path(cache_dir: Path, stem: str) -> Path:
    """Sidecar manifest path for a stem: CACHE_DIR / f"{stem}.meta.json"."""
    return cache_path(cache_dir, stem, "meta.json")


def _manifest_matches(cache_dir: Path, stem: str, cfg: Dict[str, Any]) -> bool:
    """True if a manifest exists and its stored cfg equals cfg exactly. Raises ValueError
    on a mismatch rather than returning False; a filename-key match alone is not
    sufficient trust (PITFALLS Pitfall 10)."""
    manifest_path = _manifest_path(cache_dir, stem)
    if not manifest_path.exists():
        return False
    stored_cfg = json.loads(manifest_path.read_text())
    if stored_cfg != cfg:
        raise ValueError(
            f"Cache manifest mismatch for stem '{stem}': stored cfg {stored_cfg!r} "
            f"does not equal requested cfg {cfg!r}. Refusing to silently reuse a "
            f"stale or incompatible artifact."
        )
    return True


def _write_manifest(cache_dir: Path, stem: str, cfg: Dict[str, Any]) -> None:
    """Write the sidecar manifest recording the full cfg dict for a stem."""
    manifest_path = _manifest_path(cache_dir, stem)
    manifest_path.write_text(json.dumps(cfg, indent=2, sort_keys=True))


def npz_cache(
    cache_dir: Path, stem: str, cfg: Dict[str, Any], compute_fn: Callable[[], Dict[str, np.ndarray]]
) -> Dict[str, np.ndarray]:
    """Load-or-compute an npz-backed artifact, keyed by a sidecar manifest (cfg is
    recorded and re-verified on load; compute_fn runs only on a cache miss)."""
    import numpy as np  # here, not at module level: storage.paths is imported by numpy-free commands (thread state)

    path = cache_path(cache_dir, stem, "npz")
    if path.exists() and _manifest_matches(cache_dir, stem, cfg):
        return dict(np.load(path))
    arrays = compute_fn()
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)  # type: ignore[arg-type]
    _write_manifest(cache_dir, stem, cfg)
    return arrays


def output_root(cache_dir: Path, env_var: str = prereg_stats.OUTPUT_ROOT_ENV_VAR) -> Path:
    """``Path(os.environ[OUTPUT_ROOT_ENV_VAR]).resolve()`` when that variable is set and
    non-empty, created with ``mkdir(parents=True, exist_ok=True)``; otherwise
    ``cache.CACHE_DIR``. The execution-host knob: the default is byte-identical to today's
    behaviour and ``cache.py`` is not edited."""
    if env_var:
        value = os.environ.get(env_var)
        if value:
            root = Path(value).resolve()
            root.mkdir(parents=True, exist_ok=True)
            return root
    return cache_dir
