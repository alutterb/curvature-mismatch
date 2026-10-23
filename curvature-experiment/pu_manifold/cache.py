"""
Config-hash-keyed cache helpers for the notebook-scoped ``pu_manifold`` package.

Every artifact this package persists (subsamples, sweep results, Isomap fits) is
written under :data:`CACHE_DIR` at a filename the caller composes from a stem plus a
:func:`config_key`, and every load re-verifies a sidecar manifest against the cfg dict
the caller is currently asking for; a filename match alone is never trusted (see
``PITFALLS.md`` Pitfall 10 and threat T-01-03 in the phase 1 plan). No helper here accepts
a caller-supplied absolute path (threat T-01-01). ``joblib_cache`` and ``json_cache`` are
archived verbatim in ``archive/pu_manifold_trimmed/cache.py``.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np

CACHE_DIR = Path(os.environ.get("EFFDIM_CACHE_DIR") or Path(__file__).resolve().parents[1] / ".cache").resolve()
CACHE_DIR.mkdir(parents=True, exist_ok=True)


from curvyprobes.storage.paths import KEY_LEN, config_key  # noqa: E402,F401  (P3 step 6)


from curvyprobes.storage import paths as _paths  # noqa: E402  (P3 step 6)


# Adapters (P3 step 6): the package functions take the directory; these read CACHE_DIR at call time.
def _assert_inside_cache(path: Path) -> None:
    _paths._assert_inside_cache(cache_dir=CACHE_DIR, path=path)


def cache_path(stem: str, ext: str) -> Path:
    return _paths.cache_path(CACHE_DIR, stem, ext)


def _manifest_path(stem: str) -> Path:
    return _paths._manifest_path(CACHE_DIR, stem)


def _manifest_matches(stem: str, cfg: Dict[str, Any]) -> bool:
    return _paths._manifest_matches(CACHE_DIR, stem, cfg)


def _write_manifest(stem: str, cfg: Dict[str, Any]) -> None:
    _paths._write_manifest(CACHE_DIR, stem, cfg)


def npz_cache(stem: str, cfg: Dict[str, Any], compute_fn: Callable[[], Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    return _paths.npz_cache(CACHE_DIR, stem, cfg, compute_fn)
