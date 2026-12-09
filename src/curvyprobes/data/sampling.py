"""Row draws and splits (spec 5.4 data/sampling.py): the seeded, sorted, duplicate-free row draw and row L2
normalisation (from pu_manifold/subsample.py) and the train/holdout split (pu_manifold/crossmodal_curvature.py)."""

from typing import Dict, Tuple

import numpy as np


# Row count of the legacysurvey_dinov3_vitb16 config, per PROJECT.md. The archived load_subsample asserts the
# loaded config reports exactly this many rows (T-01-02 mitigation: catches a silently changed upstream file).
EXPECTED_N_TOTAL = 101_725

# A dense geodesic distance matrix over the full EXPECTED_N_TOTAL rows would be roughly 83 GB (101_725**2 float64
# entries). This cap keeps every Isomap fit in this milestone tractable on a single machine (T-01-05 mitigation).
MAX_N_ROWS = 20_000


def draw_row_indices(n_total: int, n_rows: int, seed: int) -> np.ndarray:
    """Deterministic sorted duplicate-free sample of `n_rows` of `n_total` row indices (DATA-03).

    Both paired columns must be read off this single array in one pass.
    """
    if n_rows < 2:
        raise ValueError(f"n_rows must be at least 2, got {n_rows}.")
    if n_rows > MAX_N_ROWS:
        raise ValueError(
            f"n_rows={n_rows} exceeds MAX_N_ROWS={MAX_N_ROWS}. A dense geodesic distance matrix over the full "
            f"{EXPECTED_N_TOTAL} rows would be roughly 83 GB ({EXPECTED_N_TOTAL}**2 float64 entries); this cap keeps "
            f"the Isomap fit tractable on a single machine."
        )
    if n_total < n_rows:
        raise ValueError(
            f"n_total={n_total} is smaller than n_rows={n_rows}; cannot draw {n_rows} rows without replacement "
            f"from only {n_total}."
        )
    return np.sort(np.random.default_rng(seed).choice(n_total, n_rows, replace=False))


def l2_normalize(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rows of `x` scaled to the unit sphere, and the original row norms."""
    norms = np.linalg.norm(x, axis=1)
    if np.any(norms == 0):
        raise ValueError(
            "l2_normalize received at least one zero-norm row; cannot normalize a zero vector to the unit sphere."
        )
    return x / norms[:, None], norms


def split_indices(n: int, split_seed: int, holdout_fraction: float) -> Tuple[np.ndarray, np.ndarray]:
    """Seeded train/holdout split of `n` rows, both in permutation order; returns `(train_idx, holdout_idx)`.

    Re-declares `curvature_field_pu_run._split`'s algorithm rather than importing a diagnostics module
    (D7-05 adjacency).
    """
    perm = np.random.default_rng(split_seed).permutation(n)
    n_holdout = int(round(n * holdout_fraction))
    holdout_idx = perm[:n_holdout]
    train_idx = perm[n_holdout:]
    return train_idx, holdout_idx


def anchor_indices(
    n_rows: int, split_seed: int, holdout_fraction: float, n_anchors: int, anchor_seed: int
) -> Dict[str, np.ndarray]:
    """The sorted train, holdout and anchor row indices; anchors are drawn from the holdout rows.

    Curvature is measured only where the decoder never trained (D9-04), the deliberate departure from Phase 7's
    `FIELD_EVALUATED_ON` convention. The returned anchor array is sorted and duplicate-free, and depends on no
    fitted model, so it is bit-for-bit identical across every `d` and every seed that shares
    `split_seed`/`holdout_fraction`/`anchor_seed`.
    """
    train_idx, holdout_idx = split_indices(n_rows, split_seed, holdout_fraction)
    if len(holdout_idx) < n_anchors:
        raise ValueError(f"anchor_indices: holdout pool has {len(holdout_idx)} rows, fewer than n_anchors={n_anchors}.")
    if len(holdout_idx) == n_anchors:
        anchor_idx = np.sort(holdout_idx)
    else:
        # positions index the unsorted holdout array
        anchor_pos = draw_row_indices(len(holdout_idx), n_anchors, anchor_seed)
        anchor_idx = np.sort(holdout_idx[anchor_pos])
    return {"train_idx": np.sort(train_idx), "holdout_idx": np.sort(holdout_idx), "anchor_idx": anchor_idx}
