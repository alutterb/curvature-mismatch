"""Phase 9 data-loading and row-alignment module: the `UniverseTBD/pu-embeddings`
``physics_vit_base_test`` embeddings and the `Smith42/galaxies@v2.0` catalog labels share no
``object_id`` and no explicit join key, exactly the situation ``subsample.py`` documents for
the paired HSC/Legacy-Survey columns, except this time the two sides come from two SEPARATE
HuggingFace datasets rather than two columns of one dataset. Row order is therefore a
CONVENTION, never an assumption: :func:`alignment_r2_curve` and :func:`alignment_verdict` are
D9-06's runtime statistical proof that the convention holds (an out-of-fold R2 curve over a
shift set, with shift 0 required to win by a pre-registered margin), not a structural check
alone; equal row counts (:func:`assert_expected_rows`) catch a silently changed upstream file,
but they are explicitly NOT the alignment proof (D9-05).

**This module adds; it does not edit.** No sealed ``pu_manifold`` module is imported for a
gating VALUE here; every constant this module needs is a fresh top-level literal, declared
even where a value happens to coincide with a sealed module's own (the fresh-redeclaration
discipline the archived ``density_stratified_null.py`` documents at its own lines 30-39).

**The constants below are frozen as of this commit (09-05, D9-18).** Every one was ``None``
(scalar), ``()`` (tuple), ``""`` (rule string) or ``{}`` (mapping) until this single freeze
commit filled them; see
``.planning/phases/09-curvature-conditioned-label-decodability-physics-replication/09-PREREGISTRATION.md``
for the transcription. :func:`assert_preregistered` raises ``RuntimeError`` on the first UNSET
constant it finds, in declaration order, so no Physics number could be computed against a build
of this module that predated the freeze. A later edit to any of these constants after a Physics
number exists anywhere in the tree is a pre-registration BREACH; the only remedy is a fresh
freeze and a full re-run, never a silent fix.

This module never imports the sibling Phase 9 statistics module (the two modules stay acyclic
by dependency injection: :func:`alignment_r2_curve` takes the out-of-fold estimator as a
callable parameter rather than importing one) and never imports ``torch``. This commit (09-03)
adds the module's own parquet-reading loaders (:func:`load_physics_embeddings`,
:func:`load_label_table`, :func:`label_missingness_report`): every value they read is either
overridden explicitly by the caller (the pre-freeze ``--mode manifest`` path) or resolved from
the still-UNSET constants above, so none of the three can run to completion until the freeze
fills the constants they depend on and no override is supplied.
"""

import os
from typing import Any, Dict, List, Optional

import numpy as np

from . import cache
from . import subsample
from curvyprobes.data import embeddings as _embeddings

# =============================================================================================
# Constants, ALL UNSET in this commit. Filled only by Phase 9's single freeze commit (09-05).
# =============================================================================================


from curvyprobes.config import prereg_labels as _prereg  # noqa: E402  (P3 step 4)

# copies of config/prereg_labels.py (P3 step 4); dicts are fresh objects, so pcp/pl assignments stay local
PHYSICS_REPO = _prereg.PHYSICS_REPO
PHYSICS_CONFIG = _prereg.PHYSICS_CONFIG
PHYSICS_PARQUET_PATH = _prereg.PHYSICS_PARQUET_PATH
PHYSICS_COLUMN = _prereg.PHYSICS_COLUMN
EXPECTED_N_PHYSICS_ROWS = _prereg.EXPECTED_N_PHYSICS_ROWS
EMBEDDING_NORMALIZATION = _prereg.EMBEDDING_NORMALIZATION
LABEL_REPO = _prereg.LABEL_REPO
LABEL_REVISION = _prereg.LABEL_REVISION
LABEL_SPLIT = _prereg.LABEL_SPLIT
LABEL_N_SHARDS = _prereg.LABEL_N_SHARDS
LABEL_SHARD_ORDER_RULE = _prereg.LABEL_SHARD_ORDER_RULE
LABEL_COLUMN_MAP = dict(_prereg.LABEL_COLUMN_MAP)
LABEL_COLUMN_MAP_PROVENANCE = dict(_prereg.LABEL_COLUMN_MAP_PROVENANCE)
PRIMARY_LABEL = _prereg.PRIMARY_LABEL
SECONDARY_LABELS = _prereg.SECONDARY_LABELS
SECONDARY_LABELS_ARE_NON_GATING = _prereg.SECONDARY_LABELS_ARE_NON_GATING
EXCLUDED_LABELS = _prereg.EXCLUDED_LABELS
EXCLUDED_LABELS_RULE = _prereg.EXCLUDED_LABELS_RULE
SENTINEL_VALUES = _prereg.SENTINEL_VALUES
ALIGNMENT_LABEL = _prereg.ALIGNMENT_LABEL
ALIGNMENT_SHIFT_SET = _prereg.ALIGNMENT_SHIFT_SET
ALIGNMENT_N_PERMUTATIONS = _prereg.ALIGNMENT_N_PERMUTATIONS
ALIGNMENT_PERMUTATION_SEED = _prereg.ALIGNMENT_PERMUTATION_SEED
ALIGNMENT_MARGIN_R2 = _prereg.ALIGNMENT_MARGIN_R2
ALIGNMENT_PASS_RULE = _prereg.ALIGNMENT_PASS_RULE
ALIGNMENT_SEARCH_RULE = _prereg.ALIGNMENT_SEARCH_RULE
ALIGNMENT_ASSUMED_OFFSET = _prereg.ALIGNMENT_ASSUMED_OFFSET
HF_CACHE_ENV_VARS = _prereg.HF_CACHE_ENV_VARS
MANIFEST_RECORD_STEM = _prereg.MANIFEST_RECORD_STEM
ALIGNMENT_RECORD_STEM = _prereg.ALIGNMENT_RECORD_STEM
_REQUIRED_ALIGNMENT_PASS_RULE = _prereg._REQUIRED_ALIGNMENT_PASS_RULE
_REQUIRED_ALIGNMENT_SEARCH_RULE = _prereg._REQUIRED_ALIGNMENT_SEARCH_RULE


# --- Canonical values for the two exact-equality-guarded rule strings above -------------------
# This module owns the meaning of ALIGNMENT_PASS_RULE and ALIGNMENT_SEARCH_RULE (it implements
# alignment_verdict, the function whose behaviour they describe), so it also owns the required
# canonical text 09-05's freeze must copy verbatim, mirroring linear_probe.py's
# SEED_HANDLING_RULE idiom (an exact-equality guard, never a truthiness check) in spirit.


_REQUIRED_CONSTANTS = (
    "PHYSICS_REPO", "PHYSICS_CONFIG", "PHYSICS_PARQUET_PATH", "PHYSICS_COLUMN",
    "EXPECTED_N_PHYSICS_ROWS", "EMBEDDING_NORMALIZATION",
    "LABEL_REPO", "LABEL_REVISION", "LABEL_SPLIT", "LABEL_N_SHARDS", "LABEL_SHARD_ORDER_RULE",
    "LABEL_COLUMN_MAP", "LABEL_COLUMN_MAP_PROVENANCE", "PRIMARY_LABEL", "SECONDARY_LABELS",
    "SECONDARY_LABELS_ARE_NON_GATING", "EXCLUDED_LABELS", "EXCLUDED_LABELS_RULE",
    "SENTINEL_VALUES",
    "ALIGNMENT_LABEL", "ALIGNMENT_SHIFT_SET", "ALIGNMENT_N_PERMUTATIONS",
    "ALIGNMENT_PERMUTATION_SEED", "ALIGNMENT_MARGIN_R2", "ALIGNMENT_PASS_RULE",
    "ALIGNMENT_SEARCH_RULE", "ALIGNMENT_ASSUMED_OFFSET",
    "HF_CACHE_ENV_VARS", "MANIFEST_RECORD_STEM", "ALIGNMENT_RECORD_STEM",
)


def _is_unset(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    if isinstance(value, (tuple, list)) and len(value) == 0:
        return True
    if isinstance(value, dict) and len(value) == 0:
        return True
    return False


def assert_preregistered() -> None:
    """Raise ``RuntimeError`` on the FIRST unset entry of :data:`_REQUIRED_CONSTANTS`, checked
    in declaration order, one check per constant, mirroring ``linear_probe.py``'s
    per-constant-message idiom rather than ``crossmodal_curvature.py``'s collect-then-raise
    shape. ``None``, an empty tuple/list, an empty dict and an empty-or-whitespace-only string
    are all treated as UNSET.

    Once every constant above is non-empty, two additional checks fire by EXACT STRING
    EQUALITY, never by truthiness (copying ``linear_probe.py``'s ``SEED_HANDLING_RULE`` idiom in
    spirit): ``ALIGNMENT_PASS_RULE`` must equal :data:`_REQUIRED_ALIGNMENT_PASS_RULE` and
    ``ALIGNMENT_SEARCH_RULE`` must equal :data:`_REQUIRED_ALIGNMENT_SEARCH_RULE`; a reworded
    rule string fails this guard even though it is non-empty.
    """
    g = globals()
    for name in _REQUIRED_CONSTANTS:
        if name not in g:
            raise RuntimeError(f"assert_preregistered: {name} is absent from physics_labels.")
        value = g[name]
        if _is_unset(value):
            raise RuntimeError(
                f"assert_preregistered: {name}={value!r} is UNSET. No Physics number may be "
                "computed before the freeze (D9-18)."
            )

    if g["ALIGNMENT_PASS_RULE"] != _REQUIRED_ALIGNMENT_PASS_RULE:
        raise RuntimeError(
            f"assert_preregistered: ALIGNMENT_PASS_RULE={g['ALIGNMENT_PASS_RULE']!r} does not "
            f"equal the required text {_REQUIRED_ALIGNMENT_PASS_RULE!r}."
        )
    if g["ALIGNMENT_SEARCH_RULE"] != _REQUIRED_ALIGNMENT_SEARCH_RULE:
        raise RuntimeError(
            f"assert_preregistered: ALIGNMENT_SEARCH_RULE={g['ALIGNMENT_SEARCH_RULE']!r} does "
            f"not equal the required text {_REQUIRED_ALIGNMENT_SEARCH_RULE!r}."
        )


# =============================================================================================
# Compute functions. Pure, no file I/O of their own (callers do the parquet/HF reads), and no
# defaults on any pre-registered parameter; a default is how a pre-registered value gets
# inherited by accident instead of chosen explicitly at every call site.
# =============================================================================================

# Assumed OOF fold count used only to size the "not a vacuous alignment" finite-row floor below
# It is a structural sanity floor, not a pre-registered scientific parameter.
_ALIGNMENT_ASSUMED_FOLD_COUNT = 5


from curvyprobes.data.labels import assert_expected_rows, mask_sentinels, resolve_hf_cache_dir, shifted_pairing  # noqa: E402,F401  (P3 step 7)


from curvyprobes.data import labels as _labels  # noqa: E402  (P3 step 7)


def canonical_label(table: Any, name: str, column_map: Dict[str, str], sentinels: Any) -> np.ndarray:
    """Adapter (P3 step 7): LABEL_REVISION, named in the error message, read at call time."""
    return _labels.canonical_label(table, name, column_map, sentinels, LABEL_REVISION)


def alignment_r2_curve(
    X: np.ndarray,
    y: np.ndarray,
    shifts: Any,
    n_permutations: int,
    permutation_seed: int,
    oof_fn: Any,
) -> List[Dict[str, Any]]:
    """The D9-06/07 row-alignment R2 curve. ``oof_fn`` is a REQUIRED callable parameter taking
    ``(X, y)`` and returning the out-of-fold prediction array, so this module never imports the
    sibling Phase 9 statistics module and the two modules stay acyclic.

    For each shift in ``shifts`` (evaluated and recorded in the given order, shift 0 first)
    build ``y_shifted = y[shifted_pairing(n, shift)]``, drop rows where ``y_shifted`` is NaN,
    call ``oof_fn``, and record ``{"alignment": "shift", "shift": int, "r2": float,
    "n_finite": int}``. Then for ``n_permutations`` draws from
    ``np.random.default_rng(permutation_seed)`` record the same 4-field shape with
    ``"alignment": "permutation"`` and the draw index under ``"draw"`` in place of ``"shift"``.

    Raises ``ValueError`` when ``shifts`` is empty; an empty shift set must never yield a
    vacuous PASS. Raises ``ValueError`` when any alignment leaves fewer finite rows than five
    times the assumed OOF fold count (a structural sanity floor, not a pre-registered value)."""
    shifts = list(shifts)
    if len(shifts) == 0:
        raise ValueError(
            "alignment_r2_curve: shifts must be non-empty -- an empty shift set must never "
            "yield a vacuous PASS."
        )
    X = np.asarray(X, dtype=np.float64)
    y_full = np.asarray(y, dtype=np.float64).ravel()
    n = X.shape[0]
    if y_full.shape[0] != n:
        raise ValueError(
            f"alignment_r2_curve: X has {n} rows but y has {y_full.shape[0]} rows."
        )

    min_finite = 5 * _ALIGNMENT_ASSUMED_FOLD_COUNT

    def _one_row(kind: str, label: int, y_variant: np.ndarray) -> Dict[str, Any]:
        finite = np.isfinite(y_variant)
        n_finite = int(finite.sum())
        if n_finite < min_finite:
            raise ValueError(
                f"alignment_r2_curve: alignment {kind}={label} leaves {n_finite} finite rows, "
                f"fewer than the {min_finite}-row floor (5x the assumed OOF fold count)."
            )
        X_f = X[finite]
        y_f = y_variant[finite]
        y_hat = np.asarray(oof_fn(X_f, y_f), dtype=np.float64).ravel()
        ss_res = float(np.sum((y_f - y_hat) ** 2))
        ss_tot = float(np.sum((y_f - y_f.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")
        return {"r2": r2, "n_finite": n_finite}

    curve: List[Dict[str, Any]] = []
    for shift in shifts:
        y_shifted = y_full[shifted_pairing(n, shift)]
        result = _one_row("shift", int(shift), y_shifted)
        curve.append(
            {"alignment": "shift", "shift": int(shift), "r2": result["r2"], "n_finite": result["n_finite"]}
        )

    rng = np.random.default_rng(permutation_seed)
    for draw_idx in range(n_permutations):
        perm = rng.permutation(n)
        y_perm = y_full[perm]
        result = _one_row("permutation", draw_idx, y_perm)
        curve.append(
            {"alignment": "permutation", "draw": int(draw_idx), "r2": result["r2"], "n_finite": result["n_finite"]}
        )

    return curve


def alignment_verdict(curve: List[Dict[str, Any]], margin: float) -> Dict[str, Any]:
    """``passed`` is ``gap > margin`` using a STRICT ``>`` (a gap exactly equal to the margin
    FAILS, mirroring ``subsample.ALIGNMENT_MARGIN_Z``'s own documented strict comparison).
    ``clearing_alignments`` lists every non-zero shift whose OWN gap over the remaining maximum
    (every other shift row's r2) clears ``margin`` (the input D9-08's SEARCH branch reads).
    Raise ``ValueError`` when ``curve`` contains no shift-0 row."""
    shift_rows = [row for row in curve if row.get("alignment") == "shift"]
    zero_rows = [row for row in shift_rows if row["shift"] == 0]
    if not zero_rows:
        raise ValueError("alignment_verdict: curve contains no shift-0 row.")
    r2_shift0 = zero_rows[0]["r2"]

    other_rows = [row for row in shift_rows if row["shift"] != 0]
    if other_rows:
        best_other_row = max(other_rows, key=lambda row: row["r2"])
        best_other_alignment = best_other_row["shift"]
        best_other_r2 = best_other_row["r2"]
    else:
        best_other_alignment = None
        best_other_r2 = float("-inf")

    gap = r2_shift0 - best_other_r2
    passed = gap > margin

    clearing_alignments = []
    for row in other_rows:
        remaining = [r["r2"] for r in shift_rows if r is not row]
        remaining_max = max(remaining) if remaining else float("-inf")
        if row["r2"] - remaining_max > margin:
            clearing_alignments.append(row["shift"])
    clearing_alignments = sorted(clearing_alignments)

    return {
        "r2_shift0": r2_shift0,
        "best_other_alignment": best_other_alignment,
        "best_other_r2": best_other_r2,
        "gap": gap,
        "passed": bool(passed),
        "clearing_alignments": clearing_alignments,
    }


# =============================================================================================
# Loaders do real HuggingFace reads. Every pre-registered value below (the parquet path/column
# for the embeddings side; the repo/revision/split/shard-count for the label side) defaults to
# reading the module-level UNSET constant, and every one of these three functions therefore
# cannot run to completion before the 09-05 freeze fills them, UNLESS the caller supplies an
# explicit override (the pre-freeze `--mode manifest` path 09_row_alignment_proof_run.py adds).
# =============================================================================================


from curvyprobes.data.labels import _HF_HOME_ENV_VAR, _hf_cache_env_override  # noqa: E402,F401  (P3 step 7)


def _shard_url(index: int) -> str:
    """Adapter (P3 step 7): the label-source globals read at call time."""
    return _labels.shard_url(index, LABEL_REPO, LABEL_REVISION, LABEL_SPLIT, LABEL_N_SHARDS)


def _require_label_source_constants() -> None:
    """Raise ``RuntimeError`` naming the first UNSET label-source constant among
    ``LABEL_REPO``, ``LABEL_REVISION``, ``LABEL_SPLIT`` and ``LABEL_N_SHARDS``;
    :func:`load_label_table` and :func:`_shard_url` cannot resolve a shard URL before the
    freeze fills these (D9-18)."""
    for name in ("LABEL_REPO", "LABEL_REVISION", "LABEL_SPLIT", "LABEL_N_SHARDS"):
        value = globals()[name]
        if _is_unset(value):
            raise RuntimeError(
                f"_require_label_source_constants: {name}={value!r} is UNSET. No Physics "
                "number may be computed before the freeze (D9-18); see assert_preregistered."
            )


def load_physics_embeddings(
    parquet_path: Optional[str] = None,
    column: Optional[str] = None,
    expected_rows: Optional[int] = None,
    normalize: bool = True,
) -> Dict[str, Any]:
    """Adapter (P3 step 7): PHYSICS_PARQUET_PATH, PHYSICS_COLUMN, EXPECTED_N_PHYSICS_ROWS (which the domain flags of
    pfs, ns and rr assign) and cache.CACHE_DIR, read at call time."""
    return _embeddings.load_physics_embeddings(
        parquet_path if parquet_path is not None else PHYSICS_PARQUET_PATH,
        column if column is not None else PHYSICS_COLUMN,
        expected_rows if expected_rows is not None else EXPECTED_N_PHYSICS_ROWS,
        normalize, cache.CACHE_DIR)


def load_label_table(columns: Any, expected_rows: Optional[int] = None) -> Any:
    """Adapter (P3 step 7): the label-source guard and the expected-row default first, as before, then the package read
    with the label-source globals read at call time."""
    _require_label_source_constants()
    resolved_expected_rows = expected_rows if expected_rows is not None else EXPECTED_N_PHYSICS_ROWS
    if resolved_expected_rows is None:
        raise RuntimeError(
            "load_label_table: expected_rows was not supplied and EXPECTED_N_PHYSICS_ROWS is "
            "UNSET. No Physics number may be computed before the freeze (D9-18); see "
            "assert_preregistered."
        )
    return _labels.load_label_table(columns, resolved_expected_rows, LABEL_REPO, LABEL_REVISION, LABEL_SPLIT,
                                    LABEL_N_SHARDS)


def label_missingness_report(
    table: Any, column_map: Dict[str, str], sentinels: Any
) -> Dict[str, Dict[str, Any]]:
    """Counts only: no mean, no variance, no correlation, no regression (D9-18's manifest-mode
    prohibition; this is the evidence 09-04's blocking checkpoint reads, and dataset metadata
    is not a Physics number).

    For every canonical name in ``column_map``, resolves the raw column (raising ``KeyError``
    naming the canonical name and the raw column when it is absent from ``table``), and reports
    ``{"raw_column", "n_total", "n_finite_raw", "n_sentinel", "n_finite_masked",
    "fraction_finite"}``. ``n_finite_raw`` counts finite entries BEFORE sentinel masking;
    ``n_sentinel`` counts entries equal to any of ``sentinels``; ``n_finite_masked`` counts
    finite entries after :func:`mask_sentinels`. A column that is entirely sentinel reports
    ``n_finite_masked == 0`` rather than raising, so the manifest can record the fact."""
    sentinel_list = list(sentinels)
    sentinel_arr = np.asarray(sentinel_list, dtype=np.float64) if sentinel_list else None

    report: Dict[str, Dict[str, Any]] = {}
    for canonical_name, raw_column in column_map.items():
        columns = getattr(table, "columns", None)
        has_column = (raw_column in columns) if columns is not None else (raw_column in table)
        if not has_column:
            raise KeyError(
                f"label_missingness_report: canonical name={canonical_name!r} resolves to raw "
                f"column={raw_column!r}, which is absent from the table."
            )
        values = np.asarray(table[raw_column], dtype=np.float64)
        n_total = int(values.shape[0])
        n_finite_raw = int(np.sum(np.isfinite(values)))
        n_sentinel = int(np.sum(np.isin(values, sentinel_arr))) if sentinel_arr is not None else 0
        n_finite_masked = int(np.sum(np.isfinite(mask_sentinels(values, sentinels))))
        report[canonical_name] = {
            "raw_column": raw_column,
            "n_total": n_total,
            "n_finite_raw": n_finite_raw,
            "n_sentinel": n_sentinel,
            "n_finite_masked": n_finite_masked,
            "fraction_finite": (n_finite_masked / n_total) if n_total > 0 else 0.0,
        }
    return report
