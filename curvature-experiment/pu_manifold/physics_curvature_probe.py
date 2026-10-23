"""Phase 9 curvature-conditioned label-decodability statistics module: the pre-registration
constants block, its guard, the OOF ridge wrapper, the anchor draw, the radial/tangential
decomposition, the 3-control partial Spearman, the Freedman-Lane null, and the verdict rules.

**This module adds; it does not edit.** ``pu_manifold/crossmodal_curvature.py``
(Phase 7, sealed) and ``density_stratified_null.py`` (Phase 07.1, sealed; now archived)
are never imported for a gating VALUE here; every constant this module needs is a fresh
top-level literal, declared even where the value is identical to Phase 7's own (D_SWEEP,
AE_IN_DIM, AE_HIDDEN, AE_ACTIVATION, TRAIN_CFG, SPLIT_SEED, HOLDOUT_FRACTION,
CURVATURE_SOURCE_FUNCTION, CURVATURE_CONVENTION all happen to coincide with Phase 7's, and are
still re-declared fresh here). This module MAY import pure functions from those and other
sealed modules (``crossmodal_curvature.split_indices``, ``subsample.draw_row_indices``,
``subsample.l2_normalize``, ``cross_split_curvature.partial_spearman``,
``density_stratified_null.density_strata`` (archived), ``linear_probe.fit_probe``/``predict_probe``,
``decoder_curvature.plain_decoder_curvature``); it is only the pre-registered VALUES that must
never cross a freeze boundary.

**The constants below are UNSET in this commit.** Every one is ``None`` (scalar), ``()``
(tuple), ``""`` (rule string) or ``{}`` (mapping) until Phase 9's single freeze commit (09-05,
D9-18) fills them, with one deliberate exception: ``SWISS_ROLL_APPLICABILITY_RULE`` is filled
NOW, because it is a non-gating declarative fact about this phase's own methodology (it produces
no Physics number and gates nothing), not a value the freeze adjudicates, the same status
``DIAGNOSTICS_ARE_NON_GATING = True`` has in ``crossmodal_curvature.py`` from that module's own
first commit. :func:`assert_preregistered` still validates it is well-formed as part of the
same sweep, so a future accidental un-set would still be caught.

Any later edit to a gating constant after a Physics number exists anywhere in the tree is a
pre-registration BREACH; the only remedy is a fresh freeze and a full re-run, never a silent
fix. This module imports **no torch anywhere**, so the freeze guard stays importable without the
training stack and the test suite stays fast; the training stack lives in the runner
(``09_physics_curvature_run.py``), exactly as ``07_crossmodal_curvature_run.py`` already does
with its own ``fit_and_field``.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import cache
from . import cross_split_curvature
from . import crossmodal_curvature
from . import linear_probe
from . import subsample

# =============================================================================================
# Constants, UNSET in this commit except SWISS_ROLL_APPLICABILITY_RULE (see module docstring).
# Filled by Phase 9's single freeze commit (09-05, D9-18).
# =============================================================================================


from curvyprobes.config import prereg_stats as _prereg  # noqa: E402  (P3 step 4)

# copies of config/prereg_stats.py (P3 step 4); dicts are fresh objects, so pcp/pl assignments stay local
K_NEIGHBOURS = _prereg.K_NEIGHBOURS
NEIGHBOURHOOD_RATIO_RULE = _prereg.NEIGHBOURHOOD_RATIO_RULE
N_ANCHORS = _prereg.N_ANCHORS
ANCHOR_DRAW_SEED = _prereg.ANCHOR_DRAW_SEED
ANCHOR_POOL = _prereg.ANCHOR_POOL
ANCHOR_POOL_RULE = _prereg.ANCHOR_POOL_RULE
SPLIT_SEED = _prereg.SPLIT_SEED
HOLDOUT_FRACTION = _prereg.HOLDOUT_FRACTION
AE_IN_DIM = _prereg.AE_IN_DIM
AE_HIDDEN = _prereg.AE_HIDDEN
AE_ACTIVATION = _prereg.AE_ACTIVATION
MAX_EPOCHS = _prereg.MAX_EPOCHS
TORCH_INIT_SEED = _prereg.TORCH_INIT_SEED
TRAIN_CFG = dict(_prereg.TRAIN_CFG)
CURVATURE_SOURCE_FUNCTION = _prereg.CURVATURE_SOURCE_FUNCTION
CURVATURE_CONVENTION = _prereg.CURVATURE_CONVENTION
D_SWEEP = _prereg.D_SWEEP
FIT_QUALITY_KEYS = _prereg.FIT_QUALITY_KEYS
INSTRUMENT_FIDELITY_RANGE_D16 = _prereg.INSTRUMENT_FIDELITY_RANGE_D16
INSTRUMENT_FIDELITY_RANGE_D20 = _prereg.INSTRUMENT_FIDELITY_RANGE_D20
INSTRUMENT_FIDELITY_RANGE_D25 = _prereg.INSTRUMENT_FIDELITY_RANGE_D25
INSTRUMENT_FIDELITY_D32_RULE = _prereg.INSTRUMENT_FIDELITY_D32_RULE
CURVATURE_FIELD_FOR_VERDICT = _prereg.CURVATURE_FIELD_FOR_VERDICT
H_NORM_IS_NON_GATING = _prereg.H_NORM_IS_NON_GATING
RADIAL_DECOMPOSITION_RULE = _prereg.RADIAL_DECOMPOSITION_RULE
DECODER_IMAGE_PROJECTION = _prereg.DECODER_IMAGE_PROJECTION
DECODER_IMAGE_PROJECTION_RULE = _prereg.DECODER_IMAGE_PROJECTION_RULE
MIN_IMAGE_NORM = _prereg.MIN_IMAGE_NORM
ALPHA_RIDGE = _prereg.ALPHA_RIDGE
ALPHA_GRID = _prereg.ALPHA_GRID
ALPHA_SELECTION_RULE = _prereg.ALPHA_SELECTION_RULE
N_OOF_FOLDS = _prereg.N_OOF_FOLDS
OOF_FOLD_SEED = _prereg.OOF_FOLD_SEED
OOF_IMPLEMENTATION_RULE = _prereg.OOF_IMPLEMENTATION_RULE
LOCAL_R2_RULE = _prereg.LOCAL_R2_RULE
MIN_FINITE_NEIGHBOURS = _prereg.MIN_FINITE_NEIGHBOURS
CONTROLS = _prereg.CONTROLS
VERDICT_STATISTIC = _prereg.VERDICT_STATISTIC
RAW_RHO_IS_NON_GATING = _prereg.RAW_RHO_IS_NON_GATING
STRATIFIED_NULL_IS_NON_GATING = _prereg.STRATIFIED_NULL_IS_NON_GATING
STRATIFICATION_FIELD = _prereg.STRATIFICATION_FIELD
STRATA_GRID = _prereg.STRATA_GRID
STRATIFIED_NULL_DRAWS = _prereg.STRATIFIED_NULL_DRAWS
STRATIFIED_NULL_SEED = _prereg.STRATIFIED_NULL_SEED
N_PERMUTATIONS = _prereg.N_PERMUTATIONS
PERMUTATION_SEED = _prereg.PERMUTATION_SEED
NULL_CONSTRUCTION_RULE = _prereg.NULL_CONSTRUCTION_RULE
FWER_ALPHA = _prereg.FWER_ALPHA
P_VALUE_FLOOR_RULE = _prereg.P_VALUE_FLOOR_RULE
N_BOOTSTRAP = _prereg.N_BOOTSTRAP
BOOTSTRAP_SEED = _prereg.BOOTSTRAP_SEED
BOOTSTRAP_RULE = _prereg.BOOTSTRAP_RULE
REPORT_BOTH_NULLS_UNCONDITIONALLY = _prereg.REPORT_BOTH_NULLS_UNCONDITIONALLY
VERDICT_RULE = _prereg.VERDICT_RULE
VERDICT_VALUES = _prereg.VERDICT_VALUES
PER_D_VERDICT_VALUES = _prereg.PER_D_VERDICT_VALUES
VERDICT_SENTENCE_RULE = _prereg.VERDICT_SENTENCE_RULE
REPORTING_BLOCK_ROWS = _prereg.REPORTING_BLOCK_ROWS
REPORTING_BLOCK_RULE = _prereg.REPORTING_BLOCK_RULE
POSITIVE_CONTROL_TARGET_RHOS = _prereg.POSITIVE_CONTROL_TARGET_RHOS
POSITIVE_CONTROL_SEED = _prereg.POSITIVE_CONTROL_SEED
POSITIVE_CONTROL_RULE = _prereg.POSITIVE_CONTROL_RULE
SHUFFLED_LABEL_REPEATS = _prereg.SHUFFLED_LABEL_REPEATS
SHUFFLED_LABEL_SEED = _prereg.SHUFFLED_LABEL_SEED
SHUFFLED_LABEL_RULE = _prereg.SHUFFLED_LABEL_RULE
SEED_HANDLING_RULE = _prereg.SEED_HANDLING_RULE
TORCH_INIT_SEEDS_WAVE_B = _prereg.TORCH_INIT_SEEDS_WAVE_B
SEED_VERDICT_COMBINATION_RULE = _prereg.SEED_VERDICT_COMBINATION_RULE
WAVE_B_TRIGGER_RULE = _prereg.WAVE_B_TRIGGER_RULE
PREREGISTRATION_FREEZE_RULE = _prereg.PREREGISTRATION_FREEZE_RULE
RECORD_STEM = _prereg.RECORD_STEM
RECORD_LOCATION_RULE = _prereg.RECORD_LOCATION_RULE
OUTPUT_ROOT_ENV_VAR = _prereg.OUTPUT_ROOT_ENV_VAR
EXECUTION_HOST_RULE = _prereg.EXECUTION_HOST_RULE
SWISS_ROLL_APPLICABILITY_RULE = _prereg.SWISS_ROLL_APPLICABILITY_RULE
_REQUIRED_SEED_HANDLING_RULE = _prereg._REQUIRED_SEED_HANDLING_RULE
_REQUIRED_CURVATURE_FIELD_FOR_VERDICT = _prereg._REQUIRED_CURVATURE_FIELD_FOR_VERDICT
_REQUIRED_ALPHA_SELECTION_RULE = _prereg._REQUIRED_ALPHA_SELECTION_RULE
_REQUIRED_OOF_IMPLEMENTATION_RULE = _prereg._REQUIRED_OOF_IMPLEMENTATION_RULE
_REQUIRED_NULL_CONSTRUCTION_RULE = _prereg._REQUIRED_NULL_CONSTRUCTION_RULE
_REQUIRED_DECODER_IMAGE_PROJECTION_RULE = _prereg._REQUIRED_DECODER_IMAGE_PROJECTION_RULE


# --- Canonical values for the five exact-equality-guarded rule strings above -------------------
# This module owns the meaning of each of these five rule strings (it implements the behaviour
# each one describes), so it also owns the required canonical text 09-05's freeze must copy
# verbatim (linear_probe.py's SEED_HANDLING_RULE idiom, applied here to five constants rather
# than one).


_REQUIRED_CONSTANTS = (
    "K_NEIGHBOURS", "NEIGHBOURHOOD_RATIO_RULE", "N_ANCHORS", "ANCHOR_DRAW_SEED", "ANCHOR_POOL",
    "ANCHOR_POOL_RULE", "SPLIT_SEED", "HOLDOUT_FRACTION", "AE_IN_DIM", "AE_HIDDEN",
    "AE_ACTIVATION", "MAX_EPOCHS", "TORCH_INIT_SEED", "TRAIN_CFG", "CURVATURE_SOURCE_FUNCTION",
    "CURVATURE_CONVENTION", "D_SWEEP", "FIT_QUALITY_KEYS", "INSTRUMENT_FIDELITY_RANGE_D16",
    "INSTRUMENT_FIDELITY_RANGE_D20", "INSTRUMENT_FIDELITY_RANGE_D25",
    "INSTRUMENT_FIDELITY_D32_RULE", "CURVATURE_FIELD_FOR_VERDICT", "H_NORM_IS_NON_GATING",
    "RADIAL_DECOMPOSITION_RULE", "DECODER_IMAGE_PROJECTION", "DECODER_IMAGE_PROJECTION_RULE",
    "MIN_IMAGE_NORM", "ALPHA_RIDGE", "ALPHA_GRID",
    "ALPHA_SELECTION_RULE", "N_OOF_FOLDS", "OOF_FOLD_SEED", "OOF_IMPLEMENTATION_RULE",
    "LOCAL_R2_RULE", "MIN_FINITE_NEIGHBOURS", "CONTROLS", "VERDICT_STATISTIC",
    "RAW_RHO_IS_NON_GATING", "STRATIFIED_NULL_IS_NON_GATING", "STRATIFICATION_FIELD",
    "STRATA_GRID", "STRATIFIED_NULL_DRAWS", "STRATIFIED_NULL_SEED", "N_PERMUTATIONS",
    "PERMUTATION_SEED", "NULL_CONSTRUCTION_RULE", "FWER_ALPHA", "P_VALUE_FLOOR_RULE",
    "N_BOOTSTRAP", "BOOTSTRAP_SEED", "BOOTSTRAP_RULE", "REPORT_BOTH_NULLS_UNCONDITIONALLY",
    "VERDICT_RULE", "VERDICT_VALUES", "PER_D_VERDICT_VALUES", "VERDICT_SENTENCE_RULE",
    "REPORTING_BLOCK_ROWS", "REPORTING_BLOCK_RULE", "POSITIVE_CONTROL_TARGET_RHOS",
    "POSITIVE_CONTROL_SEED", "POSITIVE_CONTROL_RULE", "SHUFFLED_LABEL_REPEATS",
    "SHUFFLED_LABEL_SEED", "SHUFFLED_LABEL_RULE", "SEED_HANDLING_RULE",
    "TORCH_INIT_SEEDS_WAVE_B", "SEED_VERDICT_COMBINATION_RULE", "WAVE_B_TRIGGER_RULE",
    "PREREGISTRATION_FREEZE_RULE", "RECORD_STEM", "RECORD_LOCATION_RULE",
    "OUTPUT_ROOT_ENV_VAR", "EXECUTION_HOST_RULE", "SWISS_ROLL_APPLICABILITY_RULE",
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
    in declaration order, one check per constant. ``None``, an empty tuple/list, an empty
    dict and an empty-or-whitespace-only string are all treated as UNSET.

    Once every constant is non-empty, six additional checks fire by EXACT STRING EQUALITY,
    never by truthiness: ``SEED_HANDLING_RULE``, ``CURVATURE_FIELD_FOR_VERDICT``,
    ``ALPHA_SELECTION_RULE``, ``OOF_IMPLEMENTATION_RULE``, ``NULL_CONSTRUCTION_RULE`` and
    (Amendment 01) ``DECODER_IMAGE_PROJECTION_RULE`` must each equal this module's own required
    canonical text; a reworded rule string fails the guard even though it is non-empty.
    ``DECODER_IMAGE_PROJECTION`` must equal the literal ``"sphere"``."""
    g = globals()
    for name in _REQUIRED_CONSTANTS:
        if name not in g:
            raise RuntimeError(
                f"assert_preregistered: {name} is absent from physics_curvature_probe."
            )
        value = g[name]
        if _is_unset(value):
            raise RuntimeError(
                f"assert_preregistered: {name}={value!r} is UNSET. No Physics number may be "
                "computed before the freeze (D9-18)."
            )

    _equality_checks = (
        ("SEED_HANDLING_RULE", _REQUIRED_SEED_HANDLING_RULE),
        ("CURVATURE_FIELD_FOR_VERDICT", _REQUIRED_CURVATURE_FIELD_FOR_VERDICT),
        ("ALPHA_SELECTION_RULE", _REQUIRED_ALPHA_SELECTION_RULE),
        ("OOF_IMPLEMENTATION_RULE", _REQUIRED_OOF_IMPLEMENTATION_RULE),
        ("NULL_CONSTRUCTION_RULE", _REQUIRED_NULL_CONSTRUCTION_RULE),
        ("DECODER_IMAGE_PROJECTION_RULE", _REQUIRED_DECODER_IMAGE_PROJECTION_RULE),
    )
    for name, required in _equality_checks:
        if g[name] != required:
            raise RuntimeError(
                f"assert_preregistered: {name}={g[name]!r} does not equal the required text "
                f"{required!r}."
            )
    if g["CURVATURE_CONVENTION"] != "trace":
        raise RuntimeError(
            f"assert_preregistered: CURVATURE_CONVENTION={g['CURVATURE_CONVENTION']!r} does "
            'not equal "trace".'
        )
    if g["DECODER_IMAGE_PROJECTION"] != "sphere":
        raise RuntimeError(
            f"assert_preregistered: DECODER_IMAGE_PROJECTION={g['DECODER_IMAGE_PROJECTION']!r} "
            'does not equal "sphere" (Amendment 01).'
        )


# =============================================================================================
# Compute functions. Pure, no torch import anywhere in this module. Every parameter this phase
# pre-registers is an explicit argument; no defaults on any pre-registered parameter.
# =============================================================================================


from curvyprobes.storage import paths as _paths  # noqa: E402  (P3 step 6)


def resolve_output_root() -> Path:
    """Adapter (P3 step 6): storage.paths.output_root with this module's OUTPUT_ROOT_ENV_VAR and cache.CACHE_DIR, both
    read at call time."""
    return _paths.output_root(cache.CACHE_DIR, OUTPUT_ROOT_ENV_VAR)


def _assert_inside_output_root(path: Any) -> None:
    """Phase-9-owned containment guard mirroring ``cache._assert_inside_cache``'s logic against
    :func:`resolve_output_root`; raises ``ValueError`` naming both resolved paths. Written here
    rather than reused so no sealed module is touched."""
    root = resolve_output_root().resolve()
    resolved = Path(path).resolve()
    if root not in resolved.parents and resolved != root:
        raise ValueError(
            f"Refusing to use path outside the output root: {resolved} is not inside {root}."
        )


def record_path(stem: str, ext: str) -> Path:
    """``resolve_output_root() / f"{stem}.{ext}"``, containment-checked."""
    path = resolve_output_root() / f"{stem}.{ext}"
    _assert_inside_output_root(path)
    return path


from curvyprobes.probes.ridge import oof_ridge_predictions  # noqa: E402,F401  (P3 step 5)


from curvyprobes.data.sampling import anchor_indices  # noqa: E402,F401  (P3 step 5)


from curvyprobes.probes.panels import knn_panel, local_r2_panel  # noqa: E402,F401  (P3 step 5)


from curvyprobes.geometry.algebra import decompose_radial_tangential  # noqa: E402,F401  (P3 step 5)


from curvyprobes.stats import controlled_partial, freedman_lane_y, p_value_from_null, permutation_fwer  # noqa: E402,F401  (P3 step 5)


def per_d_verdict(rho: float, p_fwer: float, fwer_alpha: float) -> str:
    """Returns the first entry of :data:`PER_D_VERDICT_VALUES` when ``rho < 0.0`` AND
    ``p_fwer < fwer_alpha`` using STRICT comparisons on both (a rho of exactly 0.0 is not
    negative; a p exactly equal to the level does not clear), otherwise the second. Raises
    ``ValueError`` on a non-finite ``rho``."""
    if not np.isfinite(rho):
        raise ValueError(f"per_d_verdict: rho={rho} is not finite.")
    if rho < 0.0 and p_fwer < fwer_alpha:
        return PER_D_VERDICT_VALUES[0]
    return PER_D_VERDICT_VALUES[1]


def phase_verdict(per_d_map: Dict[int, str]) -> str:
    """Every ``d`` fired gives ``VERDICT_VALUES[0]`` (the "every d" value), at least one but not
    all gives ``VERDICT_VALUES[1]`` (the "subset of d" value), none gives ``VERDICT_VALUES[2]``
    (the "does not replicate" value), and an empty map gives ``VERDICT_VALUES[2]`` rather than
    absent. Never prints or returns a pooled headline number."""
    if not per_d_map:
        return VERDICT_VALUES[2]
    fired_flag = PER_D_VERDICT_VALUES[0]
    entries = list(per_d_map.values())
    fired = [v for v in entries if v == fired_flag]
    if len(fired) == len(entries):
        return VERDICT_VALUES[0]
    if len(fired) > 0:
        return VERDICT_VALUES[1]
    return VERDICT_VALUES[2]
