"""Probe-facing curvature on the Physics anchors: <w_N, II> from the decoder instrument against local R^2.

PURPOSE. Supplement 05 showed, on the adjudication fixture with exact geometry, that the
curvature a global linear readout pays for is the second fundamental form seen from the probe's
normal direction, ``<w_N, II>`` (the intrinsic Hessian of ``w.x`` restricted to the manifold), and
that its sealed three-control partial against local R^2 is stable at -0.74 to -0.80 across
samplings where ``||H_tan||``'s partial swings from -0.29 to +0.26. The production instrument
does not output that quantity. This runner computes it on the real Physics anchors:

  decoder    : II = P_N D^2F at the anchor's latent code, by autodiff of the Amendment 01
               sphere-projected decoder (the frozen fit protocol, one fit per d).

Probe weights ``w`` are a whole-data ridge at the frozen alpha on the finite rows of each label;
the outcome, anchors, k-NN panel, out-of-fold local R^2 and the three sealed controls are the
production pipeline's own calls. Beside the sealed controls, the multi-scale radius control of
Supplement 04 (log r_k at k in {16, 64, 256, 1024, 2048}, read from the same k=2048 panel) is
reported.

COLUMNS per anchor: ``H_tan_norm`` (sealed verdict field, reference), ``pf_curv_dec`` =
|<w_N, II>|_g, ``pf_trace_tan_dec`` = <w_N, H_tan>, ``pf_trace_rad_dec`` = H_rad <w_N, x>,
``bias_sq`` = (y - yhat_oof)^2 at the anchor. Each column gets raw Spearman, the sealed partial,
the multi-scale partial, and its coupling with log radius and with ||H_tan||.

NOT PRE-REGISTERED, GATES NOTHING. Writes only to its own record and to
``<output root>/probe-facing/`` (per-d npz of J, D^2F and image at the anchors, float32).

Usage:
    python curvature-experiment/runners/09_physics_probe_facing_run.py --mode smoke --threads 8
    EFFDIM_09_OUTPUT_ROOT=... HF_HOME=... python curvature-experiment/runners/09_physics_probe_facing_run.py \\
        --mode physics --d-values 16,20 --threads 16
"""

import importlib.util
import os
import sys
from pathlib import Path

DIAGNOSTICS_ROOT = Path(__file__).resolve().parent
NOTEBOOK_ROOT = DIAGNOSTICS_ROOT.parent
_ADJ_PATH = DIAGNOSTICS_ROOT / "09_instrument_adjudication_run.py"
_spec = importlib.util.spec_from_file_location("instrument_adjudication_run", _ADJ_PATH)
adj = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(adj)          # loads the production runner first (threads cap)
runner = adj.runner

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from typing import Any, Dict, List  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from torch.func import hessian, jacfwd, jacrev, vmap  # noqa: E402

from pu_manifold import cae, chart_curvature, crossmodal_curvature, decoder_curvature  # noqa: E402
from pu_manifold import physics_curvature_probe as pcp  # noqa: E402
from pu_manifold import physics_labels as pl  # noqa: E402


from curvyprobes.experiments import probe_facing as _experiment  # noqa: E402  (P3 step 10)
from curvyprobes.experiments.probe_facing import DEFAULT_RECORD_PATH, EXPERIMENT, PRODUCTION_STEMS, build_parser  # noqa: E402,F401  (P3 step 10)


MULTISCALE_KS = (16, 64, 256, 1024, 2048)
DEC_COLUMNS = ("H_tan_norm", "pf_curv_dec", "pf_trace_tan_dec", "pf_trace_rad_dec", "bias_sq")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append(row: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row, default=float) + "\n")


from curvyprobes.stats import partial_row, spearman_finite as _spearman  # noqa: E402,F401  (P3 step 8)


# --- decoder: fit, then J and D^2F at the anchors ---------------------------------------------


from curvyprobes.config.schema import AEConfig, SplitConfig, TrainConfig  # noqa: E402  (P3 step 9)
from curvyprobes.models import fit as _fit  # noqa: E402  (P3 step 9)


def fit_decoder(X: np.ndarray, d: int, in_dim: int, max_epochs: int, device: str = "cpu") -> Dict[str, Any]:
    """Adapter (P3 step 9): the configuration built from the pcp globals at call time (pfs --fit-seed/--hidden and
    tf's per-seed init seed assign them before calling)."""
    return _fit.fit_decoder(X, d, in_dim, max_epochs, device,
                            ae=AEConfig(hidden=pcp.AE_HIDDEN, activation=pcp.AE_ACTIVATION,
                                        torch_init_seed=pcp.TORCH_INIT_SEED, train=TrainConfig(**pcp.TRAIN_CFG)),
                            split=SplitConfig(pcp.SPLIT_SEED, pcp.HOLDOUT_FRACTION),
                            projection=pcp.DECODER_IMAGE_PROJECTION)


from curvyprobes.geometry.decoder import decoder_geometry  # noqa: E402,F401  (P3 step 8)


from curvyprobes.geometry.algebra import metric_norms  # noqa: E402,F401  (P3 step 8)


from curvyprobes.probes.probe_facing import decoder_probe_facing  # noqa: E402,F401  (P3 step 8)


# --- data ----------------------------------------------------------------------------------------


from curvyprobes.data import labels as _labels  # noqa: E402  (P3 step 9)


def load_physics(args: argparse.Namespace) -> Dict[str, Any]:
    """Adapter (P3 step 9): the pl loaders (or the shims a runner installed in their place) and the pl and pcp
    attributes, read at call time."""
    return _labels.load_physics(args.labels, pl.load_physics_embeddings, pl.load_label_table, pl.LABEL_COLUMN_MAP,
                                pl.SENTINEL_VALUES, pl.ALIGNMENT_ASSUMED_OFFSET, pcp.AE_IN_DIM, pl.LABEL_REVISION)


from curvyprobes.fixtures import load_smoke  # noqa: E402,F401  (P3 step 9)


# --- main --------------------------------------------------------------------------------------


def main() -> None:
    """Entry (P3 step 10): experiments/probe_facing.py parses sys.argv and runs."""
    _experiment.main()


if __name__ == "__main__":
    main()
