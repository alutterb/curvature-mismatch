"""II rank: in how many independent normal directions does the decoder manifold bend?

PURPOSE. At each anchor the second fundamental form is a linear map from symmetric 2-tensors on the
tangent space (dimension m = d(d+1)/2, 136 at d = 16) into the normal space. A linear readout's
restriction to the manifold has Hessian <w_N, II>, so the set of Hessians a probe can produce at an
anchor is the image of II's transpose. If II has full rank m, some normal direction reproduces ANY
label Hessian there, and "the probe bends toward the label" is a matter of expressivity. If II's
spectrum is concentrated in a few directions, the manifold can only bend in a few ways, and whether
those ways match physical labels is an open question (the planned probe-free capacity test).

WHAT IS COMPUTED, per anchor, from the stored split-runner geometry (J, Hess, image at 512 anchors):
II = Hess - J g^-1 J^T Hess; an orthonormal tangent frame from J = QR (II_on = II(R^-1., R^-1.));
the in-sphere part II^S = II_on minus its radial component (on the unit sphere that component is
-delta_ij x_hat, checked and reported as radial_dev); II^S flattened to a D x m matrix whose
Frobenius norm equals the tensor's (off-diagonal entries times sqrt 2); its singular values.
Summaries: entropy effective rank, participation ratio, k90 / k99 (directions holding 90% / 99% of
the squared spectrum), condition number; and the same metrics for a Gaussian D x m matrix.

DECISION RULE (fixed here, before any number is printed), on the median over anchors per encoder:
  - "full":    k99 >= 0.9 m  -> capacity is trivially full; the probe-free capacity test is uninformative.
  - "low":     k90 <= m / 4  -> the manifold bends in few directions; the capacity test is informative.
  - otherwise "partial".

NOT PRE-REGISTERED FOR THE PAPER, GATES NOTHING.

Usage:
    python curvature-experiment/runners/12_ii_rank_run.py --root /path/to/data/EffDim/sweep-out \\
        --encoders vit_base,clip_base --d 16 --out /path/to/data/EffDim/ii-rank --threads 4
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path


def _set_threads(n: int) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(n)


if __name__ == "__main__":                       # before numpy loads its BLAS
    _t = sys.argv.index("--threads") + 1 if "--threads" in sys.argv else None
    _set_threads(int(sys.argv[_t]) if _t else 4)

import numpy as np  # noqa: E402


from curvyprobes.geometry.ii_spectrum import (  # noqa: E402,F401  (P3 step 8)
    CHUNK,
    FULL_FRAC,
    LOW_FRAC,
    ii_spectra,
    random_reference,
    run_encoder,
    spectrum_metrics,
    sym_flatten,
    verdict,
)


from curvyprobes.experiments import ii_rank as _experiment  # noqa: E402  (P3 step 10)


def main() -> None:
    """Entry (P3 step 10): experiments/ii_rank.py parses sys.argv and runs."""
    _experiment.main()


if __name__ == "__main__":
    main()
