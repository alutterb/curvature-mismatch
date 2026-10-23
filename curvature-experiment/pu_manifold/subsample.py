"""Seeded, row-alignment-safe subsampling of ``UniverseTBD/pu-embeddings``.

No object_id exists in this dataset, so row order is the only join between the paired
columns, so both are read off ONE sorted seeded index array in a single indexing pass;
two independent selections would silently break alignment. Only ``draw_row_indices`` and
``l2_normalize`` remain in this file; the PU loader (``load_subsample``) and its runtime
alignment proof (``assert_alignment``: structural check + permuted-null z-score) are archived
verbatim in ``archive/pu_manifold_trimmed/subsample.py``.
"""

from typing import Tuple

import numpy as np


from curvyprobes.data.sampling import EXPECTED_N_TOTAL, MAX_N_ROWS, draw_row_indices, l2_normalize  # noqa: E402,F401  (P3 step 2)
