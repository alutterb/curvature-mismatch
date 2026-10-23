"""Record readers for the scaling sweep, ported from the manuscript's appendix generator (appendix_gen.py)
so the sweep tables read records exactly the way the paper's appendix does. Ported, not imported: the
experiment code never depends on the manuscript tree."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest


from curvyprobes.reports.extract import (  # noqa: E402,F401  (P3 step 10: moved to reports/extract.py)
    LABELS,
    _indep,
    _ptex,
    cf_summary,
    devices,
    global_r2,
    read_rows,
    sign_test,
    split_cells,
    var_explained,
    xfit_cells,
    xfit_hess_cos_p50,
)
