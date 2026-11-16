"""Where the paper's generators find the experiment records. The only link from paper/ to the code."""
import os
from pathlib import Path

PAPER = Path(__file__).resolve().parent
RECORDS = Path(os.environ.get("EFFDIM_CACHE_DIR") or PAPER / "records").resolve()  # paper/records/: the 34 files the paper reads
ALPHA_STAR = Path(os.environ.get("ALPHA_STAR_DIR")
                  or PAPER.parent / "curvature-experiment" / "results" / "alpha-star" / "records").resolve()
