"""Copy a geometry npz with its first anchor index shifted by one (the anchor-mismatch error case).

Usage: python npz_edit.py SRC DST
"""
import sys
from pathlib import Path

import numpy as np

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
with np.load(src) as z:
    arrays = {k: z[k] for k in z.files}
arrays["anchor_idx"] = arrays["anchor_idx"].copy()
arrays["anchor_idx"][0] += 1
dst.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(dst, **arrays)
print(f"NPZ_EDITED {dst.name}")
