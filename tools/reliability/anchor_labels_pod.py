"""Read-only: each published anchor's own label values, through split_reliability's loader (all shas checked)."""
import argparse, numpy as np
from curvyprobes.experiments import split_reliability as sr
from curvyprobes.experiments.curvature_capacity import COLUMN, LABEL_TABLE, PARQUET
out = {}
for L in ("mag_r", "photo_z", "smooth_fraction", "stellar_mass"):
    a = argparse.Namespace(label=L, parquet_path=PARQUET, embedding_column=COLUMN, label_table=LABEL_TABLE, geometry=sr.GEOMETRY_D16)
    inp, _ = sr.load_inputs(a)
    out[f"{L}"] = inp.y[inp.anchor_idx]
    out["anchor_idx"] = inp.anchor_idx
    print(L, np.isfinite(out[L]).sum(), flush=True)
np.savez("/path/to/data/EffDim/curvyprobes-reliability/out/anchor_labels.npz", **out)
print("ANCHOR_LABELS_DONE", flush=True)
