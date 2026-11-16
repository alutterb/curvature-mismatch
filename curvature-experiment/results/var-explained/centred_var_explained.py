"""Centred reference values for the decoder's "variance explained" on ViT-B (review C, fix 4).

The decoder records report var_explained = 1 - E|x - x_hat|^2 / E|x|^2 on the 20% hold-out rows
(`src/curvyprobes/models/fit.py`, `fit_decoder`): uncentred. On unit-norm embeddings the mean alone scores
|m|^2 / E|x|^2 on that scale, so the centred value is 1 - (1 - var_explained) / (1 - |m|^2 / E|x|^2). This script
writes the two numbers the conversion needs, for the ViT-B embeddings (the only encoder whose embeddings are in the
local record store), and the centred variance a flat 16-dimensional principal-component plane holds, fitted on the
same training rows and scored on the same hold-out rows. CPU, seconds; no decoder is refitted.

    python curvature-experiment/results/var-explained/centred_var_explained.py   # writes centred_var_explained.json
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from curvyprobes.config import prereg_stats as PS  # noqa: E402
from curvyprobes.data.sampling import split_indices  # noqa: E402


NAME = "physics_embeddings_ecb80982ad81fd93.npz"  # the sealed ViT-B embedding entry (DATA.md)
SHA256 = "14e6f4962e5e0d14ab7f26a9c80390890fd7d8a00187b7ca200d6d3947eb926c"
STORE = Path(os.environ.get("EFFDIM_CACHE_DIR") or ROOT / "curvature-experiment" / ".cache")
D = 16


def main():
    path = STORE / NAME
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    assert h.hexdigest() == SHA256, "the embedding file is not the sealed entry"
    X = np.load(path)["X"]
    train, hold = split_indices(X.shape[0], PS.SPLIT_SEED, PS.HOLDOUT_FRACTION)
    xh = X[hold]
    ex2 = float((np.linalg.norm(xh, axis=1) ** 2).mean())
    m = xh.mean(axis=0)
    mean_alone = float(m @ m) / ex2  # the uncentred score of predicting every row by the hold-out mean
    mu = X[train].mean(axis=0)
    _, _, vt = np.linalg.svd(X[train] - mu, full_matrices=False)
    c = xh - mu
    resid = c - (c @ vt[:D].T) @ vt[:D]
    pca_centred = 1.0 - float((resid**2).sum(axis=1).mean()) / float(((xh - m) ** 2).sum(axis=1).mean())
    out = {
        "encoder": "vit_base", "embeddings": NAME, "sha256": SHA256, "n_holdout": int(hold.size),
        "split_seed": PS.SPLIT_SEED, "holdout_fraction": PS.HOLDOUT_FRACTION,
        "mean_sq_norm_holdout": ex2, "mean_alone_uncentred": mean_alone,
        "pca_dim": D, "pca_plane_centred": pca_centred,
        "conversion": "centred = 1 - (1 - var_explained) / (1 - mean_alone_uncentred)",
    }
    (Path(__file__).parent / "centred_var_explained.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
