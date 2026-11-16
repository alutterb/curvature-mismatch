# Centred reference for the decoder's "variance explained"

The decoder records' `var_explained` is uncentred: `1 - E|x - x_hat|^2 / E|x|^2` on the 20% hold-out rows
(`src/curvyprobes/models/fit.py`). On unit-norm embeddings the mean alone already scores `|m|^2 / E|x|^2` on that
scale, so a value near 1 says less than it seems. `centred_var_explained.py` writes, for the ViT-B embeddings (the
sealed ViT-B embedding entry, checked by sha256 (top-level `README.md`); the only encoder whose embeddings are in the local record store), the
two numbers the conversion `centred = 1 - (1 - var_explained) / (1 - mean_alone)` needs, and the centred variance a
flat 16-dimensional principal-component plane holds (fitted on the training rows, scored on the same hold-out rows).

| quantity | value |
|---|---|
| mean alone, uncentred score | 0.713 |
| ViT-B decoder, d = 16 (0.952 uncentred), centred | 0.833 (seeds 0 to 2 and width 400: 0.833 to 0.834) |
| flat 16-PC plane, centred | 0.704 |

The numbers in `centred_var_explained.json` were typed into the paper's appendices by hand, and the paper
uses its rms radius about the mean (0.536, from the same two numbers) for the patch-to-cloud ratio in Section 4.
Found by review C (fix 4); it changes no reported association. CPU, seconds, no decoder refit:

    EFFDIM_CACHE_DIR=<record store> python curvature-experiment/results/var-explained/centred_var_explained.py
