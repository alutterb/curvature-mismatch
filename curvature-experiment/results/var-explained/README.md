# Centred reference for the decoder's "variance explained"

The decoder records report `var_explained` uncentred: `1 - E|x - x_hat|^2 / E|x|^2` on the 20% hold-out rows
(`src/curvyprobes/models/fit.py`). The embeddings have unit norm, so predicting the mean alone already scores
`|m|^2 / E|x|^2` on that scale, and a value near 1 says less than it seems. The centred score removes what the mean
alone gets: `centred = 1 - (1 - var_explained) / (1 - mean_alone)`.

`centred_var_explained.py` computes the two numbers this conversion needs and writes them to
`centred_var_explained.json`, together with the centred variance that a flat 16-dimensional principal-component plane
holds (fitted on the training rows, scored on the same hold-out rows). It covers ViT-B only, the one encoder whose
embeddings are in the local record store (the sealed entry, checked by sha256; see the top-level `README.md`). It runs
on CPU in seconds and refits no decoder:

    EFFDIM_CACHE_DIR=<record store> python curvature-experiment/results/var-explained/centred_var_explained.py

| quantity | value |
|---|---|
| mean alone, uncentred score | 0.713 |
| ViT-B decoder, d = 16 (0.952 uncentred), centred | 0.833 (seeds 0 to 2 and width 400: 0.833 to 0.834) |
| flat 16-PC plane, centred | 0.704 |

An earlier draft of the paper quoted these numbers by hand, with the rms radius about the mean (0.536, from the same two
numbers) for a patch-to-cloud ratio. The camera-ready does not use them, and the correction changes no reported
association.
