# ViT-B local-chart arrays: the label's residual variance per anchor

`vitb_localchart_arrays.npz` holds, per label (`mag_r`, `photo_z`, `smooth_fraction`, `stellar_mass`) and per anchor
(512 anchors, ViT-B, d = 16, the paper's alpha = 100 out-of-fold ridge probe, 2,048-neighbour patches), the columns that
an earlier draft's floor-bound figure read and that `../../review-checks/neighbourhood_thirds.py` reads now (the
residual share in the paper's "where the probe fits worst"):

- `<label>:n` finite neighbours in the patch (the design rows of the local quadratic),
- `<label>:s2q` the label's residual variance after its local quadratic fit, stored as RSS/(n − p) with p = 153; the
  figure multiplies by (n − p)/n to get the 1/n normalisation under which 1 − R² ≥ σ̂_q²/lv is exact,
- `<label>:lv` the patch variance of the label and `<label>:r2` the probe's local R² (both identical to the paper's
  stored local-R² panel to 6e-15, see the log),
- `<label>:plain`, `<label>:hc2`, `<label>:xfit4` the plain, HC2-corrected and 4-split cross-fit squared Hessian norms
  (not used by the figure; kept because they were in the same arrays).

They were computed locally (workstation, no pod) by `vitb_localchart.py`, copied here from the theory study that
produced it (2026-11-07, run with `STRIDE=1`, 26 min, `OMP_NUM_THREADS=2`; only its two directory constants are
replaced by placeholders);
`vitb_localchart.log` is that run's log. The script fits the label's local quadratic in a decoder-free chart (the 16
principal components of each centred neighbour cloud, anchor at the origin), not in the paper's decoder chart; its
directory constants point at that session's scratch files (`labels_vitb.npz`, the four catalogue labels fetched with
the project's own loader; `panel_vitb.npz`, the anchor table and neighbour indices) and at the record store, so it
documents how the arrays were made rather than running as is.
The inequality check it prints (holds at 0.994 of anchors for mag_r, 1.000 for the other three labels) is what the
figure shows.

The camera-ready does not include the floor-bound figure, so its script is not in this repository. The arrays
themselves cannot be regenerated here:
`vitb_localchart.py` reads `panel_vitb.npz` and `labels_vitb.npz` from a session scratch directory that was deleted
(the per-galaxy labels are not part of this repository), so the script is left as it ran.
