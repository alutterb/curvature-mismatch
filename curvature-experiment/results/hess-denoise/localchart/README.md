# ViT-B local-chart arrays: the label's residual variance per anchor

`vitb_localchart_arrays.npz` holds per-anchor columns for each label (`mag_r`, `photo_z`, `smooth_fraction`,
`stellar_mass`): 512 anchors, ViT-B, d = 16, the paper's alpha = 100 out-of-fold ridge probe, 2,048-neighbour patches.
`../../review-checks/neighbourhood_thirds.py` reads them for the residual share of Appendix B, "Neighbourhood types";
an earlier draft's floor-bound figure read them too (that figure and its script are not in the camera-ready or this
repository).

- `<label>:n` finite neighbours in the patch (the design rows of the local quadratic),
- `<label>:s2q` the label's residual variance after its local quadratic fit, stored as RSS/(n − p) with p = 153;
  multiply by (n − p)/n to get the 1/n normalisation under which 1 − R² ≥ σ̂_q²/lv is exact,
- `<label>:lv` the patch variance of the label and `<label>:r2` the probe's local R² (both identical to the paper's
  stored local-R² panel to 6e-15, see the log),
- `<label>:plain`, `<label>:hc2`, `<label>:xfit4` the plain, HC2-corrected and 4-split cross-fit squared Hessian norms
  (unused; kept because they were in the same arrays).

`vitb_localchart.py` computed them on a workstation (2026-11-07, `STRIDE=1`, 26 min, `OMP_NUM_THREADS=2`), and
`vitb_localchart.log` is that run's log. The script fits the label's local quadratic in a decoder-free chart (the 16
principal components of each centred neighbour cloud, anchor at the origin), not in the paper's decoder chart. The
inequality check it prints holds at 0.994 of anchors for mag_r and 1.000 for the other three labels.

The arrays cannot be regenerated from this repository. Apart from its two directory constants, now placeholders, the
script is left as it ran. It reads `labels_vitb.npz` (the four catalogue labels, fetched with the project's own loader)
and `panel_vitb.npz` (the anchor table and neighbour indices) from a scratch directory that no longer exists, and the
per-galaxy labels are not part of this repository. It also reads the ViT-B embedding entry from the record store.
