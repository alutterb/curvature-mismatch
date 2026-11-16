# ViT-B local-chart arrays: the label's residual variance per anchor

`vitb_localchart_arrays.npz` holds per-anchor columns for each of the four labels (`mag_r`, `photo_z`,
`smooth_fraction`, `stellar_mass`) at 512 ViT-B anchors, with d = 16, the paper's alpha = 100 out-of-fold ridge probe
and 2,048-neighbour patches. The column that matters is the label's residual variance after a quadratic fit in the
patch. `../../review-checks/neighbourhood_thirds.py` reads it for the residual share in Appendix B, "Neighbourhood
types". An earlier draft's floor-bound figure also read these arrays; neither that figure nor its script is in the
camera-ready or in this repository.

The quadratic is fitted in a chart that does not use the decoder: the 16 principal components of each centred neighbour
cloud, with the anchor at the origin. The paper's decoder chart plays no part here.

Each column name starts with `<label>:`.

- `n` is the number of finite neighbours in the patch, that is, the design rows of the local quadratic.
- `s2q` is the label's residual variance after its local quadratic, stored as RSS/(n − p) with p = 153. Multiply by
  (n − p)/n to get the 1/n normalisation, under which 1 − R² ≥ σ̂_q²/lv holds exactly.
- `lv` is the label's variance in the patch and `r2` the probe's local R². Both equal the paper's stored local-R² panel
  to 6e-15 (see the log).
- `plain`, `hc2` and `xfit4` are the plain, HC2-corrected and 4-split cross-fit squared Hessian norms. Nothing uses
  them; they were in the same arrays.

`vitb_localchart.py` computed the arrays on a workstation (2026-11-07, `STRIDE=1`, 26 min, `OMP_NUM_THREADS=2`), and
`vitb_localchart.log` is that run's log. The inequality check the script prints holds at 0.994 of anchors for mag_r and
1.000 for the other three labels.

The arrays cannot be regenerated from this repository. The script reads `labels_vitb.npz` (the four catalogue labels,
fetched with the project's own loader) and `panel_vitb.npz` (the anchor table and neighbour indices) from a scratch
directory that no longer exists, and the per-galaxy labels are not part of this repository. It also reads the ViT-B
embedding entry from the record store. Apart from its two directory constants, now placeholders, the script is as it
ran.
