# Nonlinear gain on ViT-B: does the probe's residual curvature mark where a nonlinear readout helps?

Spec: an internal design note (2026-10-16, with the owner-approved rule change C1:
the gain is measured over the tuned alpha* probe). Code: commit 9584f9f. Pod run: 2026-10-17 02:01 to 02:08 UTC,
16 threads, CPU. Inputs as ksplit, with ksplit's frozen split (sha 9b2d4df2...) and a new frozen a/b sub-split
(sha bd7f1976...).

| label | feature gate rho (>= 0.5) | target gate | headroom | Delta rho_A [interval] | Delta rho_B | reading |
|---|---|---|---|---|---|---|
| mag_r | 0.334 | - | - | - | - | not interpretable: the residual curvature is not reliably measured per anchor |
| photo_z | 0.321 | - | - | - | - | not interpretable: the residual curvature is not reliably measured per anchor |

Details:

- mag_r: feature gate rho 0.334 (ok False; n valid 512; clipped {'curv_resid': [31, 60], 'curv_resid_traceless': [35, 59]})
- mag_r reliability by feature: {'local_label_var': 0.989, 'log_patch_radius': 1.0, 'count': -1.0, 'density': 0.999, 'quad_resid_var': 0.982, 'curv_noise': 0.962, 'resid_var': 0.989, 'curv_resid': 0.334}
- photo_z: feature gate rho 0.321 (ok False; n valid 485; clipped {'curv_resid': [21, 28], 'curv_resid_traceless': [21, 30]})
- photo_z reliability by feature: {'local_label_var': 0.973, 'log_patch_radius': 1.0, 'count': -0.11, 'density': 0.999, 'quad_resid_var': 0.934, 'curv_noise': 0.935, 'resid_var': 0.96, 'curv_resid': 0.321}

## Reading

**Not interpretable for both labels, at the first gate.** The primary feature, the alpha = 100 probe's cross-fitted
residual curvature per anchor, computed independently from the two point parts, agrees across anchors only at Spearman
0.334 (`mag_r`) and 0.321 (`photo_z`), against the pre-registered 0.5. By the spec (fix F1) the run then stopped before
any kernel ridge was fitted, so there is no gain, contrast or headroom to report.

What the pre-pass shows: every baseline feature is measured reliably per anchor (label variance 0.97 to 0.99, residual
variance 0.96 to 0.99, density and radius 1.0, the quadratic-fit residual variance 0.93 to 0.98, and the curvature-noise
estimate 0.94 to 0.96), so the failure is specific to the curvature signal: once label noise is removed by cross-fitting,
what remains of the residual's curvature at the 2,048-neighbour scale is too small against its sampling error to rank
anchors (31 to 60 of 512 anchors clipped at zero for `mag_r`, 21 to 30 of 485 for `photo_z`). Together with ksplit
(noise share about 85% of the naive label-curvature energy; the "unreachable" part reliable at only 0.04 to 0.06), this
says per-galaxy curvature of the probe's residual is not measurable with this estimator on these labels, so it cannot
serve as a per-galaxy diagnostic of where a richer readout helps.

## Rule changes and decisions

- C1 (owner, 2026-10-16): linear-plus-kernel is built on the alpha* probe and the gain is
  measured against it; the alpha = 100 gain is a sensitivity target. Not reached in this run.
- F1 (plan re-review, descriptive only): the alpha* residual variance check. Not reached.
- The feature gate (Spearman >= 0.5 across parts) and the early stop before kernel ridge are the spec's (F1 of the spec
  re-review).
