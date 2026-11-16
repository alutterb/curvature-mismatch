# Nonlinear gain on ViT-B: does the probe's residual curvature mark where a nonlinear readout helps?

The question: at anchors where the residual of the α = 100 ridge probe curves more, does an RBF kernel ridge fitted on
that residual gain more over the probe? The run stopped at its first gate, before any kernel ridge was fitted. The gate
asks whether the probe's cross-fitted residual curvature per anchor (cross-fitting cancels label noise), computed
separately from each of ksplit's two point parts, ranks the anchors the same way at Spearman ρ >= 0.5. It reached 0.334
for `mag_r` and 0.321 for `photo_z`. The paper's Limitations cite this as split-half ρ ≈ 0.33.

## Run

Code: `src/curvyprobes/experiments/nonlinear_gain.py` (research-repository commit 9584f9f), one call per label:

```bash
python -m curvyprobes nlgain --label mag_r --out <dir> --threads 16
python -m curvyprobes nlgain --label photo_z --out <dir> --threads 16
```

It ran on a remote CPU server at 16 threads, 2026-10-17 02:01 to 02:08 UTC. Inputs are those of ksplit
(`results/ksplit/README.md`): the ViT-B embeddings, the galaxy label table, the seed-0 decoder geometry (d = 16, 512
anchors) and each anchor's 2,048-neighbour panel. It also reads ksplit's frozen point partition (sha `9b2d4df2...`) and
freezes a new a/b sub-split of it (sha `bd7f1976...`); neither split is committed. Outputs: `nlgain.jsonl` (one row per
label), `nlgain_<label>.json` and `nlgain_<label>_arrays.npz`.

## Result

| label | feature gate rho (>= 0.5) | target gate | headroom | Delta rho_A [interval] | Delta rho_B | reading |
|---|---|---|---|---|---|---|
| mag_r | 0.334 | - | - | - | - | not interpretable: the residual curvature is not reliably measured per anchor |
| photo_z | 0.321 | - | - | - | - | not interpretable: the residual curvature is not reliably measured per anchor |

Details:

- mag_r: feature gate rho 0.334 (ok False; n valid 512; clipped {'curv_resid': [31, 60], 'curv_resid_traceless': [35, 59]})
- mag_r reliability by feature: {'local_label_var': 0.989, 'log_patch_radius': 1.0, 'count': -1.0, 'density': 0.999, 'quad_resid_var': 0.982, 'curv_noise': 0.962, 'resid_var': 0.989, 'curv_resid': 0.334}
- photo_z: feature gate rho 0.321 (ok False; n valid 485; clipped {'curv_resid': [21, 28], 'curv_resid_traceless': [21, 30]})
- photo_z reliability by feature: {'local_label_var': 0.973, 'log_patch_radius': 1.0, 'count': -0.11, 'density': 0.999, 'quad_resid_var': 0.934, 'curv_noise': 0.935, 'resid_var': 0.96, 'curv_resid': 0.321}

Every baseline feature agrees across the parts: label variance 0.97 to 0.99, residual variance
0.96 to 0.99, density and radius 1.0, the quadratic fit's residual variance 0.93 to 0.98, and the curvature-noise
estimate 0.94 to 0.96. So the failure is specific to the curvature. Once cross-fitting removes the label noise, what
remains of the residual's curvature at the 2,048-neighbour scale is too small against its sampling error to rank
anchors: 31 to 60 of 512 anchors are clipped at zero for `mag_r`, and 21 to 30 of 485 for `photo_z`. This agrees with
ksplit: noise is about 85% of the naive label-curvature energy, and the "unreachable" part is reliable at only 0.04 to
0.06. So the probe residual's curvature cannot be measured per galaxy with this estimator on these labels, and it cannot
serve as a per-galaxy diagnostic of where a richer readout helps.

## Design notes

- The feature gate and the stop before any kernel ridge are the spec's, fixed before the run. The run is exploratory.
- By a rule change made before the run, the gain was to be measured over the tuned α\* probe, with the α = 100 gain as a
  sensitivity target, and the α\* residual variance was to be checked. The run stopped before either.
