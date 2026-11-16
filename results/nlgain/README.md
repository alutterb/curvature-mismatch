# Nonlinear gain on ViT-B

This run asks whether an RBF kernel ridge, fitted to the residual of the α = 100 ridge probe, gains more over the probe
at anchors where that residual curves more. It stopped at its first gate, before any kernel ridge was fitted. The gate
computes the probe's residual curvature per anchor on each of ksplit's two point parts, cross-fitted so that label noise
cancels, and requires the two parts to rank the anchors alike at Spearman ρ >= 0.5. They reached 0.334 for `mag_r` and
0.321 for `photo_z`. The paper's Limitations cite this as split-half ρ ≈ 0.33.

## Run

Code: `src/curvyprobes/experiments/nonlinear_gain.py` (research-repository commit 9584f9f):

```bash
python -m curvyprobes nlgain --label mag_r --out <dir> --threads 16
python -m curvyprobes nlgain --label photo_z --out <dir> --threads 16
```

It ran on a remote CPU server at 16 threads, 2026-10-17 02:01 to 02:08 UTC. The inputs are ksplit's
(`results/ksplit/README.md`): the ViT-B embeddings, the galaxy label table, the seed-0 decoder geometry (d = 16, 512
anchors) and each anchor's 2,048-neighbour panel. The run also reads ksplit's frozen point partition (sha
`9b2d4df2...`) and freezes an a/b sub-split of it (sha `bd7f1976...`); neither split is committed. Outputs:
`nlgain.jsonl` (one row per label), `nlgain_<label>.json` and `nlgain_<label>_arrays.npz`.

## Result

The "feature gate" column is the split-half ρ above. The later columns stay empty because the run stopped.

| label | feature gate rho (>= 0.5) | target gate | headroom | Delta rho_A [interval] | Delta rho_B | reading |
|---|---|---|---|---|---|---|
| mag_r | 0.334 | - | - | - | - | not interpretable: the residual curvature is not reliably measured per anchor |
| photo_z | 0.321 | - | - | - | - | not interpretable: the residual curvature is not reliably measured per anchor |

Details:

- mag_r: feature gate rho 0.334 (ok False; n valid 512; clipped {'curv_resid': [31, 60], 'curv_resid_traceless': [35, 59]})
- mag_r reliability by feature: {'local_label_var': 0.989, 'log_patch_radius': 1.0, 'count': -1.0, 'density': 0.999, 'quad_resid_var': 0.982, 'curv_noise': 0.962, 'resid_var': 0.989, 'curv_resid': 0.334}
- photo_z: feature gate rho 0.321 (ok False; n valid 485; clipped {'curv_resid': [21, 28], 'curv_resid_traceless': [21, 30]})
- photo_z reliability by feature: {'local_label_var': 0.973, 'log_patch_radius': 1.0, 'count': -0.11, 'density': 0.999, 'quad_resid_var': 0.934, 'curv_noise': 0.935, 'resid_var': 0.96, 'curv_resid': 0.321}

Every baseline feature except the count ranks the anchors alike in the two parts (0.93 to 1.0 above), so the failure is
specific to the curvature. Once cross-fitting removes the label noise, what is left of the residual's curvature at the
2,048-neighbour scale is small against its sampling error, and 31 to 60 of 512 anchors are clipped at zero for `mag_r`
(21 to 30 of 485 for `photo_z`). This agrees with ksplit, where noise is about 85% of the naive label-curvature energy
and the part no linear map reaches is reliable at only 0.04 to 0.06. Thus, with this estimator and these labels, the
residual's curvature cannot be measured per galaxy, so it cannot tell per galaxy where a richer readout would help.

The run is exploratory; the gate and the stop before any kernel ridge were fixed before it ran. The plan also fixed in
advance that the gain would be measured over the tuned α\* probe, with the α = 100 gain as a sensitivity check, and that
the α\* residual variance would be checked; the run stopped before either.
