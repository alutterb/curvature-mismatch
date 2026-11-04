# curvature-experiment/

Runners that produced the records in `../paper/records/`. Each runner parses its arguments and
calls `curvyprobes.experiments` (`../src/curvyprobes/`), where the computation lives.

The instrument: a plain auto-encoder (three hidden layers, SiLU) is fit on the unit-normalized
embeddings, and its decoder is projected onto the unit sphere (`F/||F||`). Autodiff of the
decoder gives the Jacobian `J`, the metric `g = J^T J` and the second fundamental form
`II = P_N D^2F`, with `P_N = I - J g^-1 J^T`. The probe-facing curvature is `<w_N, II>` for a
fitted ridge readout `w`. A label's own intrinsic Hessian is computed exactly on a known surface,
or from a local quadratic fit on data.

## Layout

- `runners/09_*.py`: one script per paper record (table below). `09_physics_curvature_run.py`
  holds shared helpers and is not a CLI.
- `runners/10_*`, `11_*`, `12_*`: robustness checks (tensor fidelity on a known manifold,
  held-out and target-difficulty checks, rank of II). Their outputs are in `results/`.
- `pu_manifold/`: helper package imported by the runners and notebooks (not installed).
- `notebooks/`: Swiss roll checks of the decoder curvature estimate and of the local-R^2
  statistic.
- `sweep/`, `encoders.yaml`, `molecules.yaml`, `data/qm9/`: the encoder-scaling sweep and QM9
  molecule inputs.

## Checks

```bash
uv run pytest tests
uv run python curvature-experiment/runners/<runner>.py --mode smoke ...
```

Every `09_*` CLI runner except `09_physics_normal_scaling_thin_run.py` has a smoke mode. Smoke
mode runs the same code at small `n`; it does not reproduce any paper number.

## Reproducing the records

`pip install -r curvature-experiment/requirements.txt` gives the pinned environment the records
were produced under. Records are written to and read from `EFFDIM_CACHE_DIR` if set, otherwise
`curvature-experiment/.cache/`.

Inputs:

- Embeddings: `UniverseTBD/pu-embeddings`, physics test split,
  `physics/{vit_base,dinov3_vitb16,clip_base,convnext_base,vit_large}_test.parquet`, snapshot
  `bc081f8a5db4767edcd958653d96efde9137de0b`.
- Labels: `Smith42/galaxies`, revision `v2.0`, split `test`. The 16 shards were downloaded with
  `hf_hub_download` and concatenated in shard order into
  `labels_Smith42_galaxies_v2.0_test.parquet` (86,471 rows, sha256 begins `60f2f82e64e4036e`),
  passed with `--label-table`. No script here builds this file.
- Decoder geometry: `09_probe_facing_geometry_*.npz` (Jacobian, Hessian, image and latent codes at
  the 512 anchors, about 400 MB each), written by `09_physics_probe_facing_run.py` for ViT-B and by
  `09_physics_probe_facing_split_run.py --geometry-out <dir>` for the other encoders. Not
  published.

All physics runs used `n=86,471`, `k=2,048`, 512 anchors and 16 threads.

| Record | Runner and options |
|---|---|
| `09_instrument_adjudication.jsonl` | `09_instrument_adjudication_run.py`, mode `sphere-fixture`, once with `--noise 0` and once with `--noise patch` |
| `09_fixture_probe_decodability.jsonl` | `09_fixture_probe_decodability_run.py`, default gammas `-1,0,1` |
| `09_fixture_probe_decodability_gamma2.jsonl` | `09_fixture_probe_decodability_run.py --gammas 0.4,0.6,0.8` |
| `09_fixture_probe_facing.jsonl` | `09_fixture_probe_facing_run.py`, default gammas `-1,0,0.4,0.6,0.8,1` |
| `09_fixture_probe_facing_split.jsonl` | `09_fixture_probe_facing_split_run.py`, gammas `-1,0.6`, 1,000 Freedman-Lane draws |
| `09_physics_probe_facing_split.jsonl` | `09_physics_probe_facing_split_run.py --geometry-root <dir>`, ViT-B geometry at `d=16` and `d=20` |
| `_seed1`, `_seed2`, `_w400` | as above at `d=16` with `--fit-seed 1`, `--fit-seed 2`, `--hidden 400,400,400` |
| `_xfit`, `_alpha1` | as above with `--hessian-xfit`, `--alpha 1` |
| `_{dinov3_vitb16,clip_base,convnext_base,vit_large}` | command below |
| `09_physics_normal_scaling_*.{jsonl,npz}` | `09_physics_normal_scaling_run.py`, command below |
| `09_physics_normal_scaling_*_thin.npz` | `09_physics_normal_scaling_thin_run.py` |

Cross-encoder split records, one run per encoder `<enc>`:

```bash
python curvature-experiment/runners/09_physics_probe_facing_split_run.py \
  --mode physics --d-values 16 --fit-seed 0 --hessian-xfit \
  --parquet-path <physics/<enc>_test.parquet> --embedding-column <enc>_galaxies \
  --label-table <labels_Smith42_galaxies_v2.0_test.parquet> --geometry-out <dir>
```

Counterfactual records (`--d 20` for the ViT-B `d=20` run):

```bash
python curvature-experiment/runners/09_physics_normal_scaling_run.py --mode physics --d 16 --threads 16 \
  --geometry-npz <geometry npz> --parquet-path <embeddings parquet> --embedding-column <enc>_galaxies \
  --label-table <labels parquet> --record-path curvature-experiment/.cache/09_physics_normal_scaling_<run>.jsonl \
  --arrays-out <npz>
```

Notes:

- `repo_head` in a record is the commit the run started from; some runs used options added in
  later commits.
- Every paper table uses `hess_mismatch_dec`, the paper's mismatch `Hess_M y - <w_N, II>`. The
  records also carry `hess_mismatch_emp`, a data-side check that no table uses.
- `paper/generate/appendix_gen.py` computes the independent anchor set for the sign tests from the
  `_thin.npz` overlap matrices; it is not stored in the records.
- Appendix E's mean-bending trace range (−0.24 to +0.27 across five encoders) is not produced by
  any code in this repository.
