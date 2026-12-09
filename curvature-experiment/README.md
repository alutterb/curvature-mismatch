# curvature-experiment/

This folder holds the runners that made the paper's records, one directory per later stage with its records and the
script that tabulates them, the replication notebooks, and the two decoders the notebooks read. Each runner parses its
arguments and calls `curvyprobes.experiments` (`../src/curvyprobes/`); the later stages run as
`python -m curvyprobes <command>`.

The instrument is the paper's (Section 2). A plain auto-encoder (three hidden layers, SiLU) is fitted to the
unit-normalized embeddings, and its decoder is projected onto the sphere, `F/||F||`. Autodiff gives the Jacobian `J`,
the metric `g = J^T J` and the second fundamental form `II = P_N D^2F`. For a fitted ridge weight `w` with normal part
`w_N`, the probe-facing curvature is `<w_N, II>`.

## Layout

- `runners/09_*.py`: one script per record in `../paper/records/` (table at the end). `09_physics_curvature_run.py`
  holds shared helpers and is not a CLI. `runners/10_*`, `11_*`, `12_*`: the tensor check on a known manifold, the
  robustness checks, the rank of `II`.
- `results/<stage>/`: records, a `README.md` (question, command, inputs, result) and, where one exists, the
  pre-registration and the script that writes `TABLE.md`.
- `notebooks/`: replication notebooks 10.3 to 10.7, the intervention check 10.8, and the Swiss roll checks 02.6, 09.1
  and 09.2 of the decoder's curvature estimate and of the local-R² statistic.
- `decoders/`: the seed-0 decoder state dicts for ViT-B and for MoLFormer-XL on QM9, with `SHA256SUMS`.
- `pu_manifold/`: helper package imported by the runners and notebooks (not installed).
- `sweep/`, `encoders.yaml`, `molecules.yaml`, `data/qm9/`: the encoder sweep and the QM9 molecule table (130,744
  molecules, four labels).

| Results | What it holds | Tabulated by |
|---|---|---|
| `results/alpha-star/` | the tuned-penalty (α\*) runs of the 09 runners and the `12_alpha_select_*` records | `python paper/generate/alpha_star_table_gen.py` (`TABLE.md`) |
| `results/geom-control/` | controls of the normal-scaling intervention: a distant anchor's bending, rotations, placebo, out-of-fold weights | `make_table.py` |
| `results/hess-denoise/` | the label Hessian's noise floor, cross-fit and floor-corrected columns; `localchart/` the arrays behind the floor figure | `python -m curvyprobes hess-denoise-report records/*.jsonl --out TABLE.md`; `paper/generate/hess_floor_table_gen.py` |
| `results/planted-k/` | planted labels of known curvature on the ViT-B embeddings (stage K) | `make_table.py` |
| `results/real-r1/` | how much of each real label's curvature the probe reads, by band of bending (stage R1); notebook 10.3 | `make_table.py`, `make_figures.py` |
| `results/local-probes/` | the bend correction on ViT-B; notebook 10.4 | `owner_test.py`, `make_table.py`, `make_figures.py` |
| `results/capture-r2/` | stage R1 rerun with per-anchor local R² at both penalties; notebook 10.5 | notebook 10.5 |
| `results/qm9-local-probes/` | stage R1 and the bend correction on QM9 with MoLFormer-XL; notebook 10.6 | `owner_test.py`, `make_table.py`, `make_figures.py` |
| `results/review-checks/` | held-out misalignment, Γ, neighbourhood types, ridge shrinkage; notebook 10.7 | `python -m curvyprobes review-checks-summary records --out .`; `neighbourhood_thirds.py` |
| `results/curv-additive/` | the additive test: the decoder's curvature term added on top of the probe | `python paper/generate/additive_gen.py` |
| `results/review-robustness/`, `results/tensor-fidelity/` | robustness checks and the known-manifold tensor check | `REPORT.md` in each, from `11_review_robustness_report.py` and `10_tensor_fidelity_report.py` |
| `results/ii-rank/`, `results/var-explained/`, `results/qm9/` | rank of `II` at the anchors, centred variance explained, the QM9 encoder battery (intrinsic dimension) | scripts named in each |
| `../results/{floor,nlgain,reliability,ksplit}/` | ViT-B follow-ups: the linear-readout floor, nonlinear gain, split-half reliability of the per-anchor statistics, the curvature split | `README.md` in each |

The galaxy runs ran on a remote CPU server that held the label table and the per-anchor decoder geometry. Only
per-anchor sums and aggregates came back from it, and those are what `records/` holds. The one exception is
`../results/reliability/anchor_labels.npz`, the four labels of the 512 anchor galaxies (from the public catalogue).

## Replication notebooks

Each of notebooks 10.3 to 10.7 reruns the label-free part of its stage on a subset of anchors and compares it with the
committed record. It then recomputes every number in the stage's README from the committed per-anchor sums, with the
package's own functions, and asserts that each printed number appears in the README.

| Notebook | Recomputes | Needs, besides committed files | Run time |
|---|---|---|---|
| `10.3_real_labels_stage_r1_replication` | stage R1 on ViT-B | ViT-B embedding entry; `decoders/decoder_d16_seed0.pt` | 2.3 min |
| `10.4_local_probes_replication` | the bend correction on ViT-B | ViT-B embedding entry; `decoders/decoder_d16_seed0.pt` | 1.9 min |
| `10.5_capture_r2_tuned_penalty_replication` | capture against local R² at both penalties | ViT-B embedding entry | 7.6 min |
| `10.6_qm9_local_probes_replication` | stage R1 and the bend correction on QM9 | MoLFormer-XL QM9 embeddings (`QM9_EMBEDDINGS`); `decoders/decoder_molformer_xl_d16_seed0.pt` | 5.3 min |
| `10.7_review_checks_replication` | the review checks and the additive test's numbers | ViT-B embedding entry; `decoders/decoder_d16_seed0.pt` | 8.6 min |
| `10.8_intervention_check` | the intervention's ledger rows (Section 5), from the committed per-anchor sums, importing nothing from the repository | nothing | 6 s |

Times are wall clock on a laptop CPU (Intel Core i7-1280P), each notebook at its own thread setting (1 to 6 threads;
10.5 runs four single-thread processes), from a freshly built ViT-B entry; every output matched the committed one.
From the repository root:

```bash
export EFFDIM_CACHE_DIR=<record store>             # holds physics_embeddings_ecb80982ad81fd93.npz
export QM9_EMBEDDINGS=<path>/molformer_xl.parquet  # notebook 10.6 only
uv run jupyter nbconvert --to notebook --execute --output-dir <out> \
  curvature-experiment/notebooks/10.3_real_labels_stage_r1_replication.ipynb
```

`PLANTED_K_DECODER` and `QM9_DECODER` override the committed decoder paths.

## Inputs that are not in the repository

- **ViT-B embedding entry** (`physics_embeddings_ecb80982ad81fd93.npz`, 532 MB, sha256 `14e6f4962e5e…`).
  `python tools/data/build_vit_base_embeddings.py --store <record store>` downloads `physics/vit_base_test.parquet`
  from `UniverseTBD/pu-embeddings` at snapshot `bc081f8a5db4767edcd958653d96efde9137de0b` (245 MB, sha256 checked)
  and writes the entry with the package's loader (unit-length rows), byte-identical to the entry the records used.
  Under a minute on a fast connection.
- **MoLFormer-XL's QM9 embeddings** (`molformer_xl.parquet`, 402 MB, sha256 `2fdae05841ad…`).
  `python -m curvyprobes qm9 embed --encoder molformer_xl --manifest curvature-experiment/molecules.yaml --out-dir
  <dir> --device cuda` builds it from the committed molecule table (model `ibm-research/MoLFormer-XL-both-10pct` at
  the revision pinned in `molecules.yaml`). It needs a GPU for a practical run time. A rebuild on other hardware may
  differ in the last bits; notebook 10.6 compares its gate rerun with the committed gate to a tolerance and has been
  checked only against the original file.
- **Galaxy label table** (`labels_Smith42_galaxies_v2.0_test.parquet`, 86,471 rows, sha256 `60f2f82e64e4…`): the 16
  shards of the `test` split of `Smith42/galaxies` at revision `v2.0`, downloaded with `hf_hub_download` and
  concatenated in shard order. The runners that read labels check this sha256; no committed script builds the file.
  No notebook and no paper generator needs it.
- **Per-anchor decoder geometry** (`09_probe_facing_geometry_*.npz`, about 400 MB per encoder): the Jacobian, Hessian,
  image and latent codes at the 512 anchors, written after a decoder fit (hours of GPU or CPU time per encoder) by
  `09_physics_probe_facing_run.py` (ViT-B) and `09_physics_probe_facing_split_run.py --geometry-out` (the other
  encoders). Not published; `results/geom-control/inputs.SHA256SUMS` lists the hashes of the files the runs read.

## Checks

```bash
uv run pytest tests
uv run python curvature-experiment/runners/<runner>.py --mode smoke ...
```

Every `09_*` CLI runner except `09_physics_normal_scaling_thin_run.py` has a smoke mode, which runs the same code at
small `n` and reproduces no paper number.

## Reproducing the records

`uv sync --frozen` (top-level README) or `pip install -r curvature-experiment/requirements.txt` gives the pinned
environment the records were made under. Records are written to and read from `EFFDIM_CACHE_DIR` if set, otherwise
`curvature-experiment/.cache/`. Inputs: the five embedding parquets
`physics/{vit_base,dinov3_vitb16,clip_base,convnext_base,vit_large}_test.parquet` of `UniverseTBD/pu-embeddings`
(physics test split, snapshot `bc081f8a5db4767edcd958653d96efde9137de0b`), the label table (`--label-table`) and the
decoder geometry, both above. All physics runs used `n=86,471`, `k=2,048`, 512 anchors and 16 threads.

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

Normal-scaling records (`--d 20` for the ViT-B `d=20` run):

```bash
python curvature-experiment/runners/09_physics_normal_scaling_run.py --mode physics --d 16 --threads 16 \
  --geometry-npz <geometry npz> --parquet-path <embeddings parquet> --embedding-column <enc>_galaxies \
  --label-table <labels parquet> --record-path curvature-experiment/.cache/09_physics_normal_scaling_<run>.jsonl \
  --arrays-out <npz>
```

- `repo_head` in a record is the commit the run started from; some runs used options added in later commits.
- Every paper table uses `hess_mismatch_dec`, the paper's mismatch `Hess_M y - <w_N, II>`. The records also carry
  `hess_mismatch_emp`, a data-side check no table uses.
- The `_thin.npz` overlap matrices fed thinned-anchor sign tests that the camera-ready does not print; the independent
  anchor set is `curvyprobes.stats.min_degree_independent(overlap, 0.05)` (pairwise overlap above 5% of k).

## Published edits

This repository is a public snapshot of a private research repository. Against the files as the runs wrote them:

- Provenance strings only: the server's data directory is replaced by `/path/to/data`, and workstation directories by
  `/path/to/store`, `/path/to/inputs`, `/path/to/repo` and `/path/to/scratch`, in records, READMEs and notebooks. No
  number changed. A `sha256` field that names another record or input refers to that file's original bytes, so it
  does not match a published file whose provenance strings were edited.
- In the pre-registrations, pointers to internal planning notes and reports, two data paths and a reviewer's ID are
  replaced. Each record's `preregistration_sha256` is that of the file as the run read it; notebook 10.7, which checks
  it, pins the published `review-checks/PREREGISTRATION.md` by its own hash.
- Run logs, the server's launch scripts and notebooks 10.1 and 10.2 (a synthetic walkthrough and stage K, which the
  paper does not cite) are not published.
