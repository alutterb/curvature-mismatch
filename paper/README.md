# paper/

Manuscript source (`latex/`), the scripts that compute its tables and figures (`generate/`,
`latex/figures/`), and the records they read (`records/`, checksums in `records/SHA256SUMS`).
All scripts find the records through `records.py`: `EFFDIM_CACHE_DIR` if set, otherwise
`records/`. In 16 records the private data-directory prefix in provenance fields is replaced by
`/path/to/data`; no number changed.

Runners are in `../curvature-experiment/runners/`; see `../curvature-experiment/README.md` for how
each record was produced.

| Paper element | Generator | Records | Runner |
|---|---|---|---|
| `tab:real` (Appendix C) | `generate/table_main_gen.py`, spliced by `generate/appendix_gen.py` | `09_physics_probe_facing_split.jsonl` | `09_physics_probe_facing_split_run.py` |
| `tab:meancurv` (Appendix E) | hand-written; checked against `table_main_gen.py` output | `09_physics_probe_facing_split.jsonl` | `09_physics_probe_facing_split_run.py` |
| Section 4 and Appendix E numbers | `table_main_gen.py`'s `check_lines`, run by hand | `09_physics_probe_facing_split.jsonl` | `09_physics_probe_facing_split_run.py` |
| `tab:ablate` (Appendix A) | `generate/appendix_gen.py` | `09_physics_probe_facing_split{,_seed1,_seed2,_w400}.jsonl` | `09_physics_probe_facing_split_run.py` (`--fit-seed`, `--hidden`) |
| `tab:sens` (Appendix B) | `generate/appendix_gen.py` | `09_physics_probe_facing_split{,_xfit,_alpha1}.jsonl` | `09_physics_probe_facing_split_run.py` (`--hessian-xfit`, `--alpha`) |
| `tab:xenc`, `tab:xencx` (Appendix C) | `generate/appendix_gen.py` | `09_physics_probe_facing_split_{dinov3_vitb16,clip_base,convnext_base,vit_large}.jsonl` | `09_physics_probe_facing_split_run.py` |
| `tab:cf` (Appendix D) | `generate/appendix_gen.py` | `09_physics_normal_scaling_*_d{16,20}.{jsonl,npz}` | `09_physics_normal_scaling_run.py` |
| Sign tests on thinned anchors (Appendix D) | `generate/appendix_gen.py` | `09_physics_normal_scaling_*_thin.npz` | `09_physics_normal_scaling_thin_run.py` |
| Figure 1 | `latex/figures/make_fig_intervention.py` | as `tab:cf` | `09_physics_normal_scaling_run.py` |
| `figF` (a) | `latex/figures/make_fig1.py` | `09_fixture_probe_facing.jsonl`, `09_fixture_probe_decodability{,_gamma2}.jsonl` | `09_fixture_probe_facing_run.py` |
| `figF` (b) | `latex/figures/make_fig1.py` | `09_physics_probe_facing_split.jsonl` | `09_physics_probe_facing_split_run.py` |
| Validation numbers 0.999 / 1.00 / 0.94 (Section 2, Appendix E) | hand-written | `09_instrument_adjudication.jsonl` | `09_instrument_adjudication_run.py` |
| Appendix E known-surface numbers | hand-written | `09_fixture_probe_facing{,_split}.jsonl` | `09_fixture_probe_facing_split_run.py` |
| 86,471 galaxies | hand-written | `environment` row of any physics record | `09_row_alignment_proof_run.py` |

`make_fig1.py` also writes `fig1_probe_facing.{pdf,png}`, which the build does not include.
