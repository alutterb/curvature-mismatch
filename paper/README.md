# paper/

The camera-ready manuscript (`latex/`: `main.tex` with Appendices A to C, the response page `response.tex`,
`references.bib`, `figures/`), the scripts that compute its tables, figure and typed numbers (`generate/`,
`latex/figures/`), the records they read (`records/`, checksums in `records/SHA256SUMS`) and their tests (`tests/`).
All scripts find the records through `records.py`: `EFFDIM_CACHE_DIR` if set, otherwise `records/`; the tuned-penalty
(α\*) records from `ALPHA_STAR_DIR`, otherwise `../curvature-experiment/results/alpha-star/records/`. In 16 records
and in the later stages' records the private data-directory prefix in provenance fields is replaced by a placeholder
(`../curvature-experiment/README.md`, "Published edits"); no number changed.

## Regenerating

From the repository root, CPU only:

```bash
uv run python paper/generate/appendix_gen.py              # Appendix A: the penalties paragraph and Table tab:xenc, spliced into latex/main.tex
uv run python paper/generate/hess_floor_table_gen.py      # Appendix B: Table tab:floor, spliced into latex/main.tex
uv run python paper/generate/paper_numbers.py             # numbers typed from record fields (Sections 2 and 5, response page, Limitations)
uv run python paper/generate/additive_gen.py              # the additive test's numbers (Section 5)
uv run python paper/generate/alpha_star_table_gen.py      # the alpha* comparison (Limitations' surrogate gap), as Markdown
uv run python paper/latex/figures/make_fig_intervention.py   # Figure 1
uv run pytest paper/tests tests/data_gated                # main.tex is reproduced byte for byte; Section 5's shares and tab:xenc cells against the records
bash paper/latex/check.sh                                 # builds the PDF and checks the page limit
```

`check.sh` needs TeX Live (XeLaTeX, BibTeX, Liberation fonts) and poppler (`pdfinfo`, `pdftotext`). The two splicing
generators leave `main.tex` unchanged when the records are unchanged; that is what `tests/test_generators.py` checks.
`generate/` also holds the generators of the earlier, longer appendices (`appendix_a`, `appendix_b`, `ablation_gen.py`,
`counterfactual_gen.py`, `table_main_gen.py`); the camera-ready condensed those appendices, and the functions are kept
with their guard tests.

## Paper element → code and records

`CE/` is `curvature-experiment/results/`. "Notebook" is a replication notebook in `curvature-experiment/notebooks/`
that recomputes the number from committed records and asserts it.

| Paper element | Printed or checked by | Records |
|---|---|---|
| Section 2, validation on a known surface: direction cosine 0.999, magnitude ratio 1.00, rank 0.94 | `generate/paper_numbers.py` | `records/09_instrument_adjudication.jsonl` (`09_instrument_adjudication_run.py`, sphere fixture) |
| Section 2 and Appendix A, the full tensor's median cosine 0.96, and 0.68 to 0.84 with off-surface noise | `CE/tensor-fidelity/REPORT.md` (`runners/10_tensor_fidelity_report.py`) | `CE/tensor-fidelity/records/` (`10_tensor_fidelity_run.py`, GPU) |
| Section 4, the error split: label residual 0.69 to 0.79; constant, linear and quadratic parts | `CE/hess-denoise/TABLE.md` (`python -m curvyprobes hess-denoise-report`) | `CE/hess-denoise/records/` |
| Figure 1, local R² against the scale t, six runs, random-direction control | `latex/figures/make_fig_intervention.py` | `records/09_physics_normal_scaling_*.{jsonl,npz}` |
| Section 5, t = 1 beats t = 0 at 79–99% (random direction 22–36%), at α\* 93–100% (5–12%); removal wins at 1–21%; median t\* | `generate/paper_numbers.py`; `tests/data_gated/test_sweep_extract_paper.py` asserts the shares | `records/09_physics_normal_scaling_*.npz`, `CE/alpha-star/records/09_physics_normal_scaling_alpha_star_*.npz` |
| Section 5 and response page, own bending beats a distant anchor's at 82–99%; the decoder's quadratic helps at 96–100% against the probe's own prediction | `generate/paper_numbers.py`; `CE/geom-control/TABLE.md` | `CE/geom-control/records/` |
| Section 5, removal as often on held-out galaxies; the misaligned fifth +0.038 [0.010, 0.070] at α\* | `CE/review-checks/TABLE.md` sections 1 and 2; notebook 10.7 | `CE/review-checks/records/` |
| Section 5, w_N 5.5 to 6.0 times smaller at α = 100, w_T 1.3 to 1.7 | `CE/review-checks/TABLE.md` section 4; notebook 10.7 | `CE/review-checks/records/` (stored probe weights) |
| Section 5, adding the decoder's quadratic back: +0.009 to +0.023 at α = 100, at most +0.0025 at α\* | `generate/additive_gen.py` (test `tests/test_additive_gen.py`); notebook 10.7 | `CE/curv-additive/summaries/` |
| Section 5, the bend correction: held-out local R² +0.0059 to +0.0095 on ViT-B, its curvature part and the alignment partials −0.17 to −0.28 | `CE/local-probes/TABLE.md`, `owner_test.py`; notebook 10.4 | `CE/local-probes/records/` |
| Section 5 and Appendix B, the linear floor: refitting removes 30–32% at α = 100, none once tuned | `results/floor/README.md` | `results/floor/` |
| Section 5, Appendix B and response page, neighbourhood types: the probe follows a label's curvature better in fainter, smoother neighbourhoods | `CE/review-checks/TABLE.md` section 3; notebook 10.7 | `CE/review-checks/records/` |
| Section 5, Appendix B and response page, where the probe fits worst: local R² up to 0.22 lower in the faintest third, noisier labels there, bending strength +0.30 with the smooth fraction | `CE/review-checks/neighbourhood_thirds.py` → `neighbourhood_thirds.txt` | `CE/review-checks/records/`, `CE/capture-r2/records/`, `CE/hess-denoise/localchart/`, `results/reliability/` |
| Appendix A, Table tab:xenc and its penalties paragraph | `generate/appendix_gen.py` | `records/09_physics_probe_facing_split{,_<enc>}.jsonl`, `CE/alpha-star/records/` (split and bootstrap records) |
| Appendix B, the floor (45–66%, HC2, the bound, the error split) | `CE/hess-denoise/TABLE.md` and `README.md` | `CE/hess-denoise/records/` |
| Appendix B, Table tab:floor | `generate/hess_floor_table_gen.py` | `CE/hess-denoise/records/`; the split-cosine row from the cross-fit rows of `records/` |
| Appendix C, QM9 and Table tab:qm9 | `CE/qm9-local-probes/TABLE.md`, `README.md`; notebooks 10.6 and 10.4 | `CE/qm9-local-probes/records/`, `CE/local-probes/records/`, `CE/real-r1/records/` |
| Limitations, split-half ρ 0.91–0.94 on ViT-B | `generate/paper_numbers.py` | `records/09_physics_probe_facing_split_xfit.jsonl` |
| Limitations, the surrogate within 0.035–0.093 (α = 100) and 0.10–0.28 (α\*) | `CE/alpha-star/TABLE.md` (`generate/alpha_star_table_gen.py`) | `CE/alpha-star/records/11_review_robustness_alpha_star_*.jsonl` |
| Limitations, per-anchor residual curvature split-half ρ ≈ 0.33 | `results/nlgain/README.md` | `results/nlgain/` |
| 86,471 galaxies; the decoder (three hidden layers of 250, SiLU, 80% of rows) | the `environment` row of any physics record; `src/curvyprobes/config/prereg_stats.py` | |

`curvature-experiment/README.md` says how each record was made and which inputs that needs.
