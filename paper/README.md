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
uv run python paper/ledger/check.py                       # every number of main.tex and response.tex against LEDGER.md (40 s)
uv run pytest paper/tests tests/data_gated                # main.tex is reproduced byte for byte; the ledger; Section 5's shares and tab:xenc cells
bash paper/latex/check.sh                                 # builds the PDF and checks the page limit
```

`check.sh` needs TeX Live (XeLaTeX, BibTeX, Liberation fonts) and poppler (`pdfinfo`, `pdftotext`). The two splicing
generators leave `main.tex` unchanged when the records are unchanged; that is what `tests/test_generators.py` checks.
`generate/` also holds the generators of the earlier, longer appendices (`appendix_a`, `appendix_b`, `ablation_gen.py`,
`counterfactual_gen.py`, `table_main_gen.py`); the camera-ready condensed those appendices, and the functions are kept
with their guard tests.

## Every number of the paper

[`LEDGER.md`](LEDGER.md) has one row for each number and quantitative claim in `latex/main.tex` and
`latex/response.tex`: where it is, the text as printed, the value, the command that prints it
(`ledger/values.py <group>`), the records it reads and how long it runs. `tests/test_ledger.py` fails when a number in
the paper has no row, when a row no longer matches the text, or when a command no longer prints the row's value.
`curvature-experiment/README.md` says how each record was made and which inputs that needs.
