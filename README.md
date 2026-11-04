# Curvature Mismatch and Local Errors in Galaxy Property Estimation

Code, data records and LaTeX source for the paper of the same name (Machine Learning and the
Physical Sciences workshop, NeurIPS 2026).

A linear readout `y = w.x` restricted to a curved embedding manifold has intrinsic Hessian
`<w_N, II>`, the second fundamental form contracted with the normal part of `w`. The paper
estimates this from a decoder, checks the estimate on a surface with known curvature, and shows on
86,471 galaxy embeddings from five image encoders that the mismatch between `<w_N, II>` and the
target's own intrinsic Hessian is associated with local readout accuracy.

## Install

Requires Linux x86-64 and [uv](https://docs.astral.sh/uv/). The lock file pins Python 3.14 and
CPU-only PyTorch.

```bash
uv sync --frozen
uv run pytest -q    # data-gated tests skip without the full record store
```

## Reproduce the tables and figures

From the records committed in `paper/records/`:

```bash
uv run python paper/generate/appendix_gen.py               # Appendices A-D, written into paper/latex/main.tex
uv run python paper/latex/figures/make_fig_intervention.py # Figure 1
uv run python paper/latex/figures/make_fig1.py             # Appendix E figure
uv run pytest paper/tests                                  # checks main.tex is reproduced byte for byte
bash paper/latex/check.sh                                  # builds the PDF and checks the page limit
```

`check.sh` needs TeX Live (XeLaTeX, BibTeX, Liberation fonts) and poppler (`pdfinfo`,
`pdftotext`). `paper/README.md` maps each table, figure and number to its record and runner.

Regenerating the records takes the public embeddings (`UniverseTBD/pu-embeddings`) and labels
(`Smith42/galaxies`, revision `v2.0`) and hours of compute per encoder; see
`curvature-experiment/README.md`. Scripts read records from `EFFDIM_CACHE_DIR` when it is set,
otherwise from `paper/records/`.

## Layout

| Path | Contents |
|---|---|
| `paper/` | manuscript source, table and figure generators, the 34 records they read |
| `src/curvyprobes/` | the library (decoder geometry, probes, statistics, experiments) and `curvyprobes` CLI |
| `curvature-experiment/` | one runner script per record, Swiss roll notebooks, robustness checks |
| `tools/animation/` | animations and figures of the geometry |
| `tests/` | test suite |
| `legacy/` | frozen copies of earlier code, used by equivalence tests |

## Citation

```bibtex
@inproceedings{lutterbach2026curvature,
  title     = {Curvature Mismatch and Local Errors in Galaxy Property Estimation},
  author    = {Lutterbach, Austin and Hoy, Angus and Chong, Jasper and Kumar, Aman and Smith, Mike},
  booktitle = {Machine Learning and the Physical Sciences Workshop, NeurIPS},
  year      = {2026}
}
```

## License

MIT; see [`LICENSE`](LICENSE). `src/curvyprobes/third_party/` contains code from
[EffDim](https://github.com/amanasci/EffDim) under its MIT licence
(`src/curvyprobes/third_party/LICENSE-effdim`).
