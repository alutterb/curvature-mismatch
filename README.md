# Curvature Mismatch and Local Errors in Galaxy Property Estimation

Code, data records and LaTeX source for the paper of the same name (Machine Learning and the
Physical Sciences workshop, NeurIPS 2026).

## What the paper shows

A linear readout `y = w.x` is affine in the ambient embedding space, but its restriction to a
curved embedding manifold is not: its intrinsic Hessian is `<w_N, II>`, the manifold's second
fundamental form contracted with the normal component of the readout's weight vector (the
"probe-facing curvature"). The paper turns this identity into a per-object measurement:

- A decoder-based estimate of the second fundamental form, validated on a synthetic in-sphere
  surface with closed-form curvature (direction cosine 0.999, magnitude ratio 1.00, rank 0.94).
- On 86,471 galaxy embeddings from five image encoders, the mismatch between the probe-facing
  curvature and the target's own intrinsic Hessian is associated with local readout accuracy for
  r-band magnitude and photometric redshift, under cross-fitting and across encoders.
- A counterfactual intervention on a local second-order surrogate of the readout: reversing the
  probe-facing bending reduces local accuracy at nearly every anchor, while randomly oriented
  bending of matched strength shows no such asymmetry.

## Layout

| Path | Contents |
|---|---|
| `paper/latex/` | manuscript source (`main.tex`, `references.bib`, NeurIPS 2026 style), figures and their scripts, `check.sh` (build and page check) |
| `paper/generate/` | scripts that write the appendix tables into `main.tex` from the records |
| `paper/records/` | the 34 record files the paper's tables and figures are computed from, with `SHA256SUMS` |
| `paper/tests/` | checks that the generators reproduce `main.tex` byte for byte from `paper/records/` |
| `src/curvyprobes/` | the library: decoder geometry, probes, statistics, experiments (`curvyprobes` CLI) |
| `curvature-experiment/runners/` | one entry script per experiment that produced a record (see its `README.md` and `REPRODUCE.md`) |
| `curvature-experiment/notebooks/` | Swiss roll sanity checks of the decoder curvature instrument |
| `curvature-experiment/results/` | robustness checks (held-out tests, tensor fidelity on a known manifold, rank of II) |
| `tools/animation/` | explanatory animations and figures of the geometry |
| `tests/`, `legacy/` | the test suite, and frozen copies of earlier code kept for equivalence tests |

`paper/README.md` maps every table, figure and number in the paper to its generator, record,
runner and modules.

## Reproducing

Requirements: Linux x86-64 and [uv](https://docs.astral.sh/uv/). The lock file pins Python 3.14
and CPU-only PyTorch.

```bash
uv sync --frozen
uv run pytest -q                                   # test suite; data-gated tests skip without the full record store
uv run pytest paper/tests                           # the appendix tables regenerate byte for byte from paper/records/
```

Tables and figures from the committed records:

```bash
uv run python paper/generate/appendix_gen.py               # rewrites Appendices A-D in paper/latex/main.tex
uv run python paper/latex/figures/make_fig_intervention.py # Figure 1
uv run python paper/latex/figures/make_fig1.py             # the Appendix E figure
bash paper/latex/check.sh                                  # builds the PDF (XeLaTeX with Liberation fonts, and pdfLaTeX) and checks the page limit
```

`check.sh` needs a TeX Live installation with XeLaTeX, BibTeX and the Liberation fonts, and
`pdfinfo`/`pdftotext` (poppler); its output is `paper/latex/preview_times_metric.pdf`. The plain
build from `paper/latex/` (`pdflatex main && bibtex main && pdflatex main && pdflatex main`, or
Overleaf) also needs the Times fonts of TeX Live's `psnfss` collection.

Regenerating the records themselves starts from the public embeddings
(`UniverseTBD/pu-embeddings`, physics test split) and catalogue labels (`Smith42/galaxies`,
revision `v2.0`) and takes hours of CPU/GPU time per encoder. The exact runner invocations,
inputs and caveats are in `curvature-experiment/REPRODUCE.md`. The scripts read records from
`EFFDIM_CACHE_DIR` when it is set, otherwise from `paper/records/`.

## Citation

```bibtex
@inproceedings{lutterbach2026curvature,
  title     = {Curvature Mismatch and Local Errors in Galaxy Property Estimation},
  author    = {Lutterbach, Austin and Hoy, Angus and Chong, Jasper and Kumar, Aman and Smith, Mike},
  booktitle = {Machine Learning and the Physical Sciences Workshop, NeurIPS},
  year      = {2026}
}
```

## Acknowledgements

The k-nearest-neighbour helper and four intrinsic-dimension estimators in
`src/curvyprobes/third_party/` are copied from EffDim (https://github.com/amanasci/EffDim) under
its MIT licence (`src/curvyprobes/third_party/LICENSE-effdim`).

## License

MIT; see [`LICENSE`](LICENSE).
