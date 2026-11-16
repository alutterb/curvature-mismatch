# Curvature Mismatch and Local Errors in Galaxy Property Estimation

Code, records, replication notebooks and LaTeX source for the paper of the same name (Machine Learning and the
Physical Sciences workshop at NeurIPS 2026). Repository: <https://github.com/alutterb/galaxy-curvature>.

Restricted to a curved embedding manifold, a linear probe `y = w.x` bends: its intrinsic Hessian is `<w_N, II>`, the
manifold's second fundamental form contracted with the normal part of `w`. The paper estimates `II` from a decoder and
checks the estimate on a surface of known curvature. It then fits probes to 86,471 galaxy embeddings from five
pretrained encoders and scales each probe's bend at 512 anchors. In most neighbourhoods the bend matches the label's own
curvature and keeping it improves the local fit; where it does not match, removing it wins more often. Correcting the
bend in every neighbourhood raises held-out local R² by 0.006 to 0.010 on galaxies. Appendix C repeats the correction on
QM9 molecules.

## Environment

Linux x86-64 and [uv](https://docs.astral.sh/uv/). The lock file pins Python 3.14.7 and CPU-only PyTorch; nothing in
the reproduction path below needs a GPU.

```bash
uv python install 3.14.7
uv sync --frozen
```

## Reproduce the paper

Every number in the paper comes from a record committed here. The steps below recompute them from those records, in
this order. Times are wall clock on a laptop CPU (Intel Core i7-1280P).

1. **Tests** (CPU, 4 s for the paper's tests, about 40 minutes for the whole suite):

   ```bash
   uv run pytest -q paper/tests tests/data_gated   # the tables of main.tex regenerate byte for byte; Section 5's shares
   uv run pytest -q                                # everything
   ```

   On that laptop the whole suite gives 1,030 passed, 2 skipped and 6 failed. Five of the failures are stored-golden
   cases in `tests/golden/`, where a geometry file's hash (and in one case a PDF's bytes) differs from the stored
   golden on this machine. The sixth is `tests/integration/test_qm9_e2e.py::test_molecule_battery_end_to_end_on_cpu`,
   which the research repository's CI deselects. The research repository's own code fails the same six in the same way
   on that machine, so the failures come from the machine and not from this snapshot.
2. **Every number, the tables and Figure 1** from `paper/records/` and `curvature-experiment/results/` (CPU, about a
   second each). `paper/LEDGER.md` gives each number of the paper with the command that prints it;
   `uv run python paper/ledger/check.py` checks all of them against the paper and the records in 40 s:

   ```bash
   uv run python paper/generate/appendix_gen.py           # Appendix A, Table tab:xenc (spliced into main.tex)
   uv run python paper/generate/hess_floor_table_gen.py   # Appendix B, Table tab:floor (spliced into main.tex)
   uv run python paper/generate/paper_numbers.py          # Sections 2 and 5, response page, Limitations
   uv run python paper/generate/additive_gen.py           # Section 5, the additive test
   uv run python paper/generate/alpha_star_table_gen.py   # Limitations, the surrogate gap at both penalties
   uv run python paper/latex/figures/make_fig_intervention.py   # Figure 1 (2 s)
   ```

   `git diff paper/latex/main.tex` stays empty. The Figure 1 PNG the script writes has sha256 `157fc6c8b6a1…`, the
   same as the authors' build; the PDF differs only in its metadata.
3. **Result tables** of each stage (CPU, under a second each unless noted): `make_table.py` in
   `curvature-experiment/results/{geom-control,planted-k,real-r1,local-probes,qm9-local-probes}/`,
   `python -m curvyprobes hess-denoise-report records/*.jsonl --out TABLE.md` in `results/hess-denoise/`,
   `python -m curvyprobes review-checks-summary records --out .` in `results/review-checks/` (11 s), and
   `python curvature-experiment/results/review-checks/neighbourhood_thirds.py` (5 s; where the probe fits worst). Each
   rewrites its committed file without changes.
4. **Replication notebooks** 10.3 to 10.7 (CPU, 2 to 9 minutes each, 26 minutes in all). They need the ViT-B
   embedding entry, a public input that is not committed. `uv run python tools/data/build_vit_base_embeddings.py
   --store <dir>` downloads 245 MB from Hugging Face and writes it in about a minute; then set `EFFDIM_CACHE_DIR=<dir>`.
   Notebook 10.6 also needs MoLFormer-XL's QM9 embeddings (`QM9_EMBEDDINGS`, 402 MB, which take a GPU to build). The
   decoders are committed. `curvature-experiment/README.md` has the table of notebooks and the commands.
5. **The PDF** (TeX Live with XeLaTeX and Liberation fonts, and poppler): `cd paper/latex && latexmk -pdf main.tex`
   (3 s), or `bash paper/latex/check.sh` (12 s), which builds it with Times metrics and checks the page layout: 10
   pages, the response page alone on page 5 and the References from page 6.

Making the records themselves needs data and compute the repository does not hold:

- **Galaxy records** (everything under `paper/records/` and `curvature-experiment/results/*/records/` except QM9 and the
  synthetic runs) read the galaxy label table (`Smith42/galaxies`, revision `v2.0`, split `test`; the runners check
  its sha256). Most stages also read the stored per-anchor decoder geometry, about 400 MB per encoder and not
  published. Each run took minutes to hours on a remote CPU server. `curvature-experiment/README.md` lists every
  runner with its options and inputs.
- **Decoder fits** take from 40 minutes to hours per encoder (the QM9 decoder took 55 minutes on the server's CPU), and
  a refit on other hardware is not expected to match the stored geometry bit for bit. The known-manifold tensor check
  ran on a GPU.
- **QM9 embeddings** need MoLFormer-XL run over 130,744 molecules (GPU recommended); the molecule table and labels are
  committed.
- **The additive test's summaries** were made from 78 MB per-encoder Gram arrays that are not published; the paper's
  numbers are read from the committed summaries.

## Layout

| Path | Contents |
|---|---|
| `paper/` | manuscript source (`latex/`), table and figure generators (`generate/`, `latex/figures/`), the records they read (`records/`), and `README.md`, which maps each paper element to its code and records |
| `curvature-experiment/` | runners, one directory of records and write-up per stage (`results/`), the replication notebooks, the two decoders, the QM9 molecule table |
| `src/curvyprobes/` | the library and the `python -m curvyprobes` command line: decoder geometry, probes, statistics, every experiment |
| `results/` | ViT-B follow-ups the paper cites: the linear-readout floor, nonlinear gain, split-half reliability, curvature split |
| `tools/` | the embedding-entry builder (`data/`), scripts behind `results/`, record comparison, animations of the geometry |
| `tests/` | unit, integration and golden tests |
| `legacy/` | frozen copies of earlier code, used by equivalence tests |

## Citation

```bibtex
@inproceedings{lutterbach2026curvature,
  title     = {Curvature Mismatch and Local Errors in Galaxy Property Estimation},
  author    = {Lutterbach, Austin and Hoy, Angus and Kumar, Aman and Chong, Jasper and Smith, Michael J.},
  booktitle = {Machine Learning and the Physical Sciences Workshop, NeurIPS},
  year      = {2026}
}
```

## License

MIT; see [`LICENSE`](LICENSE). `src/curvyprobes/third_party/` contains code from
[EffDim](https://github.com/amanasci/EffDim) under its MIT licence
(`src/curvyprobes/third_party/LICENSE-effdim`).
