# Curvature Mismatch and Local Errors in Galaxy Property Estimation

Code, records, replication notebooks and LaTeX source for the paper of the same name (Machine Learning and the
Physical Sciences workshop at NeurIPS 2026). Repository: <https://github.com/alutterb/galaxy-curvature>.

A linear probe `y = w.x` evaluated on a curved embedding manifold has a nonzero intrinsic Hessian, `<w_N, II>`: the
manifold's second fundamental form contracted with the normal part of `w`. The paper estimates it from a decoder,
checks the estimate on a surface of known curvature, and intervenes on it for probes fitted to 86,471 galaxy
embeddings from five pretrained encoders. Keeping the inherited bending improves the local fit where it matches the
label's own curvature, as it does in most neighbourhoods; where it does not, removing it wins more often. Correcting
the bend in every neighbourhood raises held-out local R² by 0.006 to 0.010 on galaxies, and the same test on QM9
molecules is in the appendix.

## Environment

Linux x86-64 and [uv](https://docs.astral.sh/uv/). The lock file pins Python 3.14.7 and CPU-only PyTorch; nothing in
the reproduction path below needs a GPU.

```bash
uv python install 3.14.7
uv sync --frozen
```

## Reproduce the paper

Every number in the paper traces to a record committed here. The steps below recompute them from those records, in
this order; times are wall clock on a CPU workstation (TIMEHOST).

PAPERSTEPS

What this path does not do is make the records. That needs data and compute the repository does not hold:

- **Galaxy records** (everything under `paper/records/` and `curvature-experiment/results/*/records/` except QM9 and the
  synthetic runs) read the galaxy label table (`Smith42/galaxies`, revision `v2.0`, split `test`; the runners check
  its sha256) and, for most stages, the stored per-anchor decoder geometry (about 400 MB per encoder, not
  published). Each run took minutes to hours on a remote CPU server. `curvature-experiment/README.md` lists every
  runner, its options and its inputs.
- **Decoder fits and the known-manifold checks** (tensor fidelity, the instrument check) ran on a GPU; a CPU refit
  works but takes hours per encoder, and a refit on other hardware is not expected to match the stored geometry
  bit for bit.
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
  author    = {Lutterbach, Austin and Hoy, Angus and Chong, Jasper and Kumar, Aman and Smith, Mike},
  booktitle = {Machine Learning and the Physical Sciences Workshop, NeurIPS},
  year      = {2026}
}
```

## License

MIT; see [`LICENSE`](LICENSE). `src/curvyprobes/third_party/` contains code from
[EffDim](https://github.com/amanasci/EffDim) under its MIT licence
(`src/curvyprobes/third_party/LICENSE-effdim`).
