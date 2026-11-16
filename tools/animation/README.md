# tools/animation/

Toy illustrations of the paper's geometry. Restricted to a curved manifold `M`, a linear readout has intrinsic Hessian
`<w_N, II>`, where `w_N` is the part of the weight normal to `M` and `II` is the second fundamental form. Each `.py`
script writes an interactive `.html` of the same name (plotly.js inlined, so it works offline), and the four animations
also write an `.mp4`. Every number on screen is computed when the script runs.

| Script | Shows |
|---|---|
| `manifold_probe_animation.py` | a ridge readout fitted by gradient descent on a saddle in R^3; at an anchor, the readout's intrinsic Hessian `K = <w_N, II>` against the label's `H` |
| `out_of_sample_probe_animation.py` | the frozen readout on new data off `M`; scaling its bend toward the label helps, reversing the bend hurts, and a random bend of the same strength shows no such asymmetry |
| `probe_normal_split_animation.py` | on a curve in R^2, how a fixed `w` splits into `w_T` and `w_N` as `M` turns, and why only `w_N` reads the bending |
| `probe_sheet_wall_animation.py` | the previous example in 3-D, with the readout drawn as a flat sheet and its restriction to `M` as a bent curve on a wall over `M` |
| `two_simple_labels_figure.py` | a static figure (`.html`, `.png`, `.pdf`) of two labels: one linear in the embedding, whose mismatch vanishes with data, and one linear along `M`, whose mismatch stays |

Where a label is drawn as a height over `M`, that is a projection for display, not an embedding of the graph of `y`.

## Running

Each script declares its own dependencies (PEP 723), so `uv run` leaves `uv.lock` untouched.

```bash
uv run tools/animation/manifold_probe_animation.py --skip-video   # HTML only, a few seconds
uv run tools/animation/manifold_probe_animation.py                # HTML and MP4
uv run tools/animation/two_simple_labels_figure.py                # HTML, PNG and PDF
```

Every script takes `--out-dir DIR`, and the animations also take `--skip-video` and `--fps N`. The MP4 takes several
minutes and needs `ffmpeg` and a Chrome for kaleido (set `BROWSER_PATH` or run `plotly_get_chrome`). The HTML needs
WebGL to play.

The tests in `tests/tools/` check each script's math against finite differences and closed forms, with numpy only:

```bash
uv run --no-project --with numpy==2.5.1 --with pytest==9.1.1 python -m pytest -q tests/tools/test_*_animation.py tests/tools/test_two_simple_labels_figure.py
```
