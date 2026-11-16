# tools/animation/

Toy illustrations of the paper's geometry: restricted to a curved manifold `M`, a linear readout has intrinsic
Hessian `<w_N, II>`. Each `.py` script writes the `.html` of the same name (interactive, plotly.js inlined, works
offline) and, for the four animations, an `.mp4`. Every number on screen is computed when the script runs.

| Script | Shows |
|---|---|
| `manifold_probe_animation.py` | a ridge readout fitted by gradient descent on a saddle in R^3; at an anchor, the readout's intrinsic Hessian `K = <w_N, II>` against the label's `H` |
| `out_of_sample_probe_animation.py` | the frozen readout on new data off `M`, and the paper's counterfactual: bending toward the label helps, reversing it hurts, a random bend of matched strength has no such asymmetry |
| `probe_normal_split_animation.py` | on a curve in R^2, how a fixed `w` splits into `w_T` and `w_N` as `M` turns, and why only `w_N` reads the bending |
| `probe_sheet_wall_animation.py` | the previous example in 3-D: the readout as a flat sheet, its restriction to `M` as a bent curve on a wall over `M` |
| `two_simple_labels_figure.py` | static figure (`.html`, `.png`, `.pdf`): a label linear in the embedding (mismatch vanishes with data) against a label linear along `M` (mismatch stays) |

The label drawn as a height over `M` is a projection for display, not an embedding of the graph of `y`.

## Running

Each script declares its own dependencies (PEP 723), so `uv run` leaves `uv.lock` untouched.

```bash
uv run tools/animation/manifold_probe_animation.py --skip-video   # HTML only, a few seconds
uv run tools/animation/manifold_probe_animation.py                # HTML and MP4
uv run tools/animation/two_simple_labels_figure.py                # HTML, PNG and PDF
```

Every script takes `--out-dir DIR`; the animations also take `--skip-video` and `--fps N`. The MP4 needs `ffmpeg`
and a Chrome for kaleido (set `BROWSER_PATH` or run `plotly_get_chrome`) and takes several minutes. Playing the HTML
needs WebGL.

Tests of each script's math against finite differences and closed forms (`tests/tools/`, numpy only):

```bash
uv run --no-project --with numpy==2.5.1 --with pytest==9.1.1 python -m pytest -q tests/tools/test_*_animation.py tests/tools/test_two_simple_labels_figure.py
```
