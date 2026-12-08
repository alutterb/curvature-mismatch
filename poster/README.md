# poster/

The ML4PS 2026 poster for the camera-ready paper in `paper/latex/main.tex`.

- `poster.tex`: the source. It is 61 cm wide and 85 cm tall, in portrait, which is the NeurIPS 2026 workshop size. The ML4PS 2026 page gives no poster size.
- `poster.pdf`: the built poster, which prints at 100%.
- `poster.png`: a 100 dpi preview.
- `figures/make_poster_fig.py`: redraws the paper's Figure 1 at poster size, with plain-word labels. It reads the same records with the same loaders and asserts the same legend percentages as `paper/latex/figures/make_fig_tstar_by_bending.py`.
- `figures/make_qr.py`: draws the two QR codes in the top corners as filled TikZ squares (code: the GitHub repository; paper: arXiv), locally with segno.

Every number and claim on the poster comes from `main.tex`. For where each number comes from, see `paper/LEDGER.md`.

## Building

From the repository root:

```bash
uv run python poster/figures/make_poster_fig.py             # writes poster/figures/poster_fig1.pdf
uv run --script poster/figures/make_qr.py                  # writes poster/figures/qr_code.tex and qr_paper.tex
( cd poster && lualatex poster.tex && lualatex poster.tex )
pdftoppm -r 100 -png -singlefile poster/poster.pdf poster/poster
```

The build needs LuaLaTeX and two system fonts, Open Sans and Noto Sans Math.
