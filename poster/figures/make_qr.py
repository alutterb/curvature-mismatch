# /// script
# requires-python = ">=3.10"
# dependencies = ["segno==1.6.6"]
# ///
"""QR codes for the poster's top corners, built locally with segno (no web service).

Run from the repository root: `uv run --script poster/figures/make_qr.py`. Writes qr_paper.tex and qr_code.tex beside this file: each
TikZ path of filled unit squares (one per run of dark modules in a row), which poster.tex scales to size. Filled
squares, not strokes, so no renderer leaves gaps between rows. No quiet zone is drawn: the poster keeps at least four
modules of white around each code.
"""
from pathlib import Path

import segno

HERE = Path(__file__).resolve().parent
CODES = {"qr_paper": "https://arxiv.org/abs/2611.29224", "qr_code": "https://github.com/alutterb/curvature-mismatch"}

for name, url in CODES.items():
    qr = segno.make(url, error="m", micro=False)
    rows = [list(r) for r in qr.matrix]
    n = len(rows)
    rects = []
    for i, row in enumerate(rows):
        j = 0
        while j < n:
            if row[j]:
                k = j
                while k < n and row[k]:
                    k += 1
                rects.append(f"({j},{n - i - 1}) rectangle ({k},{n - i})")
                j = k
            else:
                j += 1
    body = "\n  ".join(rects)
    (HERE / f"{name}.tex").write_text(f"% {url}: QR version {qr.version}, error level M, {n} x {n} modules "
                                      f"(make_qr.py)\n\\fill\n  {body};\n\\path (0,0) (0,{n}) ({n},{n}) ({n},0);\n")
    print(f"wrote {name}.tex: {url} (version {qr.version}, {n} modules)")
