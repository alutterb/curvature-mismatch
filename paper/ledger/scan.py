"""Find the numbers and number words in the rendered text of main.tex and in the text of Figure 1.

A token is a run of digits (with LaTeX thousands separators `{,}` and a decimal point) or a number word. Comments are
stripped first. main.tex is scanned from `\\begin{abstract}` to `\\end{document}`; the figure's PDF through
`pdftotext -layout` (poppler), one line of the figure as laid out per line.

    python paper/ledger/scan.py            # every token, one per line: file:line  token  context
"""
import functools
import re
import subprocess
import sys
from pathlib import Path


LATEX = Path(__file__).resolve().parents[1] / "latex"
FIGURE = "fig1_tstar_by_bending.pdf"
SOURCES = ("main.tex", FIGURE)

WORDS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "half",
         "twice", "third", "thirds", "quarter", "fifth", "tenth", "double", "triple")
TOKEN = re.compile(r"(?<![\w.])(\d+(?:\{,\}\d{3})*(?:\.\d+)?)(?![\w])|\b(" + "|".join(WORDS) + r")\b", re.IGNORECASE)
COMMENT = re.compile(r"(?<!\\)%.*$")
GLUED = re.compile(r"\\[A-Za-z]+(?=\d)")  # a control word written against a number, as in \approx0.33


@functools.lru_cache
def text_lines(name):
    if name.endswith(".pdf"):
        out = subprocess.run(["pdftotext", "-layout", str(LATEX / "figures" / name), "-"], check=True,
                             capture_output=True, text=True).stdout
        return tuple((i, line.strip()) for i, line in enumerate(out.splitlines(), 1))
    lines = (LATEX / name).read_text().splitlines()
    first, last = 0, len(lines)
    if name == "main.tex":
        first, last = (next(i for i, line in enumerate(lines) if line.startswith(s))
                       for s in (r"\begin{abstract}", r"\end{document}"))
    return tuple((i + 1, COMMENT.sub("", lines[i])) for i in range(first, last))


def tokens(name):
    return [(n, m.start(), m.end(), m.group()) for n, line in text_lines(name)
            for m in TOKEN.finditer(GLUED.sub(lambda g: " " * len(g.group()), line))]


if __name__ == "__main__":
    for name in sys.argv[1:] or SOURCES:
        lines = dict(text_lines(name))
        for n, a, b, t in tokens(name):
            print(f"{name}:{n}\t{t}\t{lines[n][max(0, a - 30):b + 20]!r}")
