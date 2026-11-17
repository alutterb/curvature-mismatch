"""Check paper/LEDGER.md against the paper and the records.

    uv run python paper/ledger/check.py            # coverage and text checks, then every fast group's values
    uv run python paper/ledger/check.py --slow     # also rerun the slow groups (minutes)

Three checks, each a list of problems (empty when the ledger holds):
1. coverage: every number and number word in the rendered text of main.tex and in the text of Figure 1 sits inside
   the printed text of a ledger row on its line, or inside a match of an exclusion pattern;
2. text: each row's printed text is on its line, and for `round` and `setting` rows its numbers agree with the value;
3. values: each row's value equals what its group prints now (slow groups: what their fast stand-in reads from the
   committed outputs, unless --slow).
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scan  # noqa: E402
import values as V  # noqa: E402

LEDGER = HERE.parent / "LEDGER.md"
KINDS = ("round", "setting", "approx", "claim", "table", "flagged")
WORD_NUM = {w: i for i, w in enumerate(("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                                        "ten", "eleven", "twelve"))}
EXPONENT = re.compile(r"R\^2|\^\{[^}]*\}|\^\d|_\{[^}]*\}|_\d")
SETTINGS = re.compile(r"\\alpha\s*=\s*[\d.]+|\b[dknt]\s*=\s*-?[\d{},]+")
# a digit glued to a letter or underscore (dinov3_vitb16, seed0, d16) is part of a name, not a number
NUM = re.compile(r"(?<![A-Za-z_\d.])[-+−]?\d+(?:\{,\}\d{3}|,\d{3})*(?:\.\d+)?|\b(?:" + "|".join(WORD_NUM) + r")\b", re.IGNORECASE)


def _cells(line):
    """The cells of a Markdown table row; `|` inside backticks does not split."""
    out, cur, code = [], "", False
    for ch in line.strip()[1:-1]:
        if ch == "`":
            code = not code
        if ch == "|" and not code:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return out + [cur.strip()]


def _table(text, header):
    """Rows (dicts) of the first Markdown table whose header row starts with `header`."""
    lines = text.splitlines()
    i = next(i for i, s in enumerate(lines) if s.startswith(header))
    keys = _cells(lines[i])
    rows = []
    for s in lines[i + 2:]:
        if not s.startswith("|"):
            break
        rows.append(dict(zip(keys, _cells(s))))
    return rows


def _unquote(s):
    return s[1:-1] if s.startswith("`") and s.endswith("`") else s


def load(path=LEDGER):
    """(items, exclusions) of the ledger."""
    text = Path(path).read_text()
    items = []
    for r in _table(text, "| id | where |"):
        f, lines = r["where"].split(",")[0].split(":")
        a, _, b = lines.partition("-")
        items.append({**r, "file": f, "lines": range(int(a), int(b or a) + 1), "printed": _unquote(r["printed"]),
                      "value": _unquote(r["value"]), "group": r["command"].split()[-1].strip("`")})
    excl = [{**r, "regex": re.compile(_unquote(r["pattern"]))} for r in _table(text, "| category | pattern |")]
    return items, excl


def _clean(s):
    return s.replace("$", "").replace("--", " to ").replace("–", " to ").replace("−", "-")


def _number(t):
    return float(WORD_NUM[t.lower()]) if t.lower() in WORD_NUM else float(re.sub(r"\{,\}|,", "", t))


def tokens(s):
    """(text, number) pairs in order of appearance; the two ends of each 'a to b' range in ascending order, so a range
    printed high to low pairs with a value printed low to high."""
    s = _clean(s).replace("\\,", "")
    ms = list(NUM.finditer(s))
    out = [(m.group(0), _number(m.group(0))) for m in ms]
    i = 0
    while i < len(ms) - 1:
        if re.fullmatch(r"\s*to\s*", s[ms[i].end():ms[i + 1].start()]):
            out[i:i + 2] = sorted(out[i:i + 2], key=lambda x: x[1])
            i += 2
        else:
            i += 1
    return out


def numbers(s):
    """Numbers in a printed LaTeX snippet or a value string, number words as integers."""
    return [n for _, n in tokens(s)]


def _decimals(t):
    t = re.sub(r"\{,\}|,", "", t)
    return len(t.split(".")[1]) if "." in t else 0


def _round(v, d):
    """Half away from zero, as the paper rounds; the value carries six decimals, so ties are real ties."""
    q = 10 ** d
    return (1 if v >= 0 else -1) * int(abs(v) * q + 0.5 + 1e-9) / q


def rounding(printed, value):
    """Problems with a `round` row: each printed number is a value rounded to the printed precision (percent when the
    printed text has \\%), pairing them in order of appearance; a single printed number stands for every value."""
    printed = SETTINGS.sub(" ", EXPONENT.sub(" ", printed))
    pt, vv = tokens(printed), numbers(value)
    scale = 100.0 if "%" in printed else 1.0  # \\% in main.tex, a bare % in the figure
    if len(pt) == 1 and len(vv) > 1:
        pt = pt * len(vv)
    if len(pt) != len(vv):
        return [f"{len(pt)} numbers printed, {len(vv)} in the value"]
    bad = []
    for (t, p), v in zip(pt, (x * scale for x in vv)):
        if t.lower() in WORD_NUM:
            ok = p == v
        else:
            ok = abs(_round(v, _decimals(t)) - p) < 1e-9 or (p == 0 and abs(v) < 0.5 * 10 ** -_decimals(t))
        if not ok:
            bad.append(f"printed {t} but the value gives {v:g}")
    return bad


def setting(printed, value):
    """Problems with a `setting` row: each number printed (exponents and indices aside) must appear in the value."""
    have = numbers(value)
    return [f"printed {p:g} not in the value" for p in numbers(EXPONENT.sub(" ", printed))
            if not any(abs(p - h) < 1e-9 for h in have)]


def coverage(items, excl):
    """Tokens of the paper that no row and no exclusion covers."""
    spans = {}
    for it in items:
        lines = dict(scan.text_lines(it["file"]))
        for n in it["lines"]:
            s = lines.get(n, "")
            if it["kind"] == "table":
                spans.setdefault((it["file"], n), []).append((0, len(s)))
                continue
            for m in re.finditer(re.escape(it["printed"]), s):
                spans.setdefault((it["file"], n), []).append(m.span())
    for f in scan.SOURCES:
        for n, s in scan.text_lines(f):
            for ex in excl:
                spans.setdefault((f, n), []).extend(m.span() for m in ex["regex"].finditer(s))
    return [f"{f}:{n} {t!r}" for f in scan.SOURCES for n, a, b, t in scan.tokens(f)
            if not any(x <= a and b <= y for x, y in spans.get((f, n), []))]


def text(items):
    """Rows whose printed text is not on their line, or whose numbers disagree with their value."""
    bad = []
    for it in items:
        lines = dict(scan.text_lines(it["file"]))
        where = f"{it['id']} ({it['where']})"
        if it["kind"] not in KINDS:
            bad.append(f"{where}: unknown kind {it['kind']!r}")
        if it["kind"] == "table":
            continue
        if not any(it["printed"] in lines.get(n, "") for n in it["lines"]):
            bad.append(f"{where}: printed text not on the line: {it['printed']!r}")
        elif it["kind"] == "round":
            bad += [f"{where}: {p}" for p in rounding(it["printed"], it["value"])]
        elif it["kind"] == "setting":
            bad += [f"{where}: {p}" for p in setting(it["printed"], it["value"])]
    return bad


def tables(items):
    """Table rows whose value is not the digest of the block in main.tex."""
    import g_tables

    bad = []
    for it in items:
        if it["kind"] == "table":
            _, name = g_tables.BLOCKS[it["value id"].removeprefix("tab.")]
            digest = g_tables.main_tex_digest(name)
            if digest not in it["value"]:
                bad.append(f"{it['id']}: main.tex block digest {digest} is not the ledger's")
    return bad


def drift(items, slow=False):
    """Rows whose value differs from what their group prints now."""
    groups = {}
    for it in items:
        g = it["group"] if slow or it["group"] not in V.FAST_STAND_IN else V.FAST_STAND_IN[it["group"]]
        if g not in groups:
            groups[g] = dict(V.values(g))
        got = groups[g].get(it["value id"])
        if got is None:
            yield f"{it['id']}: group {g} prints no {it['value id']}"
        elif got != it["value"]:
            yield f"{it['id']}: ledger {it['value']!r}, {g} prints {got!r}"


def size(items):
    """The ledger's Size line: rows by kind and by group."""
    def count(key, order):
        n = {k: sum(it[key] == k for it in items) for k in order}
        return ", ".join(f"{k} {v}" for k, v in n.items() if v)

    return (f"{len(items)} rows. By kind: {count('kind', KINDS)}. "
            f"By group: {count('group', V.GROUPS)}.")


def listing(items, path=LEDGER):
    """Flagged rows missing from the Disagreements table (or listed there but not flagged), and a stale Size line."""
    text = Path(path).read_text()
    listed = {r["id"] for r in _table(text, "| id | printed |")}
    flagged = {it["id"] for it in items if it["kind"] == "flagged"}
    bad = [f"{i}: flagged but not under Disagreements" for i in sorted(flagged - listed)]
    bad += [f"{i}: under Disagreements but not flagged" for i in sorted(listed - flagged)]
    if f"## Size\n\n{size(items)}\n" not in text:
        bad.append(f"Size line is stale; it should read: {size(items)}")
    return bad


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    items, excl = load()
    problems = (coverage(items, excl) + text(items) + tables(items) + listing(items)
                + list(drift(items, slow="--slow" in argv)))
    print("\n".join(problems) or f"ledger holds: {len(items)} rows, {len(excl)} exclusion patterns")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
