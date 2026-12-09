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
from collections import Counter, defaultdict
from itertools import takewhile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan  # noqa: E402
import values  # noqa: E402


LEDGER = Path(__file__).resolve().parents[1] / "LEDGER.md"

KINDS = ("round", "setting", "approx", "claim", "table", "flagged")
WORD_NUM = {w: i for i, w in enumerate(("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                                        "ten", "eleven", "twelve"))}
EXPONENT = re.compile(r"R\^2|\^\{[^}]*\}|\^\d|_\{[^}]*\}|_\d")
SETTINGS = re.compile(r"\\alpha\s*=\s*[\d.]+|\b[dknt]\s*=\s*-?[\d{},]+")
# a digit glued to a letter or underscore (dinov3_vitb16, seed0, d16) is part of a name, not a number
NUM = re.compile(r"(?<![A-Za-z_\d.])[-+−]?\d+(?:\{,\}\d{3}|,\d{3})*(?:\.\d+)?|\b(?:" + "|".join(WORD_NUM) + r")\b", re.IGNORECASE)


def _unquote(s):
    """s without the backticks around it, if it has them."""
    return s[1:-1] if len(s) >= 2 and s[0] == s[-1] == "`" else s


def numbers(s):
    return [n for _, n in tokens(s)]


def _line(file, n):
    """Line n of a file's text, or "" if it has none."""
    return dict(scan.text_lines(file)).get(n, "")


def _cells(row):
    """The cells of a Markdown table row, split on `|` outside backticks."""
    cells, cell, quoted = [], "", False
    for ch in row.strip()[1:-1]:
        if ch == "`":
            quoted = not quoted
        if ch == "|" and not quoted:
            cells.append(cell.strip())
            cell = ""
        else:
            cell += ch
    return cells + [cell.strip()]


def _table(text, header):
    """The rows (dicts) of the table whose header line starts with header."""
    lines = text.splitlines()
    i = next(i for i, line in enumerate(lines) if line.startswith(header))
    keys = _cells(lines[i])
    return [dict(zip(keys, _cells(line))) for line in takewhile(lambda line: line.startswith("|"), lines[i + 2:])]


def load(path=LEDGER):
    text = Path(path).read_text()
    items = []
    for row in _table(text, "| id | where |"):
        file, lines = row["where"].split(",")[0].split(":")
        a, _, b = lines.partition("-")
        items.append(row | {"file": file, "lines": range(int(a), int(b or a) + 1), "printed": _unquote(row["printed"]),
                            "value": _unquote(row["value"]), "group": row["command"].split()[-1].strip("`")})
    return items, [row | {"regex": re.compile(_unquote(row["pattern"]))} for row in _table(text, "| category | pattern |")]


def tokens(s):
    """The numbers of s as (text, number) pairs, with the two ends of each 'a to b' range in ascending order, so a range
    printed high to low pairs with a value printed low to high."""
    s = s.replace("$", "").replace("--", " to ").replace("–", " to ").replace("−", "-").replace(r"\,", "")
    matches = list(NUM.finditer(s))
    pairs = [(t, WORD_NUM[t.lower()] if t.lower() in WORD_NUM else float(t.replace("{,}", "").replace(",", "")))
             for t in (m.group() for m in matches)]
    i = 0
    while i < len(pairs) - 1:
        if re.fullmatch(r"\s*to\s*", s[matches[i].end():matches[i + 1].start()]):
            pairs[i:i + 2] = sorted(pairs[i:i + 2], key=lambda p: p[1])
            i += 2
        else:
            i += 1
    return pairs


def rounding(printed, value):
    pt, vv = tokens(SETTINGS.sub(" ", EXPONENT.sub(" ", printed))), numbers(value)
    scale = 100 if "%" in re.sub(r"[\^_]\{[^}]*\}", "", printed) else 1
    if len(pt) == 1 and len(vv) > 1:
        pt = pt * len(vv)
    if len(pt) != len(vv):
        return [f"{len(pt)} numbers printed, {len(vv)} in the value"]
    problems = []
    for (t, p), v in zip(pt, vv):
        v = v * scale
        d = len(t.replace("{,}", "").replace(",", "").partition(".")[2])  # decimals printed
        rounded = (1 if v >= 0 else -1) * int(abs(v) * 10**d + 0.5 + 1e-9) / 10**d  # half away from zero
        ok = p == v if t.lower() in WORD_NUM else abs(rounded - p) < 1e-9 or (p == 0 and abs(v) < 0.5 * 10**-d)
        if not ok:
            problems.append(f"printed {t} but the value gives {v:g}")
    return problems


def setting(printed, value):
    vv = numbers(value)
    return [f"printed {p:g} not in the value" for p in numbers(EXPONENT.sub(" ", printed))
            if not any(abs(p - v) < 1e-9 for v in vv)]


def coverage(items, excl):
    covered = defaultdict(list)  # (file, line) -> spans
    for it in items:
        for n in it["lines"]:
            line = _line(it["file"], n)
            covered[it["file"], n] += [(0, len(line))] if it["kind"] == "table" else [
                m.span() for m in re.finditer(re.escape(it["printed"]), line)]
    for f in scan.SOURCES:
        for n, line in scan.text_lines(f):
            covered[f, n] += [m.span() for ex in excl for m in ex["regex"].finditer(line)]
    return [f"{f}:{n} {t!r}" for f in scan.SOURCES for n, a, b, t in scan.tokens(f)
            if not any(x <= a and b <= y for x, y in covered[f, n])]


def text(items):
    problems = []
    for it in items:
        where = f"{it['id']} ({it['where']})"
        if it["kind"] not in KINDS:
            problems.append(f"{where}: unknown kind {it['kind']!r}")
        elif it["kind"] == "table":
            continue
        elif not any(it["printed"] in _line(it["file"], n) for n in it["lines"]):
            problems.append(f"{where}: printed text not on the line: {it['printed']!r}")
        elif it["kind"] in ("round", "setting"):
            rule = rounding if it["kind"] == "round" else setting
            problems += [f"{where}: {p}" for p in rule(it["printed"], it["value"])]
    return problems


def tables(items):
    import g_tables
    digests = [(it, g_tables.main_tex_digest(g_tables.BLOCKS[it["value id"].removeprefix("tab.")][1]))
               for it in items if it["kind"] == "table"]
    return [f"{it['id']}: main.tex block digest {d} is not the ledger's" for it, d in digests if d not in it["value"]]


def drift(items, slow=False):
    printed = {}  # group -> {value id: value}
    for it in items:
        g = it["group"] if slow else values.FAST_STAND_IN.get(it["group"], it["group"])
        if g not in printed:
            printed[g] = dict(values.values(g))
        got = printed[g].get(it["value id"])
        if got is None:
            yield f"{it['id']}: group {g} prints no {it['value id']}"
        elif got != it["value"]:
            yield f"{it['id']}: ledger {it['value']!r}, {g} prints {got!r}"


def size(items):
    kinds, groups = Counter(it["kind"] for it in items), Counter(it["group"] for it in items)
    by_kind = ", ".join(f"{k} {kinds[k]}" for k in KINDS if kinds[k])
    by_group = ", ".join(f"{g} {groups[g]}" for g in values.GROUPS if groups[g])
    return f"{len(items)} rows. By kind: {by_kind}. By group: {by_group}."


def listing(items, path=LEDGER):
    text = Path(path).read_text()
    listed = {row["id"] for row in _table(text, "| id | printed |")}
    flagged = {it["id"] for it in items if it["kind"] == "flagged"}
    problems = [f"{i}: flagged but not under Disagreements" for i in sorted(flagged - listed)]
    problems += [f"{i}: under Disagreements but not flagged" for i in sorted(listed - flagged)]
    if f"## Size\n\n{size(items)}\n" not in text:
        problems.append(f"Size line is stale; it should read: {size(items)}")
    return problems


def main(argv=None):
    items, excl = load()
    problems = coverage(items, excl) + text(items) + tables(items) + listing(items)
    problems += drift(items, slow="--slow" in (sys.argv[1:] if argv is None else argv))
    print("\n".join(problems) if problems else f"ledger holds: {len(items)} rows, {len(excl)} exclusion patterns")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
