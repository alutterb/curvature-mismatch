"""TABLE.md of the planted-label test (stage K), from records/: the run, every pre-registered statement with its
value and whether it held, the K1 gains and the K2 captured shares. No value typed by hand.

    python curvature-experiment/results/planted-k/make_table.py [records directory] [output file]
"""

import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
KINDS = ("even", "flip", "linear")
SCORINGS = (("full", "full patch"), ("side", "the anchor's own side"))
BAND_NAMES = ("1", "2-4", "5-8", "9-16", "17-32", "33-64", "65-100", "101-136")


def f(x, digits=3):
    return f"{x:.{digits}f}"


def iv(pair, digits=3):
    return f"[{pair[0]:.{digits}f}, {pair[1]:.{digits}f}]"


def stat(s):
    """A share with its interval: the mean over draws and the block-bootstrap interval."""
    return f"{f(s['mean'])} {iv(s['interval'])}"


def value(v):
    if isinstance(v, list):
        return ", ".join(f"{x:+.3f}" for x in v)
    return f"{v:.3g}" if abs(v) < 0.01 else f(v)


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def run_section(env, done):
    star = ", ".join(f"{a:.3g}" for a in env["alpha_stars"])
    sha = env.get("decoder_sha256")
    decoder = f"{env['decoder']}, sha256 `{sha[:8]}…{sha[-8:]}`" if sha else f"{env['decoder']} (weights not saved)"
    return table(
        ["encoder", "anchors", "code commit", "decoder", "gate: median, 95th percentile", "alpha*", "noise target", "threads", "wall"],
        [[f"`{env['encoder']}` (d = {env['d']})", f"{env['n_anchors']} ({env['positions']})", f"`{env['repo_head'][:7]}`", decoder,
          f"{env['gate_median']:.2g}, {env['gate_p95']:.2g} (limits {env['gate_limits'][0]:g}, {env['gate_limits'][1]:g})", star,
          f(env["noise_target"], 4), str(env["threads"]), f"{done['wall_s'] / 60:.1f} min"]],
    )  # fmt: skip


def marks_section(marks):
    return table(["id", "statement", "value", "result"], [[m["id"], m["statement"], value(m["value"]), f"**{m['result']}**"] for m in marks])


def k1_section(k1):
    out = [f"{k1['n_anchors']} anchors; {k1['n_outside_pilot']} of them outside the pilot. Median over anchors, with the block-bootstrap interval; "
           "in round brackets the median on the anchors outside the pilot.", ""]  # fmt: skip
    cell = lambda s: f"{f(s['median'])} {iv(s['interval'])} ({f(s['outside_pilot'])})"
    out += table(
        ["penalty", "16 strongest", "36 weakest", "strongest minus weakest", "best-read tenth", "worst-read tenth"],
        [[f"{p['alpha']:.3g}", cell(p["strong"]), cell(p["weak"]), f"{f(p['contrast']['value'])} {iv(p['contrast']['interval'])}",
          cell(p["best"]), cell(p["worst"])] for p in k1["penalties"]],
    )  # fmt: skip
    names = BAND_NAMES if len(k1["bands"]) == len(BAND_NAMES) else [f"{lo + 1}-{hi}" for lo, hi in k1["bands"]]
    out += ["Gain by band of decoder strength (strongest first), median over anchors:", ""]
    out += table(
        ["patterns", "sigma_k / sigma_1", "R2 of the flat readout"] + [f"gain, alpha = {p['alpha']:.3g}" for p in k1["penalties"]],
        [[n, f(k1["sigma_ratio_by_band"][b]), f(k1["r2_flat_by_band"][b])] + [f(p["bands"][b]) for p in k1["penalties"]] for b, n in enumerate(names)],
    )  # fmt: skip
    out += ["Recorded without a prediction:", ""]
    out += table(
        ["penalty", "16 strongest, 36 weakest scored on folds 3 and 4", "anchors where strongest reads above weakest",
         f"energy in the 16 strongest patterns: best-read, worst-read tenth (chance {f(k1['chance_share'])})",
         "height variance over s^4/2: best-read, worst-read tenth"],
        [[f"{p['alpha']:.3g}", f"{f(p['strong_eval'])}, {f(p['weak_eval'])}", f(p["contrast"]["share_anchors_strong_above_weak"]),
          f"{f(p['share_best'])}, {f(p['share_worst'])}", f"{f(p['height_best'], 2)}, {f(p['height_worst'], 2)}"] for p in k1["penalties"]],
    )  # fmt: skip
    return out


def k2_section(k2, env):
    stars = [f"{a:.3g}" for a in env["alpha_stars"]]
    lines = [f"{k2['n_anchors']} anchors, {k2['n_scored_side']} scored on their own side ({k2['n_whole_patch_on_side']} with the whole patch on one "
             f"side; own-side neighbours, 5th / 50th / 95th percentile: {' / '.join(f'{x:.0f}' for x in k2['side_rows_p05_p50_p95'])}). "
             "Captured share of the planted curved part, pooled over anchors: mean over the eight draws, with the block-bootstrap interval. "
             f"alpha* = {', '.join(stars)}. R is the global probe's share at alpha* over the local probe's.", ""]  # fmt: skip
    for version, local, title in (("clean", "local_light", "noise-free"), ("noisy", "local_selected", "with label noise at the real level")):
        against = "local at 0.01" if local == "local_light" else "local at its selected penalty"
        for scoring, name in SCORINGS:
            lines += [f"### {title}, scored on {name}", ""]
            head = ["kind", "global, alpha = 100"] + [f"global, alpha* = {star}" for star in stars]
            head += ["global, alpha = 0.001", "local, 0.01", "local, 0.316"]
            head += ["local, selected penalty", "selected penalty per draw"] if version == "noisy" else []
            rows = []
            for kind in KINDS:
                s = k2["shares"][version][scoring][kind]
                probes = ["global_100"] + [f"global_star_{star}" for star in stars] + ["global_ols", "local_light", "local_heavy"]
                row = [kind] + [stat(s[p]) for p in probes]
                if version == "noisy":
                    row += [stat(s["local_selected"]), ", ".join(f"{a:.3g}" for a in k2["noise"]["selected_alpha"]["noisy"][scoring][kind])]
                ratios = [k2["ratios"][star][version][scoring][kind] for star in stars]
                rows.append(row + [f"{f(r['value'])} {iv(r['interval'])}" for r in ratios])
            lines += table(head + [f"R at alpha* = {star}, against {against}" for star in stars], rows)
            for star in stars:
                d = k2["ratios"][star][version][scoring]["flip_minus_even"]
                lines += [f"R(flip) minus R(even) at alpha* = {star}: {f(d['value'])} {iv(d['interval'])}.", ""]
    lines += ["### per draw, scored on the anchor's own side", ""]
    rows = []
    for version in ("clean", "noisy"):
        local = "local_light" if version == "clean" else "local_selected"
        for star in stars:
            side = k2["ratios"][star][version]["side"]
            for j in range(len(side["even"]["draws"])):
                cells = [version, star, str(j)]
                for kind in ("even", "flip"):
                    s = k2["shares"][version]["side"][kind]
                    cells += [f(s[f"global_star_{star}"]["draws"][j]), f(s[local]["draws"][j]), f(side[kind]["draws"][j])]
                rows.append(cells + [f"{side['flip']['draws'][j] - side['even']['draws'][j]:+.3f}"])
    lines += table(["labels", "alpha*", "draw", "even: global alpha*", "even: local", "even: ratio", "flip: global alpha*", "flip: local",
                    "flip: ratio", "flip ratio minus even ratio"], rows)  # fmt: skip
    lines += ["### noise", "", f"Target share of a patch's label variance left by the label's chart quadratic: {f(k2['noise']['target'], 4)}. "
              "Noise standard deviation per draw, in units of the label's standard deviation over all rows:", ""]  # fmt: skip
    lines += table(["kind"] + [f"draw {j}" for j in range(len(k2["noise"]["variance"]["even"]))],
                   [[kind] + [f(v**0.5) for v in k2["noise"]["variance"][kind]] for kind in KINDS])  # fmt: skip
    lines += ["### recorded without a prediction", "", "Medians over anchors and draws, noise-free labels:", ""]
    rows = []
    for scoring, name in SCORINGS:
        for kind in KINDS:
            d = k2["descriptors"][scoring][kind]
            rows.append([name, kind, f(d["curved"]), f(d["not_quadratic"]), f(d["r2_flat"]), f(d["r2_local_light"]),
                         f(d["r2_global"]["global_100"])] + [f(d["r2_global"][f"global_star_{star}"]) for star in stars])  # fmt: skip
    lines += table(["scoring", "kind", "curved part's share of the patch variance", "share the chart quadratic does not fit", "local R2: flat readout",
                    "local R2: local probe at 0.01", "local R2: global probe at alpha = 100"]
                   + [f"local R2: global probe at alpha* = {star}" for star in stars], rows)  # fmt: skip
    return lines


def build(records):
    out = ["# Planted labels on the real embeddings (stage K): tables", "",
           "Written by `make_table.py` from `records/`; see `README.md` for the reading and `PREREGISTRATION.md` for the design.", ""]  # fmt: skip
    for path in sorted(Path(records).glob("planted_k_*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        by = {name: [r for r in rows if r["row"] == name] for name in ("environment", "k1", "k2", "mark", "done")}
        env = by["environment"][0]
        out += [f"## {env['encoder']}: the run", ""] + run_section(env, by["done"][0])
        out += [f"## {env['encoder']}: pre-registered statements", ""] + marks_section(by["mark"])
        if by["k1"]:
            out += [f"## {env['encoder']}: K1, which curvature a probe on one neighbourhood reads", ""] + k1_section(by["k1"][0])
        if by["k2"]:
            out += [f"## {env['encoder']}: K2, one weight against a probe per neighbourhood", ""] + k2_section(by["k2"][0], env)
    return "\n".join(out).rstrip() + "\n"


if __name__ == "__main__":
    records = sys.argv[1] if len(sys.argv) > 1 else HERE / "records"
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "TABLE.md"
    target.write_text(build(records))
    print(f"wrote {target}")
