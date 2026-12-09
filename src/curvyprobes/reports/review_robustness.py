"""Review robustness report: records -> REPORT.md, one rebuttal-ready table per concern.

Moved from runners/11_review_robustness_report.py (P3 step 10).
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from curvyprobes.storage.paths import experiment_root


DEFAULT_OUT = experiment_root() / "results" / "review-robustness"
MISMATCH, ALIGN = "hess_mismatch_emp", "align_cos_tan"
ENC_ORDER = ["vit_base", "dinov3_vitb16", "clip_base", "convnext_base", "vit_large"]
LABELS = ["mag_r", "photo_z", "smooth_fraction", "stellar_mass"]
PROBES = (("published", "alpha=100"), ("tuned", "alpha*"))

CONCERN2_TEXT = "alpha* is chosen by RidgeCV (leave-one-out) on all rows and sets the global probe w (and so w_N, the geometry columns and the counterfactual); the local R2 outcome uses out-of-fold predictions whose alpha is chosen inside each outer fold (fold alphas column). The two can differ. `grid edge` marks alpha* at the end of the grid "
CONCERN2_TAIL = "): the optimum is then not interior and the tuned w is the least regularised the grid allows. p-values are anchor-level permutation p's; Concern 4 gives dependence-aware intervals, which are the ones to quote."
CONCERN3_TEXT = "Extended controls = published controls + label-Hessian norm + local label roughness (1 - the label's linear R2 in the decoder's tangent chart; it shares J and g^-1 with the Hessian estimate). With the label-Hessian norm as a control the mismatch partial measures the part of the mismatch the label's own curvature does not explain; a sign change from the published-controls column signals suppression and should be read with care. Held-out: out-of-sample Delta R2 of local R2 from adding mismatch and alignment to the extended controls, fit on half the overlap blocks, scored on the rest (20 splits; ranks)."
CONCERN4_TEXT = "Cluster bootstrap: 32 overlap blocks (average linkage on 1 - neighbourhood overlap), 2000 resamples of whole blocks, 95% percentile interval; excludes-0 at 16 and 64 blocks as sensitivity. Adjacent blocks still share boundary points, so these intervals are more honest than anchor-level permutation, not exact. Thinned: anchors with pairwise overlap <= 0.10 (low power)."
CONCERN5_TEXT = "Which baseline each result uses: every counterfactual number in the manuscript -- the Section 4 figure (make_fig_intervention.py) and the appendix counterfactual and sign-test tables (help/hurt, t*, sign tests) -- uses variant `S_model`: the data readout's tangent-plus-radial part w_T.x + w_rad.x is kept exactly on the neighbours (the exact ambient baseline), and only the scaled term is the decoder's second-order in-sphere term (1/2)<w_S, II^S>(u,u). Variant `S` scales the data-side in-sphere readout w_S.x instead, so at t = 1 it is exactly the global probe's own readout (with a local intercept). The median absolute difference below is therefore |local R2(surrogate) - local R2(probe)| at t = 1, per anchor; the probe here is the in-sample global ridge, not the out-of-fold probe whose local R2 is the outcome in Concerns 2-4."
LIMITATION_TEXT = "On a known manifold (results/tensor-fidelity) the label-Hessian estimate has the right direction but a magnitude error of 29 to 118 percent of unknown sign; on real labels about 85 percent of its energy is label noise (results/ksplit). The partials above are rank-based and unaffected; any claim about mismatch magnitudes would be."


def load(paths: List[Path]) -> Dict[str, Any]:
    """Environment, guard and result rows of the records (a later result row of the same cell replaces the earlier)."""
    env: List[Dict[str, Any]] = []
    guard: List[Dict[str, Any]] = []
    results: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for path in paths:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["row"] == "environment":
                env.append(r)
            elif r["row"] == "guard":
                guard.append(r)
            elif r["row"] == "result":
                results[(r["encoder"], r["label"], r["alpha_mode"])] = r
    return {"env": env, "guard": guard, "rows": list(results.values())}


def _f(v: float | None, fmt: str = "+.3f") -> str:
    return "--" if v is None else format(v, fmt)


def _p(v: float | None) -> str:
    return "--" if v is None else f"{v:.3f}" if v >= 0.001 else "<0.001"


def _get(rows: List[Dict[str, Any]], enc: str, lab: str, mode: str) -> Optional[Dict[str, Any]]:
    return next((r for r in rows if r["encoder"] == enc and r["label"] == lab and r["alpha_mode"] == mode), None)


def _encs(rows: List[Dict[str, Any]]) -> List[str]:
    present = {r["encoder"] for r in rows}
    return [e for e in ENC_ORDER if e in present] + sorted(present - set(ENC_ORDER))


def _folds(v: Optional[Sequence[float]]) -> str:
    if not v:
        return "--"
    return f"{v[0]:.3g} x{len(v)}" if all(a == v[0] for a in v) else "/".join(f"{a:.3g}" for a in v)


def _guard_line(g: Dict[str, Any]) -> str:
    line = f"- {g['encoder']}: guard: {g['mode']} {'PASS' if g['passed'] else 'FAIL'}"
    if "n_split" in g:
        line += f" -- reproduced at alpha = 100: {g['n_split']} split cells and {g['n_cf']} counterfactual values, max |diff| {g['max_abs_diff_split']:.2g} (split), {g['max_abs_diff_cf']:.2g} (counterfactual); tolerance {g.get('tolerance', '--')}"
    return line


def _cells(
    rows: List[Dict[str, Any]], probes: Sequence[Tuple[str, str]] = PROBES
) -> List[Tuple[str, str, str, Dict[str, Any]]]:
    """(encoder, label, probe title, row) of every cell present: encoders in _encs order, then LABELS, then probes."""
    return [
        (e, lab, title, r) for e in _encs(rows) for lab in LABELS for mode, title in probes
        if (r := _get(rows, e, lab, mode)) is not None
    ]


def _concern2_row(e: str, lab: str, a: Dict[str, Any], b: Dict[str, Any], edge: str) -> str:
    pa, pb = a["partials"]["published_controls"], b["partials"]["published_controls"]
    sa, sb = a["cf"]["S_model"], b["cf"]["S_model"]
    return f"| {e} | {lab} | {b['alpha']:.3g}{edge} | {_folds(b.get('fold_alphas'))} | {a['global_oof_r2']:.3f} | {b['global_oof_r2']:.3f} | {_f(pa[MISMATCH]['partial'])} ({_p(pa[MISMATCH]['p'])}) | {_f(pb[MISMATCH]['partial'])} ({_p(pb[MISMATCH]['p'])}) | {_f(pa[ALIGN]['partial'])} ({_p(pa[ALIGN]['p'])}) | {_f(pb[ALIGN]['partial'])} ({_p(pb[ALIGN]['p'])}) | {sa['help']:.2f}/{sa['hurt']:.2f} | {sb['help']:.2f}/{sb['hurt']:.2f} | {a['cf']['random_qmatched']['help']:.2f}/{b['cf']['random_qmatched']['help']:.2f} | {sa['t_star']:.2f}/{sb['t_star']:.2f} | {_p(a['sign_test']['p_help'])}/{_p(b['sign_test']['p_help'])} |"


def _concern3_row(e: str, lab: str, r: Dict[str, Any]) -> str:
    pe, h = r["partials"]["extended_controls"], r["heldout"]
    return f"| {e} | {lab} | {_f(r['partials']['published_controls'][MISMATCH]['partial'])} | {_f(pe[MISMATCH]['partial'])} ({_p(pe[MISMATCH]['p'])}) | {_f(pe[ALIGN]['partial'])} ({_p(pe[ALIGN]['p'])}) | {_f(h['median'])} [{_f(h['p05'])}, {_f(h['p95'])}] | {h['frac_pos']:.2f} |"


def _concern4_row(e: str, lab: str, title: str, r: Dict[str, Any], c: str) -> str:
    b, t = {G: r["bootstrap"][G][c] for G in ("16", "32", "64")}, r["thinned"][c]
    yn = "/".join("y" if b[G]["excludes_zero"] else "n" for G in ("16", "32", "64"))
    return f"| {e} | {lab} | {title} | {c} | {_f(r['partials']['published_controls'][c]['partial'])} | [{_f(b['32']['lo'])}, {_f(b['32']['hi'])}] | {yn} | {_f(t['partial'])} ({_p(t['p'])}, {t['n_kept']}) |"


def _concern5_row(e: str, lab: str, title: str, r: Dict[str, Any]) -> str:
    s = r["surrogate"]
    return f"| {e} | {lab} | {title} | {_f(s['spearman'])} | {s['median_abs_diff']:.4f} | {s['n']} |"


def write_report(data: Dict[str, Any], out_dir: Path) -> None:
    """Write out_dir/REPORT.md, one table per review concern."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = data["rows"]
    grid = next((g["alpha_grid"] for g in data["env"] if g.get("alpha_grid")), None)
    edges = (min(grid), max(grid)) if grid else (None, None)
    grid_text = f"({edges[0]:.3g}..{edges[1]:.3g}" if grid else "(grid not recorded"
    lines = [
        "# Review robustness (concerns 2-5)", "",
        "All numbers recomputed from the published decoder geometry (sha256-verified). Mismatch = `hess_mismatch_emp`, alignment = `align_cos_tan`, partial Spearman with the published multi-scale controls unless stated.",
        "", *(_guard_line(g) for g in data["guard"]), "",
        "## Concern 2: validation-tuned probe", "", CONCERN2_TEXT + grid_text + CONCERN2_TAIL, "",
        "| encoder | label | alpha* | fold alphas | OOF R2 @100 | OOF R2 @alpha* | mismatch @100 (p) | mismatch @alpha* (p) | align @100 (p) | align @alpha* (p) | help/hurt @100 | help/hurt @alpha* | random-null help @100/@alpha* | median t* @100/@alpha* | thinned sign-test p(help) @100/@alpha* |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in _encs(rows):
        for lab in LABELS:
            a, b = _get(rows, e, lab, "published"), _get(rows, e, lab, "tuned")
            if a is not None and b is not None:
                lines.append(_concern2_row(e, lab, a, b, " (grid edge)" if grid and b["alpha"] in edges else ""))
    for mode, title in PROBES:
        lines += [
            "", f"## Concern 3: added value beyond target difficulty ({title})", "", CONCERN3_TEXT, "",
            "| encoder | label | mismatch published ctl | mismatch extended ctl (p) | align extended ctl (p) | held-out Delta R2 median [p05, p95] | splits > 0 |",
            "|---|---|---|---|---|---|---|",
            *(_concern3_row(e, lab, r) for e, lab, _, r in _cells(rows, [(mode, title)])),
        ]
    lines += [
        "", "## Concern 4: dependence across anchors", "", CONCERN4_TEXT, "",
        "| encoder | label | probe | column | partial | 95% CI (32 blocks) | excl. 0 at 16/32/64 | thinned partial (p, n) |",
        "|---|---|---|---|---|---|---|---|",
        *(_concern4_row(e, lab, title, r, c) for e, lab, title, r in _cells(rows) for c in (MISMATCH, ALIGN)),
        "", "## Concern 5: surrogate definition and fidelity", "", CONCERN5_TEXT, "",
        "| encoder | label | probe | Spearman(S_model, S) | median abs diff | n |",
        "|---|---|---|---|---|---|",
        *(_concern5_row(e, lab, title, r) for e, lab, title, r in _cells(rows)),
        "", "## Limitation", "", LIMITATION_TEXT, "",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(lines))


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    """Command line: records -> REPORT.md."""
    parser = argparse.ArgumentParser(description=str(__doc__).splitlines()[0])
    parser.add_argument("--record-path", nargs="+", required=True)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    if prog is not None:
        parser.prog = prog  # cli.py: --help and argparse errors name the runner file
    args = parser.parse_args(argv)
    data = load([Path(x) for x in args.record_path])
    write_report(data, Path(args.out_dir))
    print(f"{len(data['rows'])} result rows -> {args.out_dir}")
