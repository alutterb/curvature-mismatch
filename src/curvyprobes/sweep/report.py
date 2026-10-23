"""The scaling sweep's SCALING_REPORT.md (published comparison, ladder) and the QM9 report, computed from the records.

Moved from curvature-experiment/sweep/aggregate.py (P3 step 11); the tables, figures and orchestration stay in
curvyprobes.sweep.aggregate."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np

from curvyprobes.reports.extract import (  # type: ignore[attr-defined]
    LABELS,
    cf_summary,
    read_rows,
    sign_test,
    split_cells,
)
from curvyprobes.sweep.aggregate import ALIGN, ALIGN_EXPECT, ALPHA, EXPECT_TEXT, MISMATCH, EncData, _ok
from curvyprobes.sweep.jobs import JOB_SUFFIXES


# ------------------------------------------------------------------ report
def _guard_lines(data: List[EncData]) -> List[str]:
    L = ["", "## Reproduction guard (robust job)", ""]
    for x in data:
        if not x.robust_rows:
            continue
        g = next((r for r in x.robust_rows if r.get("row") == "guard" and r.get("passed") is True), None)
        L.append(
            f"- {x.enc.name}: {g['mode']} PASS, {g['n_split']} split cells and {g['n_cf']} counterfactual values, "
            f"max |diff| {g['max_abs_diff_split']:.2g} (split), {g['max_abs_diff_cf']:.2g} (counterfactual)"
            if g
            else f"- {x.enc.name}: no guard row"
        )
    no_robust = [x.enc.name for x in data if not x.robust_rows]
    L.append(f"- not run: {', '.join(no_robust) if no_robust else 'none'}")
    return L


def _stale_lines(data: List[EncData]) -> List[str]:
    L = ["", "## Stale encoders", ""]
    stale = [x for x in data if x.stale not in (None, "not checked")]
    unchecked = [x.enc.name for x in data if x.stale == "not checked"]
    L += [f"- {x.enc.name}: {x.stale}" for x in stale]
    if unchecked:
        L.append(f"- not checked: {', '.join(unchecked)}")
    if not stale and not unchecked:
        L.append("- none")
    return L


def _report(data: List[EncData], n_total: int, published_dir: Optional[Path] = None) -> str:
    # xs holds (encoder, cell) pairs, then the pairs with a usable cell, then encoders, section by section
    xs: List[Tuple[EncData, Optional[Dict[str, Any]]]] | List[Tuple[EncData, Dict[str, Any]]] | List[EncData]
    have = [x for x in data if x.has_any]
    done = [x for x in data if x.complete]
    L = [
        f"{len(have)} of {n_total} encoders have records",
        f"{len(done)} of {n_total} encoders complete all {len(JOB_SUFFIXES)} jobs",
        "",
    ]
    breaks: Dict[str, List[str]] = {}

    L += ["## (a) Mismatch partial negative and significant (main_xfit record)", ""]
    for lab in LABELS:
        xs = [(x, x.part("main_xfit", lab, MISMATCH)) for x in data]
        xs = [(x, v) for x, v in xs if _ok(v)]
        good = [x for x, v in xs if v["partial"] < 0 and v["p"] <= ALPHA]
        L.append(f"- {lab}: {len(good)} of {len(xs)}")
        breaks[f"(a) mismatch negative and significant, {lab}"] = [x.enc.name for x, _ in xs if x not in good]
    L += [
        "",
        "## (b) Alignment partial sign and significance (main_xfit record)",
        "",
        "Paper's claim per label (main.tex): mag_r and photo_z positive and significant; stellar_mass non-significant; "
        'smooth_fraction no stated claim ("less consistent"). Exceptions are encoders that do not match their label\'s claim.',
        "",
    ]
    for lab in LABELS:
        xs = [(x, x.part("main_xfit", lab, ALIGN)) for x in data]
        xs = [(x, v) for x, v in xs if _ok(v)]
        neg = [x for x, v in xs if v["partial"] < 0 and v["p"] <= ALPHA]
        pos = [x for x, v in xs if v["partial"] > 0 and v["p"] <= ALPHA]
        ns = [x for x, _ in xs if x not in neg and x not in pos]
        exp = ALIGN_EXPECT[lab]
        claim = {
            "pos_sig": "paper claim: positive-significant",
            "nonsig": "paper claim: non-significant",
            None: "no paper claim",
        }[exp]
        L.append(
            f"- {lab}: {len(neg)} negative-significant / {len(pos)} positive-significant / "
            f"{len(ns)} non-significant (of {len(xs)}); {claim}"
        )
        if exp is not None:
            match = pos if exp == "pos_sig" else ns
            breaks[f"(b) alignment {EXPECT_TEXT[exp]}, {lab}"] = [x.enc.name for x, _ in xs if x not in match]
    L += ["", "## (c) Counterfactual: model-normal help exceeds random help, and help > 0.5", ""]
    for lab in LABELS:
        xs = [x for x in data if lab in x.cf]
        g1 = [x for x in xs if x.cf[lab]["S_model"]["help"] > x.cf[lab]["random_qmatched"]["help"]]
        g2 = [x for x in xs if x.cf[lab]["S_model"]["help"] > 0.5]
        L.append(f"- {lab}: help > random help in {len(g1)} of {len(xs)}; help > 0.5 in {len(g2)} of {len(xs)}")
        breaks[f"(c) help > random help, {lab}"] = [x.enc.name for x in xs if x not in g1]
        breaks[f"(c) help > 0.5, {lab}"] = [x.enc.name for x in xs if x not in g2]
    L += ["", "## (c') Counterfactual: sign reversal hurts (model-normal hurt > 0.5 and > random hurt)", ""]
    for lab in LABELS:
        xs = [x for x in data if lab in x.cf]
        g = [
            x
            for x in xs
            if x.cf[lab]["S_model"]["hurt"] > 0.5
            and x.cf[lab]["S_model"]["hurt"] > x.cf[lab]["random_qmatched"]["hurt"]
        ]
        L.append(f"- {lab}: hurt > 0.5 and hurt > random hurt in {len(g)} of {len(xs)}")
        breaks[f"(c') hurt > 0.5 and hurt > random hurt, {lab}"] = [x.enc.name for x in xs if x not in g]
    L += ["", f"## (d) Thinned-anchor sign test p_help < {ALPHA}", ""]
    for lab in LABELS:
        xs = [x for x in data if lab in x.sign and x.sign[lab]["n"]]
        good = [x for x in xs if x.sign[lab]["p_help"] < ALPHA]
        L.append(f"- {lab}: {len(good)} of {len(xs)}")
        breaks[f"(d) sign test p_help < {ALPHA}, {lab}"] = [x.enc.name for x in xs if x not in good]
    L += ["", "## Encoders that break a claim", ""]
    for k, v in breaks.items():
        L.append(f"- {k}: " + (", ".join(v) if v else "none"))
    L += _guard_lines(data)
    L += _stale_lines(data)
    if published_dir is not None:
        L += _section_published(data, published_dir)
    L += _section_ladder(data)
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ published comparison and ladder
PUBLISHED_SPLIT = {"vit_base": "09_physics_probe_facing_split.jsonl"}


VIT_SEEDS = (
    "09_physics_probe_facing_split.jsonl",
    "09_physics_probe_facing_split_seed1.jsonl",
    "09_physics_probe_facing_split_seed2.jsonl",
)


BORDER = (0.01, 0.1)


def _d16_cells(path: Path) -> Dict[Tuple[str, str], Dict[str, Any]]:
    rows = [r for r in read_rows(path) if r.get("row") != "result" or r.get("d") == 16]
    return split_cells(rows)


def seed_tolerance(published_dir: Path) -> Dict[Tuple[str, str], float]:
    seeds = [_d16_cells(Path(published_dir) / f) for f in VIT_SEEDS]
    tol: Dict[Tuple[str, str], float] = {}
    for key in seeds[0]:
        xs = [s[key]["partial"] for s in seeds if _ok(s.get(key))]
        tol[key] = max(abs(a - b) for a in xs for b in xs) if len(xs) > 1 else float("nan")
    return tol


def compare_cell(pub: Optional[Dict[str, Any]], gpu: Optional[Dict[str, Any]], tol: float) -> str:
    if not _ok(pub) or not _ok(gpu):
        return "missing"
    if any(BORDER[0] < v["p"] < BORDER[1] for v in (pub, gpu)):
        return "borderline"
    same = np.sign(pub["partial"]) == np.sign(gpu["partial"]) and (pub["p"] <= ALPHA) == (gpu["p"] <= ALPHA)
    return "agree" if same and abs(pub["partial"] - gpu["partial"]) <= tol else "disagree"


def oof_identity(x: "EncData", published_dir: Path) -> Optional[float]:
    p = Path(published_dir) / PUBLISHED_SPLIT.get(x.enc.name, f"09_physics_probe_facing_split_{x.enc.name}.jsonl")
    pub = {r["label"]: r["global_oof_r2"] for r in read_rows(p) if r.get("row") == "result" and r.get("d") == 16}
    ours = {r["label"]: r["global_oof_r2"] for r in x.rows["main_xfit"] if r.get("row") == "result"}
    diffs = [abs(ours[l] - pub[l]) for l in pub if l in ours]
    return max(diffs) if diffs else None


def _section_published(data: List["EncData"], published_dir: Path) -> List[str]:
    pub_dir = Path(published_dir)
    tol = seed_tolerance(pub_dir)
    L = [
        "",
        "## Published five: sweep GPU versus published CPU",
        "",
        "Per label and column, the sweep's main_xfit multiscale partial against the published record. A cell agrees when "
        f"the sign and significance at {ALPHA} match and |GPU - CPU| is at most the tolerance; tolerance = ViT-B's "
        "published seed spread (seeds 0, 1, 2; the only CPU seed spread that exists), used for all five encoders. "
        f"Borderline: p in ({BORDER[0]}, {BORDER[1]}) on either side, counted separately. -- = no published value.",
        "",
        "| encoder | label | column | published | sweep | result |",
        "|---|---|---|---|---|---|",
    ]
    counts: Dict[str, int] = {}
    oof: List[str] = []
    for x in data:
        if not x.enc.in_paper:
            continue
        pub_cells = _d16_cells(
            pub_dir / PUBLISHED_SPLIT.get(x.enc.name, f"09_physics_probe_facing_split_{x.enc.name}.jsonl")
        )
        for lab in LABELS:
            for c in (MISMATCH, ALIGN):
                pv, gv = pub_cells.get((lab, c)), x.part("main_xfit", lab, c)
                res = compare_cell(pv, gv, tol.get((lab, c), float("nan")))
                counts[res] = counts.get(res, 0) + 1
                fmt: Callable[[Optional[Dict[str, Any]]], str] = lambda v: f"{v['partial']:+.2f}" if _ok(v) else "--"
                L.append(f"| {x.enc.name} | {lab} | {c} | {fmt(pv)} | {fmt(gv)} | {res} |")
        dv = oof_identity(x, pub_dir)
        oof.append(f"OOF R2 identity: {x.enc.name} max |diff| " + ("--" if dv is None else f"{dv:.2g}"))
    L += ["", "Counts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())), ""] + oof
    L += [
        "",
        "Counterfactual (yes/no agreement; there is no CPU seed spread for it):",
        "",
        "| encoder | label | help>0.5 pub/sweep | hurt>0.5 pub/sweep | sign test p<0.05 pub/sweep | agree |",
        "|---|---|---|---|---|---|",
    ]
    for x in data:
        if not x.enc.in_paper:
            continue
        cf_p = pub_dir / f"09_physics_normal_scaling_{x.enc.name}_d16.npz"
        th_p = pub_dir / f"09_physics_normal_scaling_{x.enc.name}_d16_thin.npz"
        pcf = cf_summary(cf_p) if cf_p.exists() else {}
        psg = sign_test(cf_p, th_p) if cf_p.exists() and th_p.exists() else {}
        for lab in LABELS:

            def flags(cf: Dict[str, Any], sg: Dict[str, Any]) -> Optional[Tuple[bool, bool, bool]]:
                if lab not in cf or lab not in sg:
                    return None
                return (cf[lab]["S_model"]["help"] > 0.5, cf[lab]["S_model"]["hurt"] > 0.5, sg[lab]["p_help"] < ALPHA)

            a, b = flags(pcf, psg), flags(x.cf, x.sign)
            yn: Callable[[Optional[Tuple[bool, bool, bool]], int], str] = lambda f, i: (
                "--" if f is None else ("y" if f[i] else "n")
            )
            res = "missing" if a is None or b is None else ("agree" if a == b else "disagree")
            L.append(
                f"| {x.enc.name} | {lab} | {yn(a, 0)}/{yn(b, 0)} | {yn(a, 1)}/{yn(b, 1)} | {yn(a, 2)}/{yn(b, 2)} | {res} |"
            )
    return L


def _section_ladder(data: List["EncData"]) -> List[str]:
    lad = sorted((x for x in data if x.enc.family == "DINOv3"), key=lambda x: x.enc.params)
    if not lad:
        return []
    L = [
        "",
        "## DINOv3 size ladder",
        "",
        "One family, one training recipe. Supports: sign and significance of the partials and the counterfactual pattern "
        "across sizes. Does not support 'the effect scales with size' (D changes with size at fixed d = 16; n = 6). "
        "Spearman with log params is descriptive.",
        "",
        "| encoder | params | label | mismatch (seeds min..max) | alignment (seeds min..max) | help/hurt | mismatch @alpha* |",
        "|---|---|---|---|---|---|---|",
    ]
    for x in lad:
        for lab in LABELS:

            def span(c: str) -> str:
                r = x.robust(lab, c)
                v = x.part("main_xfit", lab, c)
                return ("--" if not _ok(v) else f"{v['partial']:+.2f}") + (
                    "" if r is None else f" ({r[0]:+.2f}..{r[1]:+.2f})"
                )

            cfv = x.cf.get(lab)
            hh = "--" if cfv is None else f"{cfv['S_model']['help']:.2f}/{cfv['S_model']['hurt']:.2f}"
            tuned = next(
                (
                    r
                    for r in x.robust_rows
                    if r.get("row") == "result" and r.get("label") == lab and r.get("alpha_mode") == "tuned"
                ),
                None,
            )
            tv = "--" if tuned is None else f"{tuned['partials']['published_controls'][MISMATCH]['partial']:+.2f}"
            L.append(f"| {x.enc.name} | {x.enc.params:,} | {lab} | {span(MISMATCH)} | {span(ALIGN)} | {hh} | {tv} |")
    from scipy.stats import spearmanr

    L += ["", "Spearman with log params (descriptive):"]
    for lab in LABELS:
        for c in (MISMATCH, ALIGN):
            pts = [
                (math.log(x.enc.params), x.part("main_xfit", lab, c)["partial"])  # type: ignore[index]
                for x in lad
                if _ok(x.part("main_xfit", lab, c))
            ]
            rho = float(spearmanr(*zip(*pts)).statistic) if len(pts) >= 3 else float("nan")
            L.append(f"- {lab} {c}: " + ("--" if rho != rho else f"{rho:+.2f}") + f" (n={len(pts)})")
    return L


# ------------------------------------------------------------------ molecules (QM9)
QM9_REPORT = "QM9_REPORT.md"


MOL_EXTRA_SPLIT = ("main_d16",)


ESTIMATORS = ("mle", "two_nn", "tle", "mind_mlk")


MOL_LIMITS = (
    "- Only ChemFM 1B -> 3B is a model-size pair; the five ChemBERTa-2 models share one architecture "
    "(5M/10M/77M are pretraining-set sizes).",
    "- The MTR models were pretrained on RDKit descriptors including molar refractivity (close to alpha), so alpha is "
    "expected near-linear for them.",
    "- Neighbourhoods (k = 2,048 of 130,744 molecules) cover about 1/64 of the data (galaxies: 1/42).",
    "- Special tokens are inside the mean pool.",
    "- The ChemBERTa-2 tokenizer drops bracket-atom detail ([N+] -> N, [O-] -> O, [nH] -> n), so molecules that differ "
    "only there share an embedding (see Duplicate embeddings); zero nearest-neighbour distances pull their two_nn "
    "estimate below 1.",
    "- ChemFM inputs carry no BOS (token id 1 is the atom 'He') and no trailing eos (its pretraining appended one).",
    "- d = 20 is the cap and sits at an open question from the d = 20 spike findings; the d = 16 baseline covers it.",
)


def read_timing(path: str | Path) -> Optional[dict[str, Any]]:
    """A queue timing file {"exit", "max_rss_kb", "wall_s"}; None when it is empty or truncated."""
    try:
        return cast(dict[str, Any], json.loads(Path(path).read_text()))
    except json.JSONDecodeError:
        return None


def d16_variant(d_run: int) -> str:
    """Claim (a) at d = 16 reads main_d16, or main_xfit where d_run is 16."""
    return "main_xfit" if d_run == 16 else "main_d16"


def _md(v: Optional[Dict[str, Any]]) -> str:
    if not _ok(v):
        return "--"
    return f"{v['partial']:+.2f}" + ("" if v["p"] <= ALPHA else " (ns)")


def _env_rows(x: EncData) -> List[dict[str, Any]]:
    rows = [r for rs in x.rows.values() for r in rs] + list(x.cf_rows) + list(x.robust_rows)
    return [r for r in rows if r.get("row") == "environment"]


def _report_molecules(
    data: List[EncData],
    labels: Sequence[str],
    d_info: Dict[str, Dict[str, Any]],
    d_sha: str,
    synth: Optional[dict[str, Any]],
    timing: Dict[str, dict[str, Any]],
    dups: Optional[dict[str, dict[str, Any]]] = None,
) -> str:
    # xs holds (encoder, cell) pairs, then the pairs with a usable cell, then encoders, section by section
    xs: List[Tuple[EncData, Optional[Dict[str, Any]]]] | List[Tuple[EncData, Dict[str, Any]]] | List[EncData]
    k: str | int  # a breaks key, then a count of environment rows
    n = len(data)
    drun = {x.enc.name: (d_info.get(x.enc.name) or {}).get("d_run") for x in data}
    have = [x for x in data if x.has_any]
    done = [
        x
        for x in data
        if drun[x.enc.name] is not None
        and x.complete
        and (drun[x.enc.name] == 16 or any(r.get("row") == "result" for r in x.rows["main_d16"]))
    ]
    L = [
        f"{len(have)} of {n} encoders have records",
        f"{len(done)} of {n} encoders complete their battery (main_xfit, seed1, seed2, cf, thin, robust; main_d16 where d_run != 16)",
        "",
    ]
    breaks: Dict[str, List[str]] = {}

    L += [
        "## d per encoder",
        "",
        "d_ID = median of mle, two_nn, tle, mind_mlk, rounded half to even (Python round), on a 10,000-row subsample of "
        "the row-normalised embeddings (one shared k-NN, k = 10); d_run = min(d_ID, 20).",
        "",
        "| encoder | D | params | d_ID | d_run | " + " | ".join(ESTIMATORS) + " |",
        "|---|---|---|---|---|" + "---|" * len(ESTIMATORS),
    ]
    for x in data:
        e = d_info.get(x.enc.name)
        est = (
            " | ".join("--" for _ in ESTIMATORS)
            if e is None
            else " | ".join(f"{e['estimates'][k]:.2f}" for k in ESTIMATORS)
        )
        dd = "-- | --" if e is None else f"{e['d_ID']} | {e['d_run']}"
        L.append(f"| {x.enc.name} | {x.enc.dim} | {x.enc.params:,} | {dd} | {est} |")
    with_d = [(x.enc.name, d_info[x.enc.name]["estimates"]) for x in data if d_info.get(x.enc.name) is not None]
    same = sum(1 for _, est in with_d if est["tle"] == est["mle"])
    L += [
        "",
        "In effdim, tle and mle are the same formula (the mean of the per-point Levina-Bickel estimate), so where "
        "tle == mle the median of the four is the mean of mle and the next value in sorted order. The pre-registered d "
        "is kept.",
        "",
        f"- tle equals mle (exact float equality) in {same} of {len(with_d)} encoders",
    ]
    for name, est in with_d:
        order = sorted(ESTIMATORS, key=lambda k: (est[k], ESTIMATORS.index(k)))
        L.append(f"- {name}: middle pair {order[1]}, {order[2]} (d_ID = round of their mean)")

    L += ["", "## Synthetic intrinsic-dimension check (unit spheres)", ""]
    if synth is None:
        L.append("- not run")
    else:
        L += [
            f"Estimate minus true dimension; n = {synth['n']:,} points on a unit sphere of true dimension d, rotated into R^D.",
            "",
            "| true d | D | " + " | ".join(ESTIMATORS) + " |",
            "|---|---|" + "---|" * len(ESTIMATORS),
        ]
        for r in synth["rows"]:
            L.append(
                f"| {r['true_d']} | {r['D']} | "
                + " | ".join(f"{r['estimates'][k] - r['true_d']:+.2f}" for k in ESTIMATORS)
                + " |"
            )
        top = max(r["true_d"] for r in synth["rows"])
        low = [
            k for k in ESTIMATORS if all(r["estimates"][k] < r["true_d"] for r in synth["rows"] if r["true_d"] == top)
        ]
        L += [
            "",
            f"- read low at true d = {top} in every D: {', '.join(low) if low else 'none'} (of {len(ESTIMATORS)})",
        ]

    L += ["", "## Duplicate embeddings", ""]
    if dups is None:
        L.append("- not run")
    else:
        L += ["Rows whose embedding equals another row's exactly (sweep/embedding_duplicates.py).", ""]
        for x in data:
            c = dups.get(x.enc.name)
            L.append(
                f"- {x.enc.name}: --"
                if c is None
                else f"- {x.enc.name}: {c['rows_in_duplicate_groups']:,} of {c['n_rows']:,} rows in {c['duplicate_groups']:,} duplicate groups"
            )

    L += ["", "## (a) Mismatch partial negative and significant"]
    variant: Callable[[EncData], Optional[str]]
    for title, key, variant in (
        ("### at d_run (main_xfit)", "(a) mismatch negative and significant at d_run", lambda x: "main_xfit"),
        (
            "### at d = 16 (main_d16, or main_xfit where d_run = 16)",
            "(a) mismatch negative and significant at d = 16",
            lambda x: None if drun[x.enc.name] is None else d16_variant(drun[x.enc.name]),  # type: ignore[arg-type]
        ),
    ):
        L += ["", title, ""]
        for lab in labels:
            xs = [(x, x.part(variant(x), lab, MISMATCH)) for x in data if variant(x) is not None]  # type: ignore[arg-type]
            xs = [(x, v) for x, v in xs if _ok(v)]
            good = [x for x, v in xs if v["partial"] < 0 and v["p"] <= ALPHA]
            L.append(f"- {lab}: {len(good)} of {len(xs)}")
            breaks[f"{key}, {lab}"] = [x.enc.name for x, _ in xs if x not in good]

    L += ["", "## (c) Counterfactual: model-normal help exceeds random help, and help > 0.5 (at d_run)", ""]
    for lab in labels:
        xs = [x for x in data if lab in x.cf]
        g1 = [x for x in xs if x.cf[lab]["S_model"]["help"] > x.cf[lab]["random_qmatched"]["help"]]
        g2 = [x for x in xs if x.cf[lab]["S_model"]["help"] > 0.5]
        L.append(f"- {lab}: help > random help in {len(g1)} of {len(xs)}; help > 0.5 in {len(g2)} of {len(xs)}")
        breaks[f"(c) help > random help, {lab}"] = [x.enc.name for x in xs if x not in g1]
        breaks[f"(c) help > 0.5, {lab}"] = [x.enc.name for x in xs if x not in g2]
    L += ["", "## (c') Counterfactual: sign reversal hurts (model-normal hurt > 0.5 and > random hurt, at d_run)", ""]
    for lab in labels:
        xs = [x for x in data if lab in x.cf]
        g = [
            x
            for x in xs
            if x.cf[lab]["S_model"]["hurt"] > 0.5
            and x.cf[lab]["S_model"]["hurt"] > x.cf[lab]["random_qmatched"]["hurt"]
        ]
        L.append(f"- {lab}: hurt > 0.5 and hurt > random hurt in {len(g)} of {len(xs)}")
        breaks[f"(c') hurt > 0.5 and hurt > random hurt, {lab}"] = [x.enc.name for x in xs if x not in g]
    L += ["", f"## (d) Thinned-anchor sign test p_help < {ALPHA} (at d_run)", ""]
    for lab in labels:
        xs = [x for x in data if lab in x.sign and x.sign[lab]["n"]]
        good = [x for x in xs if x.sign[lab]["p_help"] < ALPHA]
        L.append(f"- {lab}: {len(good)} of {len(xs)}")
        breaks[f"(d) sign test p_help < {ALPHA}, {lab}"] = [x.enc.name for x in xs if x not in good]

    L += ["", "## Alignment partial (descriptive; no molecular prior for its sign), at d_run", ""]
    for lab in labels:
        xs = [(x, x.part("main_xfit", lab, ALIGN)) for x in data]
        xs = [(x, v) for x, v in xs if _ok(v)]
        neg = [x for x, v in xs if v["partial"] < 0 and v["p"] <= ALPHA]
        pos = [x for x, v in xs if v["partial"] > 0 and v["p"] <= ALPHA]
        L.append(
            f"- {lab}: {len(neg)} negative-significant / {len(pos)} positive-significant / "
            f"{len(xs) - len(neg) - len(pos)} non-significant (of {len(xs)})"
        )

    L += [
        "",
        "## Per encoder and label",
        "",
        "| encoder | d_run | label | mismatch @d_run | alignment @d_run | mismatch @16 | help | random help | hurt | p_help (thinned) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for x in data:
        dr = drun[x.enc.name]
        for lab in labels:
            c, st = x.cf.get(lab), x.sign.get(lab)
            cells = [
                _md(x.part("main_xfit", lab, MISMATCH)),
                _md(x.part("main_xfit", lab, ALIGN)),
                "--" if dr is None else _md(x.part(d16_variant(dr), lab, MISMATCH)),
            ]
            cells += (
                ["--"] * 3
                if c is None
                else [
                    f"{c['S_model']['help']:.2f}",
                    f"{c['random_qmatched']['help']:.2f}",
                    f"{c['S_model']['hurt']:.2f}",
                ]
            )
            cells.append(f"{st['p_help']:.2g}" if st and st["n"] else "--")
            L.append(f"| {x.enc.name} | {'--' if dr is None else dr} | {lab} | " + " | ".join(cells) + " |")

    L += ["", "## Encoders that break a claim", ""]
    for k, v in breaks.items():
        L.append(f"- {k}: " + (", ".join(v) if v else "none"))
    L += _guard_lines(data)
    L += _stale_lines(data)
    L += [
        "",
        "## d file in the environment rows",
        "",
        f"molecules_d.json sha256 {d_sha}; every split, cf and robust record should carry it.",
        "",
    ]
    for x in data:
        envs = _env_rows(x)
        if envs:
            k = sum(1 for r in envs if r.get("d_file_sha256") == d_sha)
            L.append(f"- {x.enc.name}: {k} of {len(envs)} records carry it")
    L += [
        "",
        "## Wall time and peak RSS per job",
        "",
        "Exit 124: killed by the --timeout-h limit.",
        "",
        "| job | exit | wall (h) | peak RSS (GB) |",
        "|---|---|---|---|",
    ]
    for jid in sorted(timing):
        t = timing[jid]
        L.append(f"| {jid} | {t['exit']} | {t['wall_s'] / 3600:.2f} | {t['max_rss_kb'] / 1024**2:.1f} |")
    if not timing:
        L.append("| -- | -- | -- | -- |")
    L += ["", "## Stated limits", ""] + list(MOL_LIMITS)
    return "\n".join(L) + "\n"
