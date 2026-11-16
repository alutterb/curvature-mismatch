"""Label-Hessian denoising report: probe-facing-split records with --xfit-product, --phi-hessian and
--floor-correction -> one markdown table per question (norms and H/K ratios; partials with local R^2; agreement of
the two methods; the floor-correction sections of reports/hess_floor.py), printed to stdout.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from curvyprobes.config.prereg_labels import PHYSICS_COLUMN
from curvyprobes.reports import hess_floor
from curvyprobes.reports.review_robustness import ENC_ORDER, LABELS


ENC_NAME = {
    "vit_base": "ViT-B",
    "dinov3_vitb16": "DINOv3",
    "clip_base": "CLIP-B",
    "convnext_base": "ConvNeXt-B",
    "vit_large": "ViT-L",
}


NAN = float("nan")


def load(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    """One entry per (encoder, probe, label): the denoise row with its run's environment and result rows attached."""
    out = []
    for path in paths:
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        env = next(r for r in rows if r["row"] == "environment")
        col = env.get("embedding_column") or PHYSICS_COLUMN
        enc = col.removesuffix("_galaxies")
        probe = "alpha*" if env.get("alpha_table") else f"alpha={env['alpha']:g}"
        results = {(r["d"], r["label"]): r for r in rows if r["row"] == "result"}
        for r in rows:
            if r["row"] == "denoise":
                out.append({"encoder": enc, "probe": probe, "env": env, "result": results[(r["d"], r["label"])], **r})
    key = {e: i for i, e in enumerate(ENC_ORDER)}
    out.sort(
        key=lambda r: (
            r["probe"],
            key.get(r["encoder"], 99),
            LABELS.index(r["label"]) if r["label"] in LABELS else 99,
            r["d"],
        )
    )
    return out


def _part(p: Dict[str, Any]) -> str:
    """partial with * for permutation p <= 0.05 and the 32-block interval, † when it excludes zero."""
    b = p.get("boot") or {}
    star = "*" if p.get("p") is not None and p["p"] <= 0.05 else ""
    dag = "†" if b.get("excludes_zero") else ""
    return f"{p['partial']:+.2f}{star}{dag} [{b.get('lo', NAN):+.2f}, {b.get('hi', NAN):+.2f}]"


def _partials(r: Dict[str, Any], section: str) -> Dict[str, Any]:
    return dict((r.get(section) or {}).get("partials", {}))


def _row_name(r: Dict[str, Any]) -> str:
    return f"| {ENC_NAME.get(r['encoder'], r['encoder'])} | {r['probe']} | {r['label']} "


def norms_table(rows: List[Dict[str, Any]]) -> List[str]:
    out = [
        "| encoder | probe | label | ‖H‖ plain | ‖H‖ half-patch | ‖H‖ cross-fit | ‖H‖ φ | ‖K‖ | H/K plain | H/K half-patch | H/K cross-fit | H/K φ | noise share | negative share | φ R² held-out / train (ridge OOF) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        x, f, h = r.get("xfit") or {}, r.get("phi") or {}, r.get("half") or {}
        out.append(
            _row_name(r)
            + f"| {r['plain']['hess_label']:.1f} | {h.get('half_hess_p50', NAN):.1f} | {x.get('xfit_hess_p50', NAN):.1f} | {f.get('phi_hess_p50', NAN):.1f} "
            f"| {r['plain']['pf_full']:.1f} | {r['plain']['hess_label'] / max(r['plain']['pf_full'], 1e-300):.2f} | {h.get('H_over_K_half_medians', NAN):.2f} | {x.get('H_over_K_xfit_medians', NAN):.2f} "
            f"| {f.get('H_over_K_phi_medians', NAN):.2f} | {x.get('noise_share_p50', NAN):.2f} | {x.get('negative_share', NAN):.2f} "
            f"| {f.get('r2_holdout', NAN):.3f} / {f.get('r2_train', NAN):.3f} ({f.get('ridge_oof_r2', NAN):.3f}) |"
        )
    return out


def partials_table(rows: List[Dict[str, Any]]) -> List[str]:
    out = [
        "| encoder | probe | label | hess_label plain | ‖H‖ half mean | ‖H‖ half A | ‖H‖ half B | ⟨A,B⟩ cross-fit | noise energy | ‖Hess φ‖ | mismatch plain | mismatch half mean | mismatch cross-fit | mismatch φ |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        pp = r["plain_partials"]
        xp, fp, hp = _partials(r, "xfit"), _partials(r, "phi"), _partials(r, "half")
        nan: Dict[str, Any] = {"partial": NAN, "p": None, "boot": {}}
        out.append(
            _row_name(r)
            + f"| {_part(pp['hess_label'])} | {_part(hp.get('half_hess_mean', nan))} | {_part(hp.get('half_hess_A', nan))} "
            f"| {_part(hp.get('half_hess_B', nan))} | {_part(xp.get('xfit_hess_sq', nan))} | {_part(xp.get('noise_energy', nan))} "
            f"| {_part(fp.get('phi_hess', nan))} | {_part(pp['hess_mismatch_dec'])} | {_part(hp.get('half_mismatch_mean', nan))} "
            f"| {_part(xp.get('xfit_mismatch_sq', nan))} | {_part(fp.get('phi_mismatch_dec', nan))} |"
        )
    return out


def agreement_table(rows: List[Dict[str, Any]]) -> List[str]:
    out = [
        "| encoder | probe | label | ρ(⟨A,B⟩, ‖Hess φ‖²) | ρ(⟨A,B⟩, ‖H‖² plain) | ρ(‖Hess φ‖, ‖H‖ plain) | cross-fit / φ medians | cos(Hess φ, Hess y) | cos(Hess φ, Hess y on φ's held-out rows) | cos(Hess φ, K) | cos(Hess φ, probe_emp) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        g, f = r.get("agreement") or {}, r.get("phi") or {}
        nan3 = [NAN] * 3
        out.append(
            _row_name(r) + f"| {g.get('rho_xfit_sq_vs_phi_sq', NAN):+.2f} | {g.get('rho_xfit_vs_plain', NAN):+.2f} "
            f"| {g.get('rho_phi_vs_plain', NAN):+.2f} | {g.get('xfit_over_phi_medians', NAN):.2f} "
            f"| {f.get('cos_H_p25_p50_p75', nan3)[1]:+.2f} | {f.get('cos_holdout_y_p25_p50_p75', nan3)[1]:+.2f} "
            f"| {f.get('cos_K_p25_p50_p75', nan3)[1]:+.2f} | {f.get('cos_emp_p25_p50_p75', nan3)[1]:+.2f} |"
        )
    return out


def _count(rows: List[Dict[str, Any]], get: Any) -> str:
    """'n_neg of n (m †)': cells with a negative partial, and those whose interval excludes zero on the negative side."""
    ps = [p for p in (get(r) for r in rows) if p is not None]
    neg = [p for p in ps if p["partial"] < 0]
    dag = [p for p in neg if p["boot"].get("hi", NAN) < 0]
    return f"{len(neg)} of {len(ps)} ({len(dag)} †)"


def summary_table(rows: List[Dict[str, Any]]) -> List[str]:
    out = [
        "| probe | label | hess_label plain | ‖H‖ half mean | ‖H‖ half A | ‖H‖ half B | ⟨A,B⟩ cross-fit | noise energy | ‖Hess φ‖ | mismatch plain | mismatch half mean | mismatch cross-fit | mismatch φ |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for probe in sorted({r["probe"] for r in rows}):
        for label in list(dict.fromkeys(r["label"] for r in rows)):
            sub = [r for r in rows if r["probe"] == probe and r["label"] == label]
            out.append(
                f"| {probe} | {label} "
                f"| {_count(sub, lambda r: r['plain_partials']['hess_label'])} "
                f"| {_count(sub, lambda r: _partials(r, 'half').get('half_hess_mean'))} "
                f"| {_count(sub, lambda r: _partials(r, 'half').get('half_hess_A'))} "
                f"| {_count(sub, lambda r: _partials(r, 'half').get('half_hess_B'))} "
                f"| {_count(sub, lambda r: _partials(r, 'xfit').get('xfit_hess_sq'))} "
                f"| {_count(sub, lambda r: _partials(r, 'xfit').get('noise_energy'))} "
                f"| {_count(sub, lambda r: _partials(r, 'phi').get('phi_hess'))} "
                f"| {_count(sub, lambda r: r['plain_partials']['hess_mismatch_dec'])} "
                f"| {_count(sub, lambda r: _partials(r, 'half').get('half_mismatch_mean'))} "
                f"| {_count(sub, lambda r: _partials(r, 'xfit').get('xfit_mismatch_sq'))} "
                f"| {_count(sub, lambda r: _partials(r, 'phi').get('phi_mismatch_dec'))} |"
            )
    return out


def render(rows: List[Dict[str, Any]]) -> str:
    n_boot = rows[0]["n_boot"] if rows else 0
    heads = sorted({r["env"].get("repo_head") for r in rows})
    lines = [
        "# Label-Hessian denoising: plain vs cross-fit vs φ",
        "",
        f"Generated by `python -m curvyprobes hess-denoise-report` from {len({(r['encoder'], r['probe']) for r in rows})} runs "
        f"(code {', '.join(str(h)[:7] for h in heads)}); medians over anchors; ‖·‖ is the g-norm in the decoder chart, "
        "K = pf_full = ⟨w_N, II⟩, H = Hess_M y. Cross-fit: ⟨Hess_A y, Hess_B y⟩_g on the two random halves of each patch; "
        "‖H‖ cross-fit is the square root of its positive part; noise share = median of 1 − ⟨A,B⟩/‖H_full‖²; negative share = "
        "anchors with ⟨A,B⟩ < 0. Half-patch (the halving control): the plain local quadratic on each 1,024-point half alone, "
        "‖H‖ half-patch = median over anchors of the two halves' norms averaged. φ: a SiLU MLP of the label trained on 80% of the rows with weight decay and early stopping on "
        "the other 20%; Hess φ is the same local quadratic on φ(x) in place of y. φ is evaluated at every row, its own "
        "training rows included, so the agreement table also gives cos(Hess φ, Hess y) with Hess y fitted on φ's held-out "
        "rows only (a leakage-free comparator). H/K plain is the ratio of the two plain medians on the same anchors.",
        "",
        "## 1. Norms and the H/K ratio",
        "",
        *norms_table(rows),
        "",
        "## 2. Partial Spearman with local R² (multi-scale density control)",
        "",
        f"Partial, * permutation p ≤ 0.05, † {rows[0]['n_blocks'] if rows else 32}-block bootstrap 95% interval ({n_boot} resamples) excludes 0; "
        "in the per-label counts † means the interval lies below zero; the interval in brackets. Half columns are the halving control: the plain "
        "‖Hess y‖ (and ‖Hess y − K‖) of each half fit alone, mean = the two halves averaged per anchor. Cross-fit columns rank the signed per-anchor product; noise energy = ‖H_full‖² − ⟨A,B⟩.",
        "",
        *partials_table(rows),
        "",
        "### Cells with a negative partial (and with the interval excluding zero), per label",
        "",
        *summary_table(rows),
        "",
        "## 3. Agreement of the two methods",
        "",
        *agreement_table(rows),
        "",
        *hess_floor.sections(rows, _row_name, _part),
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("record_path", nargs="+")
    p.add_argument("--out", default=None, help="write the markdown here instead of stdout")
    if prog is not None:
        p.prog = prog
    a = p.parse_args(argv)
    text = render(load([Path(x) for x in a.record_path]))
    if a.out:
        Path(a.out).write_text(text)
    else:
        sys.stdout.write(text)
