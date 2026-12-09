"""The alpha* comparison table (probes/alpha_star.py), from the records. No values typed by hand.

Per encoder run and label: alpha*, global OOF R^2 at alpha = 100 and at alpha*, and the paper's mismatch column
(hess_mismatch_dec), the alignment (align_cos_tan) and the median t* of the decoder shape term (S_model), each at
alpha = 100 -> alpha*. Markdown, for the owner's review: * permutation p <= 0.05 (multi-scale control), dagger the
32-block bootstrap 95% interval excludes 0. alpha = 100 cells come from the paper's records; alpha* cells from the
alpha-star records directory, and stay "--" until those records exist.

    python paper/generate/alpha_star_table_gen.py [--alpha-star-dir DIR]
"""
import argparse
import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ALPHA_STAR, LABELS, RECORDS, rows  # noqa: E402


DEC, ALIGN = "hess_mismatch_dec", "align_cos_tan"
RUNS = [("ViT-B", 16, "vit_base"), ("ViT-B", 20, "vit_base"), ("DINOv3", 16, "dinov3_vitb16"),
        ("CLIP-B", 16, "clip_base"), ("ConvNeXt-B", 16, "convnext_base"), ("ViT-L", 16, "vit_large")]
HEADER = [
    "| run | label | alpha* | R² 100 → α* | mismatch (dec) 100 → α* | alignment 100 → α* | t* 100 → α* "
    "| surrogate ρ / median abs. diff 100 → α* |",
    "|---|---|---|---|---|---|---|---|",
]
FOOTER = ("Partial Spearman with local R² under the multi-scale density control. * permutation p ≤ 0.05; "
          "† 32-block bootstrap 95% interval excludes 0 (d = 16 only). Surrogate: Spearman and median absolute "
          "difference of the S_model and exact S change in local R² at t = 1 (d = 16 only). -- record not yet run.")


def results(path):
    return [r for r in rows(path) if r.get("row") == "result"]


def t_star(npz_path, label):
    npz_path = Path(npz_path)
    if not npz_path.exists():
        return None
    z = np.load(npz_path)
    if f"{label}:S_model:eq" not in z:
        return None
    eq, qq = z[f"{label}:S_model:eq"], z[f"{label}:S_model:qq"]
    m = np.isfinite(eq)
    return float(np.median(eq[m] / np.maximum(qq[m], 1e-300)))


def stat(split_row, boot_row, col):
    if split_row is None:
        return None
    v = split_row["columns"][col]["multiscale"]
    boot = {} if boot_row is None else boot_row["bootstrap"]["32"]
    return {"partial": v["partial"], "sig": v["p"] <= 0.05, "ci": boot[col]["excludes_zero"] if col in boot else None}


def cells(records=RECORDS, alpha_star_dir=ALPHA_STAR):
    records, alpha_star_dir = Path(records), Path(alpha_star_dir)
    out = []
    for enc, d, stem in RUNS:
        name100 = "09_physics_probe_facing_split.jsonl" if stem == "vit_base" else f"09_physics_probe_facing_split_{stem}.jsonl"
        s100 = {(r["label"], r["d"]): r for r in results(records / name100)}
        s_star = {(r["label"], r["d"]): r for r in results(alpha_star_dir / f"09_physics_probe_facing_split_alpha_star_{stem}.jsonl")}
        sel = {r["label"]: r for r in results(alpha_star_dir / f"12_alpha_select_{stem}.jsonl")}
        boot = {} if d != 16 else {(r["label"], r["alpha_mode"]): r
                                   for r in results(alpha_star_dir / f"11_review_robustness_alpha_star_{stem}.jsonl")}
        for lab in LABELS:
            r100, rs, se = s100.get((lab, d)), s_star.get((lab, d)), sel.get(lab)
            b100, bs = boot.get((lab, "published")), boot.get((lab, "alpha_star"))
            r2_star = rs["global_oof_r2"] if rs else (se["oof_r2"] if se else None)
            out.append({
                "run": f"{enc}, d={d}",
                "label": lab,
                "alpha_star": se["alpha_star"] if se else None,
                "at_grid_edge": bool(se and se["at_grid_edge"]),
                "r2_100": r100["global_oof_r2"] if r100 else None,
                "r2_star": r2_star,
                "dec_100": stat(r100, b100, DEC),
                "dec_star": stat(rs, bs, DEC),
                "align_100": stat(r100, b100, ALIGN),
                "align_star": stat(rs, bs, ALIGN),
                "t_100": t_star(records / f"09_physics_normal_scaling_{stem}_d{d}.npz", lab),
                "t_star": t_star(alpha_star_dir / f"09_physics_normal_scaling_alpha_star_{stem}_d{d}.npz", lab),
                "surr_100": b100.get("surrogate") if b100 else None,
                "surr_star": bs.get("surrogate") if bs else None,
            })
    return out


def claim_bar(cs, key):
    """Per label: in how many d = 16 encoder runs the dec mismatch partial is negative with its 32-block interval
    excluding 0 (probes/alpha_star.py: the association holds for a label at 3 of 5)."""
    bar = {}
    for lab in LABELS:
        vs = [c[key] for c in cs if c["label"] == lab and c["run"].endswith("d=16")]
        known = [v for v in vs if v is not None and v["ci"] is not None]
        k = sum(v["partial"] < 0 and v["ci"] for v in known)
        bar[lab] = {"count": k, "of": len(vs), "known": len(known), "holds": (k >= 3) if len(known) == len(vs) else None}
    return bar


def fmt(v, spec):
    return "--" if v is None else format(v, spec)


def fmt_stat(s):
    if s is None:
        return "--"
    return f"{s['partial']:+.2f}" + ("*" if s["sig"] else "") + ("†" if s["ci"] else "")


def fmt_surr(s):
    return "--" if s is None else f"{s['spearman']:+.2f} / {s['median_abs_diff']:.3f}"


def markdown(cs):
    lines = list(HEADER)
    for c in cs:
        alpha = "--" if c["alpha_star"] is None else f"{c['alpha_star']:.3g}" + (" (edge)" if c["at_grid_edge"] else "")
        lines.append(f"| {c['run']} | {c['label']} | {alpha} | {fmt(c['r2_100'], '.3f')} → {fmt(c['r2_star'], '.3f')} | "
                     f"{fmt_stat(c['dec_100'])} → {fmt_stat(c['dec_star'])} | "
                     f"{fmt_stat(c['align_100'])} → {fmt_stat(c['align_star'])} | "
                     f"{fmt(c['t_100'], '.2f')} → {fmt(c['t_star'], '.2f')} | "
                     f"{fmt_surr(c['surr_100'])} → {fmt_surr(c['surr_star'])} |")
    lines += ["", FOOTER, "", "Claim bar (dec mismatch negative, 32-block interval excludes 0, in at least 3 of 5 encoders):"]
    for key, name in (("dec_100", "alpha = 100"), ("dec_star", "alpha*")):
        for lab, b in claim_bar(cs, key).items():
            verdict = (f"pending ({b['known']} of {b['of']} run)" if b["holds"] is None
                       else "holds" if b["holds"] else "does not hold")
            lines.append(f"- {name}, {lab}: {b['count']} of {b['of']}, {verdict}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--alpha-star-dir", default=str(ALPHA_STAR))
    args = parser.parse_args(argv)
    print("\n".join(markdown(cells(RECORDS, args.alpha_star_dir))))


if __name__ == "__main__":
    main()
