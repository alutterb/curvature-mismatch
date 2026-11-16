"""The alpha* comparison table (probes/alpha_star.py), from the records. No values typed by hand.

Per encoder run and label: alpha*, global OOF R^2 at alpha = 100 and at alpha*, and the paper's mismatch column
(hess_mismatch_dec), the alignment (align_cos_tan) and the median t* of the decoder shape term (S_model), each at
alpha = 100 -> alpha*. Markdown, for the owner's review: * permutation p <= 0.05 (multi-scale control), dagger the
32-block bootstrap 95% interval excludes 0. alpha = 100 cells come from the paper's records; alpha* cells from the
alpha-star records directory, and stay "--" until those records exist.

    python paper/generate/alpha_star_table_gen.py [--alpha-star-dir DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # paper/
from records import ALPHA_STAR, RECORDS  # noqa: E402

ALPHA_STAR_DIR = ALPHA_STAR
RUNS = [("ViT-B", 16, "vit_base"), ("ViT-B", 20, "vit_base"), ("DINOv3", 16, "dinov3_vitb16"),
        ("CLIP-B", 16, "clip_base"), ("ConvNeXt-B", 16, "convnext_base"), ("ViT-L", 16, "vit_large")]
LABELS = ["mag_r", "photo_z", "smooth_fraction", "stellar_mass"]
DEC, ALIGN = "hess_mismatch_dec", "align_cos_tan"


def _rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _split(path):
    return {(r["label"], r["d"]): r for r in _rows(path) if r.get("row") == "result"}


def t_star(npz_path, label):
    """Median t* of the decoder in-sphere shape term (S_model) over the anchors, as appendix_gen's tab:cf."""
    if not Path(npz_path).exists():
        return None
    z = np.load(npz_path)
    if f"{label}:S_model:eq" not in z.files:
        return None
    eq, qq = z[f"{label}:S_model:eq"], z[f"{label}:S_model:qq"]
    m = np.isfinite(eq)
    return float(np.median(eq[m] / np.maximum(qq[m], 1e-300)))


def _stat(split_row, boot_row, col):
    """{partial, sig (p <= 0.05), ci (interval excludes 0, or None when no bootstrap)} or None."""
    if split_row is None:
        return None
    v = split_row["columns"][col]["multiscale"]
    ci = boot_row["bootstrap"]["32"][col]["excludes_zero"] if boot_row and col in boot_row["bootstrap"]["32"] else None
    return {"partial": v["partial"], "sig": v["p"] <= 0.05, "ci": ci}


def cells(records=RECORDS, alpha_star_dir=ALPHA_STAR_DIR):
    """One dict per run and label with every value of the table (None where a record is missing)."""
    records, a_dir = Path(records), Path(alpha_star_dir)
    out = []
    for enc, d, stem in RUNS:
        s100 = _split(records / ("09_physics_probe_facing_split.jsonl" if stem == "vit_base"
                                 else f"09_physics_probe_facing_split_{stem}.jsonl"))
        s_star = _split(a_dir / f"09_physics_probe_facing_split_alpha_star_{stem}.jsonl")
        sel = {r["label"]: r for r in _rows(a_dir / f"12_alpha_select_{stem}.jsonl") if r.get("row") == "result"}
        rr = {(r["label"], r["alpha_mode"]): r for r in _rows(a_dir / f"11_review_robustness_alpha_star_{stem}.jsonl")
              if r.get("row") == "result"} if d == 16 else {}
        for lab in LABELS:
            r100, rs, se = s100.get((lab, d)), s_star.get((lab, d)), sel.get(lab)
            b100, bs = rr.get((lab, "published")), rr.get((lab, "alpha_star"))
            out.append({
                "run": f"{enc}, d={d}", "label": lab,
                "alpha_star": se["alpha_star"] if se else None,
                "at_grid_edge": bool(se and se["at_grid_edge"]),
                "r2_100": r100["global_oof_r2"] if r100 else None,
                "r2_star": rs["global_oof_r2"] if rs else se["oof_r2"] if se else None,
                "dec_100": _stat(r100, b100, DEC), "dec_star": _stat(rs, bs, DEC),
                "align_100": _stat(r100, b100, ALIGN), "align_star": _stat(rs, bs, ALIGN),
                "t_100": t_star(records / f"09_physics_normal_scaling_{stem}_d{d}.npz", lab),
                "t_star": t_star(a_dir / f"09_physics_normal_scaling_alpha_star_{stem}_d{d}.npz", lab),
                "surr_100": (b100 or {}).get("surrogate"), "surr_star": (bs or {}).get("surrogate"),
            })
    return out


def _num(x, fmt):
    return "--" if x is None else format(x, fmt)


def _part(v):
    if v is None:
        return "--"
    return f"{v['partial']:+.2f}" + ("*" if v["sig"] else "") + ("†" if v["ci"] else "")


def _alpha(c):
    return "--" if c["alpha_star"] is None else f"{c['alpha_star']:.3g}" + (" (edge)" if c["at_grid_edge"] else "")


def _surr(v):
    return "--" if v is None else f"{v['spearman']:+.2f} / {v['median_abs_diff']:.3f}"


def claim_bar(cs, key):
    """Per label: in how many d = 16 encoder runs the dec mismatch partial is negative with its 32-block interval
    excluding 0 (probes/alpha_star.py: the association holds for a label at 3 of 5)."""
    out = {}
    for lab in LABELS:
        vs = [c[key] for c in cs if c["label"] == lab and c["run"].endswith("d=16")]
        known = [v for v in vs if v is not None and v["ci"] is not None]
        k = sum(v["partial"] < 0 and v["ci"] for v in known)
        out[lab] = {"count": k, "of": len(vs), "known": len(known),
                    "holds": (k >= 3) if len(known) == len(vs) else None}
    return out


def markdown(cs):
    lines = ["| run | label | alpha* | R² 100 → α* | mismatch (dec) 100 → α* | alignment 100 → α* | t* 100 → α* "
             "| surrogate ρ / median abs. diff 100 → α* |",
             "|---|---|---|---|---|---|---|---|"]
    for c in cs:
        lines.append(f"| {c['run']} | {c['label']} | {_alpha(c)} | {_num(c['r2_100'], '.3f')} → {_num(c['r2_star'], '.3f')} | "
                     f"{_part(c['dec_100'])} → {_part(c['dec_star'])} | {_part(c['align_100'])} → {_part(c['align_star'])} | "
                     f"{_num(c['t_100'], '.2f')} → {_num(c['t_star'], '.2f')} | "
                     f"{_surr(c['surr_100'])} → {_surr(c['surr_star'])} |")
    lines.append("")
    lines.append("Partial Spearman with local R² under the multi-scale density control. * permutation p ≤ 0.05; "
                 "† 32-block bootstrap 95% interval excludes 0 (d = 16 only). Surrogate: Spearman and median absolute "
                 "difference of the S_model and exact S change in local R² at t = 1 (d = 16 only). -- record not yet run.")
    lines.append("")
    lines.append("Claim bar (dec mismatch negative, 32-block interval excludes 0, in at least 3 of 5 encoders):")
    for key, name in (("dec_100", "alpha = 100"), ("dec_star", "alpha*")):
        for lab, v in claim_bar(cs, key).items():
            verdict = {True: "holds", False: "does not hold", None: f"pending ({v['known']} of {v['of']} run)"}
            lines.append(f"- {name}, {lab}: {v['count']} of {v['of']}, {verdict[v['holds']]}")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--alpha-star-dir", default=str(ALPHA_STAR_DIR))
    args = p.parse_args(argv)
    cs = cells(RECORDS, args.alpha_star_dir)
    print("\n".join(markdown(cs)))


if __name__ == "__main__":
    main()
