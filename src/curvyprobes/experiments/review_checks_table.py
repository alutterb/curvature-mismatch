"""TABLE.md of the review checks, from the summary that review_checks_summary.build returns. Every number the README
cites is in one of these tables."""

from typing import Any, Dict, List


LABELS = (
    "mag_r",
    "photo_z",
    "smooth_fraction",
    "stellar_mass",
)  # review_checks_summary.LABELS (that module imports this one)
PENALTIES = (("fixed", "α = 100"), ("tuned", "α*"))
NAMES = {
    "mag_r": "magnitude",
    "photo_z": "redshift",
    "smooth_fraction": "smooth fraction",
    "stellar_mass": "stellar mass",
}


def ci(c: Dict[str, float], digits: int = 3) -> str:
    return f"{c['value']:+.{digits}f} [{c['lo']:+.{digits}f}, {c['hi']:+.{digits}f}]"


def share(c: Dict[str, float]) -> str:
    return f"{c['value']:.3f}"


def _table(head: List[str], rows: List[List[str]]) -> List[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows), ""]


def owner_section(o: Dict[str, Any], missing: Dict[str, Dict[str, int]]) -> List[str]:
    out = ["## 0. Keep against remove on the full patch: in sample, held out, and for the linear twin", ""]
    rows = []
    for pen, title in PENALTIES:
        for lab in LABELS:
            f = o["full_patch"][pen][lab]
            rows.append(
                [
                    title,
                    NAMES[lab],
                    f"{f['in_sample']:.3f}",
                    f"{f['held_out']:.3f}",
                    f"{f['twin_held_out']:.3f}",
                    ci(f["label_minus_twin"]),
                ]
            )
    head = ["penalty", "label", "t = 0 wins, in sample", "held out", "twin, held out", "label minus twin, held out"]
    out += [*_table(head, rows), "## 1. The owner's test: select on half A, test on half B held out", ""]
    out += [
        "Δ = share of anchors where t = 0 wins on half B (held out) in the bottom quintile of the half-A alignment, minus "
        "that share in the top quintile. Twin: the same with the linear twin as the label. Random: the half-A alignment "
        "taken against a random in-sphere bend instead of the probe's. Reverse: select on B, test on A. Same half: select "
        "and test on A (circular, not the result). t̂: the size-aware half-A statistic in place of the alignment.",
        "",
    ]
    for pen, title in PENALTIES:
        rows = []
        for lab in (*LABELS, "pooled"):
            g = {k: o[k][pen][lab] for k in ("align", "align_twin", "align_random", "reverse", "same_half", "t_hat")}
            base = "--" if lab == "pooled" else share(g["align"]["base"])
            twin_base = "--" if lab == "pooled" else share(g["align_twin"]["base"])
            split = "--" if lab == "pooled" else f"{share(g['align']['misaligned'])} / {share(g['align']['aligned'])}"
            rho = "--" if lab == "pooled" else ci(o["spearman_align_tstar"][pen][lab], 2)
            nan = "--" if lab == "pooled" else str(missing[pen][lab])
            rows.append(
                [NAMES.get(lab, lab), base, twin_base, split, ci(g["align"]["boot"]), ci(g["align_twin"]["boot"]),
                 ci(g["align_random"]["boot"]), ci(g["reverse"]["boot"]), ci(g["same_half"]["boot"]),
                 ci(g["t_hat"]["boot"]), rho, nan]
            )  # fmt: skip
        head = ["label", "t = 0 wins on B", "twin's", "misaligned / aligned quintile", "Δ", "twin Δ", "random Δ",
                "reverse Δ", "same-half Δ", "t̂ Δ", "Spearman(alignment A, t* B)", "anchors without alignment"]  # fmt: skip
        out += [f"### {title}", "", *_table(head, rows)]
    rows = []
    for pen, title in PENALTIES:
        b = o["bars"][pen]
        rows.append(
            [title, *(f"{ci(b[k])} ({'held' if b[k]['held'] else 'not held'})" for k in ("B1", "B2", "B3", "B4"))]
        )
    out += [
        "### Bars",
        "",
        *_table(["penalty", "B1 pooled Δ", "B2 Δ − twin Δ", "B3 Δ − random Δ", "B4 weak-share Δ"], rows),
    ]
    out += ["## 2. The probe-free version: weak-pattern share on half A", ""]
    for pen, title in PENALTIES:
        rows = [
            [NAMES.get(lab, lab), ci(o["weak_share"][pen][lab]["boot"]), ci(o["weak_share_twin"][pen][lab]["boot"]),
             "--" if lab == "pooled" else f"{share(o['weak_share'][pen][lab]['misaligned'])} / {share(o['weak_share'][pen][lab]['aligned'])}"]
            for lab in (*LABELS, "pooled")
        ]  # fmt: skip
        out += [
            f"### {title}",
            "",
            *_table(["label", "Δ (most weakly bent minus least)", "twin Δ", "top / bottom quintile"], rows),
        ]
    return out


def gamma_section(g: Dict[str, Any]) -> List[str]:
    out = ["## 3. Γ on two halves", ""]
    for pen, title in PENALTIES:
        rows = []
        for lab in LABELS:
            r, s, sg, lk = (
                g["reproducibility"][pen][lab],
                g["below_one_se"][pen][lab],
                g["signs"][pen][lab],
                g["heldout_link"][pen][lab],
            )
            rows.append(
                [NAMES[lab], ci(r["label"], 2), ci(r["permutation"], 2), f"{sg['A_negative']:.3f} / {sg['B_negative']:.3f}",
                 f"{sg['both_negative']:.3f}", str(sg["B_negative_given_A_negative"]), ci(s["gamma"]), ci(s["gamma_S"]),
                 ci(lk["gamma"]), ci(lk["gamma_S"])]
            )  # fmt: skip
        p = g["reproducibility"][pen]["pooled"]["difference"]
        q = g["below_one_se"][pen]["pooled"]
        lp = g["heldout_link"][pen]["pooled"]
        rows.append(
            [
                "pooled",
                f"difference {ci(p, 2)}",
                "",
                "",
                "",
                "",
                ci(q["gamma"]),
                ci(q["gamma_S"]),
                ci(lp["gamma"]),
                ci(lp["gamma_S"]),
            ]
        )
        head = ["label", "Spearman(t̂ A, t̂ B)", "same, permuted label", "Γ < 0 on A / on B", "both", "P(B < 0 | A < 0)",
                "both below −1 se: Γ", "both below −1 se: Γ_S", "held-out link: Γ", "held-out link: Γ_S"]  # fmt: skip
        out += [f"### {title}", "", *_table(head, rows)]
        rows = []
        for lab in LABELS:
            for rs in ("full", "B"):
                c = g["chain"][pen][lab][rs]
                n, a = c["negative"], c["sign_agreement"]
                rows.append(
                    [NAMES[lab], "full patch, full fit" if rs == "full" else "half B, held-out D",
                     *(f"{n[k]:.3f}" for k in ("gamma", "gamma_S", "gamma_spread", "D")),
                     *(f"{a[k]:.3f}" for k in ("gamma_vs_gamma_S", "gamma_S_vs_spread", "spread_vs_D")),
                     f"{c['absorbed_over_sst_p50']:+.5f}"]
                )  # fmt: skip
        head = ["label", "rows", "Γ < 0", "Γ_S < 0", "Γ_S,spread < 0", "D < 0", "sign agreement Γ, Γ_S",
                "Γ_S, Γ_S,spread", "Γ_S,spread, D", "absorbed / SST, median"]  # fmt: skip
        out += [f"### The chain, {title}", "", *_table(head, rows)]
    rows = [
        [
            title,
            *(f"{ci(g['bars'][pen][k])} ({'held' if g['bars'][pen][k]['held'] else 'not held'})" for k in ("B5", "B6")),
        ]
        for pen, title in PENALTIES
    ]
    out += [
        "### Bars",
        "",
        *_table(["penalty", "B5 Spearman label − permutation", "B6 share both below −1 se (bound 0.025)"], rows),
    ]
    return out


def physics_section(ph: Dict[str, Any]) -> List[str]:
    out = ["## 4. Physics by neighbourhood type (top minus bottom tercile, full patch)", ""]
    for var in ("mag_r", "photo_z", "smooth_fraction"):
        rows = []
        for pen, title in PENALTIES:
            for lab in LABELS:
                c = ph[var][pen][lab]
                rows.append(
                    [title, NAMES[lab], ci(c["mismatch"]["top_minus_bottom"], 4), ci(c["gamma"]["top_minus_bottom"], 4),
                     ci(c["capture"]["top_minus_bottom"]), f"{c['capture']['bottom']['value']:.3f} / {c['capture']['top']['value']:.3f}",
                     ci(c["t0_share"]["top_minus_bottom"])]
                )  # fmt: skip
        t = ph[var]["terciles"]
        out += [
            f"### Neighbourhood mean {NAMES[var]} (tercile cuts {t[0]} and {t[1]})",
            "",
            *_table(
                ["penalty", "label", "floor-corrected mismatch", "Γ", "capture", "capture bottom / top", "t = 0 share"],
                rows,
            ),
        ]
    e = ph["intervals_excluding_zero_of_24"]
    out += [
        f"Intervals excluding zero, of 24 per quantity: mismatch {e['mismatch']}, Γ {e['gamma']}, capture {e['capture']}, t = 0 share {e['t0_share']}.",
        "",
    ]
    return out


def part4_section(p4: Dict[str, Any]) -> List[str]:
    rows = []
    for lab in LABELS:
        r = p4[lab]
        pca, dec = r["frames"]["pca"], r["frames"]["decoder"]
        rows.append(
            [NAMES[lab], f"{r['oof_r2_fixed']:.5f} / {r['oof_r2_tuned']:.5f}", f"{r['calibration_slope_fixed']:.3f}",
             f"{r['calibration_slope_tuned']:.3f}", f"{pca['nor_ratio_p50']:.2f}", f"{pca['tan_ratio_p50']:.2f}",
             f"{r['prediction_shrinkage']:.2f}", f"{pca['normal_fraction_fixed_p50']:.2f} / {pca['normal_fraction_tuned_p50']:.2f}",
             f"{dec['nor_ratio_p50']:.2f}", f"{dec['tan_ratio_p50']:.2f}", f"{dec['normal_fraction_fixed_p50']:.2f} / {dec['normal_fraction_tuned_p50']:.2f}"]
        )  # fmt: skip
    head = ["label", "out-of-fold R² α = 100 / α*", "calibration slope α = 100", "α*", "‖w_N‖ shrink (patch PCA)",
            "‖w_T‖ shrink (PCA)", "prediction shrink", "normal share of ‖w‖ α = 100 / α* (PCA)", "‖w_N‖ shrink (decoder frame)",
            "‖w_T‖ shrink (decoder)", "normal share (decoder)"]  # fmt: skip
    return ["## 5. Ridge shrinkage (part 4)", "", *_table(head, rows)]


def table(res: Dict[str, Any]) -> str:
    env, gate = res["environment"], res["gate"]
    out = [
        "# Review checks: tables",
        "",
        f"Generated by `python -m curvyprobes review-checks-summary` from `records/` (code `{env['repo_head']}`, "
        f"pre-registration sha256 `{env['preregistration_sha256']}`). Brackets are 95% intervals over 2,000 resamples of "
        "the 32 overlap blocks of the 512 anchors.",
        "",
        f"Gate (PREREGISTRATION.md section 4): {'held' if gate['held'] else 'FAILED'}; largest gaps {gate['gaps']} against "
        f"tolerances {gate['tolerances']}.",
        "",
    ]
    out += owner_section(res["owner_test"], res["anchors_without_alignment"])
    out += gamma_section(res["gamma"])
    out += physics_section(res["physics"])
    out += part4_section(res["part4"])
    return "\n".join(out)
