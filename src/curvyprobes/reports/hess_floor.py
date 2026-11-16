"""Floor-correction sections of the label-Hessian denoising report (records with --floor-correction): medians of the
new columns, their partials with local R^2, the per-label count table (negative and positive with the interval
excluding zero) and the agreement of the analytic correction with the cross-fit product."""

from typing import Any, Callable, Dict, List, Tuple


NAN = float("nan")


ESTIMATOR = (
    ("sigma_q2", "σ_q²"),
    ("tau", "τ"),
    ("floor_hom", "floor σ_q²τ"),
    ("floor_hc2", "floor HC2"),
    ("hess_sq_hom", "‖H‖² − σ_q²τ"),
    ("hess_sq_hc2", "‖H‖² − HC2"),
)


PROBE_SIDE = (
    ("cross_full", "⟨H,K⟩"),
    ("gamma_full", "Γ = 2⟨H,K⟩ − ‖K‖²"),
    ("gamma_tan", "Γ_S (tangent)"),
    ("align_denoised", "denoised cos"),
    ("resid_best_scale", "1 − cos²"),
    ("capture", "capture Γ/‖H‖²_HC2"),
)


SSE = (
    ("sse_label_resid", "label residual"),
    ("sse_probe_offquad", "probe off-quadratic"),
    ("sse_cross", "cross"),
    ("sse_const", "constant mismatch"),
    ("sse_lin", "linear mismatch"),
    ("sse_quad", "quadratic mismatch"),
)


def _floor(r: Dict[str, Any]) -> Dict[str, Any]:
    return dict(r.get("floor") or {})


def norms_table(rows: List[Dict[str, Any]], name: Callable[[Dict[str, Any]], str]) -> List[str]:
    header = "| encoder | probe | label | σ_q² | τ | noise share σ_q²τ / HC2 | ‖H‖ plain | ‖H‖ − floor (hom) | ‖H‖ − floor (HC2) | ‖K‖ | H/K hom | H/K HC2 | negative share HC2 | ⟨H,K⟩ | Γ | Γ_S | Γ > 0 share | denoised cos | 1 − cos² | capture | SSE shares: label resid / probe off-quad / cross / const / lin / quad | RSS/n ≤ (1 − R²) lv share |"
    out = [header, "|" + "---|" * (header.count("|") - 1)]
    for r in rows:
        f = _floor(r)
        if not f:
            continue
        out.append(
            name(r)
            + f"| {f['sigma_q2_p50']:.4g} | {f['tau_p50']:.4g} | {f['noise_share_hom_p50']:.2f} / {f['noise_share_hc2_p50']:.2f} "
            f"| {r['plain']['hess_label']:.1f} | {f['hess_hom_p50']:.1f} | {f['hess_hc2_p50']:.1f} | {r['plain']['pf_full']:.1f} "
            f"| {f['H_over_K_hom_medians']:.2f} | {f['H_over_K_hc2_medians']:.2f} | {f['negative_share_hc2']:.2f} "
            f"| {f['cross_full_p50']:.1f} | {f['gamma_full_p50']:.1f} | {f['gamma_tan_p50']:.1f} | {f['gamma_positive_share']:.2f} "
            f"| {f['align_denoised_p50']:+.2f} | {f['resid_best_scale_p50']:.2f} | {f['capture_p50']:+.2f} "
            f"| {f['sse_label_resid_p50']:.2f} / {f['sse_probe_offquad_p50']:.2f} / {f['sse_cross_p50']:+.2f} / {f['sse_const_p50']:.2f} / {f['sse_lin_p50']:.2f} / {f['sse_quad_p50']:.2f} "
            f"| {f['sigma_bound_holds_share']:.2f} |"
        )
    return out


def partials_table(
    rows: List[Dict[str, Any]],
    cols: Tuple[Tuple[str, str], ...],
    name: Callable[[Dict[str, Any]], str],
    part: Callable[[Dict[str, Any]], str],
) -> List[str]:
    out = ["| encoder | probe | label | " + " | ".join(t for _, t in cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    nan: Dict[str, Any] = {"partial": NAN, "p": None, "boot": {}}
    for r in rows:
        ps = _floor(r).get("partials")
        if not ps:
            continue
        out.append(name(r) + "| " + " | ".join(part(ps.get(c, nan)) for c, _ in cols) + " |")
    return out


def _count2(ps: List[Dict[str, Any]]) -> str:
    """'−a (b †) / +c (d †)': negative and positive partials, and those whose interval lies on that side of zero."""
    neg = [p for p in ps if p["partial"] < 0]
    pos = [p for p in ps if p["partial"] > 0]
    return (
        f"−{len(neg)} ({sum(p['boot'].get('hi', NAN) < 0 for p in neg)} †) / "
        f"+{len(pos)} ({sum(p['boot'].get('lo', NAN) > 0 for p in pos)} †)"
    )


def count_table(rows: List[Dict[str, Any]]) -> List[str]:
    cols = ESTIMATOR + PROBE_SIDE + SSE
    out = ["| probe | label | " + " | ".join(t for _, t in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for probe in sorted({r["probe"] for r in rows}):
        for label in list(dict.fromkeys(r["label"] for r in rows)):
            sub = [_floor(r).get("partials", {}) for r in rows if r["probe"] == probe and r["label"] == label]
            sub = [p for p in sub if p]
            if not sub:
                continue
            out.append(
                f"| {probe} | {label} | " + " | ".join(_count2([p[c] for p in sub if c in p]) for c, _ in cols) + " |"
            )
    return out


def agreement_table(rows: List[Dict[str, Any]], name: Callable[[Dict[str, Any]], str]) -> List[str]:
    out = [
        "| encoder | probe | label | ρ(‖H‖² − σ_q²τ, ⟨A,B⟩) | ρ(‖H‖² − HC2, ⟨A,B⟩) | hom / ⟨A,B⟩ medians | HC2 / ⟨A,B⟩ medians | ρ(σ_q²τ, noise energy) | ρ(floor HC2, noise energy) | floor HC2 / noise energy medians | negative share hom / HC2 / ⟨A,B⟩ |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        f = _floor(r)
        g = f.get("vs_crossfit")
        if not g:
            continue
        x = r.get("xfit") or {}
        out.append(
            name(r) + f"| {g['rho_hom_vs_xfit']:+.2f} | {g['rho_hc2_vs_xfit']:+.2f} | {g['hom_over_xfit_medians']:.2f} "
            f"| {g['hc2_over_xfit_medians']:.2f} | {g['rho_floor_hom_vs_noise_energy']:+.2f} | {g['rho_floor_hc2_vs_noise_energy']:+.2f} "
            f"| {g['floor_hc2_over_noise_energy_medians']:.2f} | {f['negative_share_hom']:.2f} / {f['negative_share_hc2']:.2f} / {x.get('negative_share', NAN):.2f} |"
        )
    return out


def sections(
    rows: List[Dict[str, Any]], name: Callable[[Dict[str, Any]], str], part: Callable[[Dict[str, Any]], str]
) -> List[str]:
    if not any(_floor(r) for r in rows):
        return []
    return [
        "## 4. Analytic floor correction: norms, probe gain, scale-free comparisons, SSE shares",
        "",
        "Floor = E‖Ĥ‖² − ‖H̄‖² = tr(W Σ_qq): homoscedastic σ_q²τ with σ_q² = RSS/(n − p) of the label's local quadratic and "
        "τ = tr(W [(AᵀA)⁻¹]_qq) a design quantity; HC2 = Σ_i r_i²/(1 − l_ii) m_iᵀW m_i (sandwich). ‖H‖ − floor is the square "
        "root of the positive part of the corrected squared norm. Γ = 2⟨H,K⟩_g − ‖K‖²_g (floor-free; Γ > 0 iff the probe's "
        "bending lowers the quadratic part of the patch error), Γ_S the same with K_S = pf_tan. Denoised cos = ⟨H,K⟩/(‖H‖_HC2 ‖K‖), "
        "1 − cos² = min_t ‖H − tK‖²/‖H‖² at that cos, capture = Γ/‖H‖²_HC2 = 1 − ‖H − K‖²/‖H‖² on the corrected norm (NaN where "
        "the corrected squared norm is not positive). SSE shares: the probe's local out-of-fold SSE split exactly into the label's "
        "residual after its best local quadratic (RSS = (n − p) σ_q²), the probe's off-quadratic part, their cross term and the "
        "projected mismatch by block; the last column is the share of anchors where RSS/n ≤ (1 − R²) lv, the P2 bound with "
        "σ_q² normalised by n (with the n − p normalisation it carries a factor 1 − p/n).",
        "",
        *norms_table(rows, name),
        "",
        "## 5. Partial Spearman with local R² of the floor-correction columns",
        "",
        "Same conventions as section 2 (* permutation p ≤ 0.05, † block-bootstrap interval excludes zero).",
        "",
        "### 5a. Estimator columns",
        "",
        *partials_table(rows, ESTIMATOR, name, part),
        "",
        "### 5b. Probe-side and scale-free columns",
        "",
        *partials_table(rows, PROBE_SIDE, name, part),
        "",
        "### 5c. SSE shares",
        "",
        *partials_table(rows, SSE, name, part),
        "",
        "### Cells with a negative / positive partial (and with the interval excluding zero), per label",
        "",
        *count_table(rows),
        "",
        "## 6. Agreement of the analytic correction with the cross-fit product",
        "",
        *agreement_table(rows, name),
        "",
    ]
