"""Analytic floor correction of the label Hessian for the probe-facing split runner (``--floor-correction``; theory
reports A and B): ||Hess_M y||_g^2 - sigma_q^2 tau and its HC2 sandwich version, the probe gain Gamma = 2<H,K>_g -
||K||_g^2, the three scale-free comparisons on the HC2-corrected norm, and report B's SSE decomposition blocks, each
with the paper's partials, next to the cross-fit columns. NOT PRE-REGISTERED; GATES NOTHING.
"""

from typing import Any, Dict

import numpy as np

from curvyprobes.stats import spearman_finite


FLOOR_PARTIALS = (
    "sigma_q2",
    "tau",
    "floor_hom",
    "floor_hc2",
    "hess_sq_hom",
    "hess_sq_hc2",
    "cross_full",
    "gamma_full",
    "gamma_tan",
    "align_denoised",
    "resid_best_scale",
    "capture",
    "sse_label_resid",
    "sse_probe_offquad",
    "sse_cross",
    "sse_const",
    "sse_lin",
    "sse_quad",
)


def floor_columns(lf: Dict[str, np.ndarray], sc: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Per anchor from ``local_floors`` (lf) and ``split_columns`` (sc): the corrected squared norms, the floor-free
    probe terms (<H,K>_g, Gamma for K = pf_full and K_S = pf_tan), the scale-free comparisons on the HC2-corrected
    norm (denoised alignment <H,K>/(||H||_hc2 ||K||), best-scale residual 1 - cos^2, capture Gamma/||H||^2_hc2; NaN
    where the corrected squared norm is not positive) and the SSE shares."""
    hom, hc2 = lf["hess_sq"] - lf["floor_hom"], lf["hess_sq"] - lf["floor_hc2"]
    K, K_tan, cross = sc["pf_full"], sc["pf_tan"], sc["cross_full"]
    gamma = 2.0 * cross - K**2
    pos = hc2 > 0
    norm_hc2 = np.sqrt(np.where(pos, hc2, np.nan))
    align = cross / np.maximum(norm_hc2 * K, 1e-300)
    return {
        "sigma_q2": lf["sigma_q2"],
        "tau": lf["tau"],
        "floor_hom": lf["floor_hom"],
        "floor_hc2": lf["floor_hc2"],
        "hess_sq_plain": lf["hess_sq"],
        "hess_sq_hom": hom,
        "hess_sq_hc2": hc2,
        "cross_full": cross,
        "gamma_full": gamma,
        "gamma_tan": 2.0 * sc["cross_tan"] - K_tan**2,
        "align_denoised": align,
        "resid_best_scale": 1.0 - align**2,
        "capture": np.where(pos, gamma / np.where(pos, hc2, 1.0), np.nan),
        "sse_label_resid": lf["label_resid"],
        "sse_probe_offquad": lf["probe_offquad"],
        "sse_cross": lf["cross"],
        "sse_const": lf["const"],
        "sse_lin": lf["lin"],
        "sse_quad": lf["quad"],
        "sigma_share_sst": lf["label_resid_over_sst"],
    }


def _p50(x: np.ndarray) -> float:
    return float(np.nanmedian(x))


def floor_summary(fc: Dict[str, np.ndarray], K_norm: np.ndarray) -> Dict[str, Any]:
    m = np.isfinite(fc["hess_sq_hc2"]) & np.isfinite(K_norm)
    K50 = float(np.median(K_norm[m]))
    out: Dict[str, Any] = {f"{k}_p50": _p50(v) for k, v in fc.items()}
    for k in ("hom", "hc2"):
        sq = fc[f"hess_sq_{k}"][m]
        out[f"hess_{k}_p50"] = float(np.median(np.sqrt(np.maximum(sq, 0.0))))
        out[f"H_over_K_{k}_medians"] = out[f"hess_{k}_p50"] / max(K50, 1e-300)
        out[f"noise_share_{k}_p50"] = float(np.median(fc[f"floor_{k}"][m] / np.maximum(fc["hess_sq_plain"][m], 1e-300)))
        out[f"negative_share_{k}"] = float((sq < 0).mean())
    out["gamma_positive_share"] = float((fc["gamma_full"][m] > 0).mean())
    out["sigma_bound_holds_share"] = float((fc["sse_label_resid"][m] <= 1.0).mean())
    return out


def floor_vs_crossfit(fc: Dict[str, np.ndarray], xc: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Agreement of the analytic correction with the cross-fit product: rank agreement of the corrected norms with
    <A,B>_g, ratio of medians, and the analytic floor against the cross-fit noise energy."""
    ab, ne = xc["xfit_hess_sq"], xc["noise_energy"]
    return {
        "rho_hom_vs_xfit": spearman_finite(fc["hess_sq_hom"], ab),
        "rho_hc2_vs_xfit": spearman_finite(fc["hess_sq_hc2"], ab),
        "hom_over_xfit_medians": _p50(fc["hess_sq_hom"]) / max(_p50(ab), 1e-300),
        "hc2_over_xfit_medians": _p50(fc["hess_sq_hc2"]) / max(_p50(ab), 1e-300),
        "rho_floor_hom_vs_noise_energy": spearman_finite(fc["floor_hom"], ne),
        "rho_floor_hc2_vs_noise_energy": spearman_finite(fc["floor_hc2"], ne),
        "floor_hc2_over_noise_energy_medians": _p50(fc["floor_hc2"]) / max(_p50(ne), 1e-300),
    }


def print_floor(d: int, name: str, s: Dict[str, Any], g: Dict[str, float] | None) -> None:
    print(
        f"[denoise d={d}] {name}: floor correction: sigma_q^2 p50 {s['sigma_q2_p50']:.4g}, tau p50 {s['tau_p50']:.4g}, "
        f"noise share hom/HC2 {s['noise_share_hom_p50']:.2f}/{s['noise_share_hc2_p50']:.2f}; corrected ||H|| p50 "
        f"hom {s['hess_hom_p50']:.4g} (H/K {s['H_over_K_hom_medians']:.2f}), HC2 {s['hess_hc2_p50']:.4g} "
        f"(H/K {s['H_over_K_hc2_medians']:.2f}, negative share {s['negative_share_hc2']:.2f}); Gamma > 0 at "
        f"{s['gamma_positive_share']:.2f}, capture p50 {s['capture_p50']:+.2f}, denoised cos p50 {s['align_denoised_p50']:+.2f}; "
        f"SSE shares label resid {s['sse_label_resid_p50']:.2f}, probe off-quad {s['sse_probe_offquad_p50']:.2f}, "
        f"quad mismatch {s['sse_quad_p50']:.2f}",
        flush=True,
    )
    if g is not None:
        print(
            f"[denoise d={d}] {name}: analytic vs cross-fit: rho(hom, <A,B>) {g['rho_hom_vs_xfit']:+.2f}, "
            f"rho(HC2, <A,B>) {g['rho_hc2_vs_xfit']:+.2f}, HC2/xfit medians {g['hc2_over_xfit_medians']:.2f}, "
            f"rho(floor HC2, noise energy) {g['rho_floor_hc2_vs_noise_energy']:+.2f}",
            flush=True,
        )
