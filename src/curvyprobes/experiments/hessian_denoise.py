"""Denoised label Hessians for the probe-facing split runner: the ``--hessian-xfit`` half draw and block (moved here
from probe_facing_split.run, statements unchanged), the cross-fit product <Hess_A y, Hess_B y>_g whose noise floor
cancels (``--xfit-product``, with the halving control: the plain norms of each half fit alone), and the Hessian of a
smooth held-out-validated predictor phi of the label fitted by the same local quadratic (``--phi-hessian``), and the
analytic floor correction of ``hessian_floor`` (``--floor-correction``). NOT PRE-REGISTERED; GATES NOTHING.
"""

from pathlib import Path
from typing import Any, Dict, Tuple, cast

import numpy as np

from curvyprobes.config.schema import SplitRunConfig
from curvyprobes.experiments import hessian_floor as hf
from curvyprobes.geometry.algebra import g_inner, local_floors, local_quadratics, metric_norms
from curvyprobes.probes.probe_facing import split_columns
from curvyprobes.stats import partial_row, spearman_finite
from curvyprobes.storage.records import append, utc_now


EXPERIMENT = "physics-probe-facing-split"


XFIT_SEED = 20260913


def random_halves(idx: np.ndarray, seed: int = XFIT_SEED) -> Tuple[np.ndarray, np.ndarray, int]:
    """The ``--hessian-xfit`` draw: one permutation per anchor, the first k // 2 columns are half A."""
    rng = np.random.default_rng(seed)
    perm = np.array([rng.permutation(idx.shape[1]) for _ in range(idx.shape[0])])
    half = idx.shape[1] // 2
    neigh_A = np.take_along_axis(idx, perm[:, :half], axis=1)
    neigh_B = np.take_along_axis(idx, perm[:, half:], axis=1)
    return neigh_A, neigh_B, half


def _cos(A: np.ndarray, B: np.ndarray, ginv: np.ndarray) -> np.ndarray:
    return cast(
        np.ndarray,
        g_inner(A, B, ginv) / np.maximum(metric_norms(A, ginv)["fro"] * metric_norms(B, ginv)["fro"], 1e-300),
    )


def xfit_block(
    cfg: SplitRunConfig,
    X: np.ndarray,
    a: np.ndarray,
    neigh_A: np.ndarray,
    neigh_B: np.ndarray,
    half: int,
    geo: Dict[str, np.ndarray],
    per_label: Dict[str, Dict[str, Any]],
    lq: Dict[str, Any],
    lqA: Dict[str, Any],
    lqB: Dict[str, Any],
    d: int,
    n_perm: int,
    record_path: Path,
) -> None:
    """The ``--hessian-xfit`` rows: fit Hess_M y on one half, score local R^2 on the other."""

    def r2_half(y: np.ndarray, y_hat: np.ndarray, neigh: np.ndarray) -> np.ndarray:
        out = np.full(neigh.shape[0], np.nan)
        for i in range(neigh.shape[0]):
            yy = y[neigh[i]]
            hh = y_hat[neigh[i]]
            m = np.isfinite(yy) & np.isfinite(hh)
            if m.sum() >= cfg.probe.min_finite:
                out[i] = 1.0 - float(((yy[m] - hh[m]) ** 2).sum() / max(((yy[m] - yy[m].mean()) ** 2).sum(), 1e-300))
        return out

    for name, L in per_label.items():
        y_hat = L["y_hat"]
        r2A, r2B = r2_half(L["y"], y_hat, neigh_A), r2_half(L["y"], y_hat, neigh_B)
        HA, HB = lqA["hess"][f"y:{name}"], lqB["hess"][f"y:{name}"]
        scA = split_columns(geo, L["w"], L["b0"], HA, lq["hess"][f"p:{name}"], d)["cols"]
        scB = split_columns(geo, L["w"], L["b0"], HB, lq["hess"][f"p:{name}"], d)["cols"]
        rel = _cos(HA, HB, geo["ginv"])
        xrows = {}
        for c in ("hess_mismatch_dec", "align_cos_tan", "hess_label"):
            pAB = partial_row(scA[c], r2B, L["Z_multi"], n_perm)
            pBA = partial_row(scB[c], r2A, L["Z_multi"], n_perm)
            same = partial_row(scA[c], r2A, L["Z_multi"], n_perm)
            xrows[c] = {"fitA_scoreB": pAB, "fitB_scoreA": pBA, "fitA_scoreA": same}
            print(
                f"[xfit d={d}] {name:16s} {c:18s} A->B {pAB['partial']:+.3f} (p={pAB['p']:.3f})  B->A {pBA['partial']:+.3f} (p={pBA['p']:.3f})  A->A {same['partial']:+.3f}",
                flush=True,
            )
        print(
            f"[xfit d={d}] {name:16s} split-half Hessian cosine p25/p50/p75 {np.nanpercentile(rel, 25):+.2f}/{np.nanpercentile(rel, 50):+.2f}/{np.nanpercentile(rel, 75):+.2f}; "
            f"rho(||Hess_A||,||Hess_B||) {spearman_finite(scA['hess_label'], scB['hess_label']):+.2f}; rho(r2_A, r2_B) {spearman_finite(r2A, r2B):+.2f}",
            flush=True,
        )
        append(
            {
                "experiment": EXPERIMENT,
                "row": "xfit",
                "mode": cfg.mode,
                "d": d,
                "label": name,
                "timestamp": utc_now(),
                "half": int(half),
                "hessian_split_half_cos_p25_p50_p75": [float(v) for v in np.nanpercentile(rel, [25, 50, 75])],
                "rho_hess_norm_A_B": spearman_finite(scA["hess_label"], scB["hess_label"]),
                "rho_r2_A_B": spearman_finite(r2A, r2B),
                "columns": xrows,
            },
            record_path,
        )


def half_quadratics(
    cfg: SplitRunConfig,
    X: np.ndarray,
    a: np.ndarray,
    neigh_A: np.ndarray,
    neigh_B: np.ndarray,
    geo: Dict[str, np.ndarray],
    per_label: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The label quadratics on each half (the ``--hessian-xfit`` statements)."""
    targets_y = {f"y:{name}": L["y"] for name, L in per_label.items()}
    lqA = local_quadratics(X, a, neigh_A, geo, targets_y, cfg.probe.min_finite)
    lqB = local_quadratics(X, a, neigh_B, geo, targets_y, cfg.probe.min_finite)
    return lqA, lqB


XFIT_PARTIALS = ("xfit_hess_sq", "xfit_mismatch_sq", "noise_energy")


PHI_PARTIALS = ("phi_hess", "phi_mismatch_dec")


PLAIN_PARTIALS = ("hess_label", "hess_mismatch_dec")


HALF_PARTIALS = ("half_hess_mean", "half_hess_A", "half_hess_B", "half_mismatch_mean")


def env_keys(cfg: SplitRunConfig, k: int) -> Dict[str, Any]:
    """Environment-row keys of the denoise flags, present only when a flag is on (existing records unchanged); with
    ``--xfit-product`` the halving is recorded too (its seed and the half size k // 2)."""
    out: Dict[str, Any] = {}
    if cfg.xfit_product:
        out["xfit_product"] = True
        out["xfit_seed"] = XFIT_SEED
        out["half"] = k // 2
    if cfg.phi_hessian:
        from curvyprobes.models.smooth_predictor import phi_cfg

        out["phi_hessian"] = True
        out["phi_cfg"] = phi_cfg()
    if cfg.floor_correction:
        out["floor_correction"] = True
    return out


def train_phi(per_label: Dict[str, Dict[str, Any]], X: np.ndarray) -> Dict[str, Dict[str, Any]]:
    """One smooth predictor per label, printed with its held-out R^2 next to the ridge probe's out-of-fold R^2."""
    from curvyprobes.models.smooth_predictor import train_smooth_predictor

    out = {}
    for name, L in per_label.items():
        fit = train_smooth_predictor(X, L["y"])
        out[name] = fit
        print(
            f"[phi] {name}: holdout R2 {fit['r2_holdout']:.4f}, train R2 {fit['r2_train']:.4f} "
            f"(ridge OOF R2 {L['global_oof_r2']:.4f}); epochs {fit['epochs']} (best {fit['best_epoch']}) "
            f"{fit['wallclock_s']:.0f}s",
            flush=True,
        )
    return out


def anchor_blocks(neigh: np.ndarray) -> np.ndarray:
    """The paper's cluster-bootstrap blocks (review_robustness.BLOCKS_MAIN of them) over the anchors' patch overlap."""
    from curvyprobes.experiments.review_robustness import BLOCKS_MAIN  # function-local: see partials_with_boot
    from curvyprobes.stats import overlap_blocks, overlap_matrix

    return overlap_blocks(overlap_matrix(neigh), BLOCKS_MAIN)


def crossfit_columns(
    HA: np.ndarray, HB: np.ndarray, H_full: np.ndarray, K: np.ndarray, ginv: np.ndarray
) -> Dict[str, np.ndarray]:
    """Per anchor: <HA, HB>_g (unbiased for ||H||^2 when the halves' fitting errors are independent: shared
    misspecification and row-correlated label noise are not removed), <HA - K, HB - K>_g (for ||H - K||^2), and the plain
    ||H_full||^2 with its noise energy ||H_full||^2 - <HA, HB>_g."""
    ab = g_inner(HA, HB, ginv)
    dab = g_inner(HA - K, HB - K, ginv)
    full2 = metric_norms(H_full, ginv)["fro"] ** 2
    return {
        "xfit_hess_sq": ab,
        "xfit_mismatch_sq": dab,
        "hess_full_sq": full2,
        "noise_energy": full2 - ab,
        "xfit_hess": np.sqrt(np.maximum(ab, 0.0)),
        "xfit_mismatch": np.sqrt(np.maximum(dab, 0.0)),
    }


def half_columns(HA: np.ndarray, HB: np.ndarray, K: np.ndarray, ginv: np.ndarray) -> Dict[str, np.ndarray]:
    """The halving control: the plain ||Hess y||_g and ||Hess y - K||_g of each half fit on its own (fewer points, more
    noise, no cancellation), so the effect of halving can be told apart from the cross-fit cancellation."""
    hA, hB = metric_norms(HA, ginv)["fro"], metric_norms(HB, ginv)["fro"]
    mA, mB = metric_norms(HA - K, ginv)["fro"], metric_norms(HB - K, ginv)["fro"]
    return {
        "half_hess_A": hA,
        "half_hess_B": hB,
        "half_hess_mean": 0.5 * (hA + hB),
        "half_mismatch_mean": 0.5 * (mA + mB),
    }


def _ratio(num: np.ndarray, den: np.ndarray) -> Dict[str, float]:
    m = np.isfinite(num) & np.isfinite(den)
    return {
        "medians": float(np.median(num[m]) / np.median(den[m])),
        "per_anchor_p50": float(np.median(num[m] / np.maximum(den[m], 1e-300))),
    }


def crossfit_summary(cols: Dict[str, np.ndarray], K_norm: np.ndarray) -> Dict[str, Any]:
    ab, full2 = cols["xfit_hess_sq"], cols["hess_full_sq"]
    m = np.isfinite(ab) & np.isfinite(full2)
    plain = _ratio(np.sqrt(full2), K_norm)
    xfit = _ratio(cols["xfit_hess"], K_norm)
    return {
        "hess_full_p50": float(np.median(np.sqrt(full2[m]))),
        "xfit_hess_p50": float(np.median(cols["xfit_hess"][m])),
        "xfit_mismatch_p50": float(np.median(cols["xfit_mismatch"][m])),
        "negative_share": float((ab[m] < 0).mean()),
        "negative_mismatch_share": float((cols["xfit_mismatch_sq"][m] < 0).mean()),
        "noise_share_p50": float(np.median(cols["noise_energy"][m] / np.maximum(full2[m], 1e-300))),
        "noise_share_of_sums": float(cols["noise_energy"][m].sum() / full2[m].sum()),
        "H_over_K_plain_medians": plain["medians"],
        "H_over_K_plain_per_anchor_p50": plain["per_anchor_p50"],
        "H_over_K_xfit_medians": xfit["medians"],
        "H_over_K_xfit_per_anchor_p50": xfit["per_anchor_p50"],
    }


def phi_columns(
    Hphi: np.ndarray, H_full: np.ndarray, K: np.ndarray, P: np.ndarray, ginv: np.ndarray
) -> Dict[str, np.ndarray]:
    """Per anchor: ||Hess phi||_g, ||Hess phi - K||_g and its g-cosines with K, probe_emp (P) and the plain Hess y."""
    return {
        "phi_hess": metric_norms(Hphi, ginv)["fro"],
        "phi_mismatch_dec": metric_norms(Hphi - K, ginv)["fro"],
        "phi_cos_K": _cos(Hphi, K, ginv),
        "phi_cos_emp": _cos(Hphi, P, ginv),
        "phi_cos_H": _cos(Hphi, H_full, ginv),
    }


def phi_summary(cols: Dict[str, np.ndarray], K_norm: np.ndarray) -> Dict[str, Any]:
    r = _ratio(cols["phi_hess"], K_norm)
    return {
        "phi_hess_p50": float(np.nanmedian(cols["phi_hess"])),
        "phi_mismatch_p50": float(np.nanmedian(cols["phi_mismatch_dec"])),
        "H_over_K_phi_medians": r["medians"],
        "H_over_K_phi_per_anchor_p50": r["per_anchor_p50"],
        "cos_K_p25_p50_p75": [float(v) for v in np.nanpercentile(cols["phi_cos_K"], [25, 50, 75])],
        "cos_emp_p25_p50_p75": [float(v) for v in np.nanpercentile(cols["phi_cos_emp"], [25, 50, 75])],
        "cos_H_p25_p50_p75": [float(v) for v in np.nanpercentile(cols["phi_cos_H"], [25, 50, 75])],
    }


def partials_with_boot(
    cols: Dict[str, np.ndarray],
    names: Tuple[str, ...],
    r2: np.ndarray,
    Z: np.ndarray,
    blocks: np.ndarray,
    n_perm: int,
    n_boot: int,
) -> Dict[str, Dict[str, Any]]:
    """The paper's density-controlled partial (Freedman-Lane p) and its cluster-bootstrap interval over ``blocks``."""
    from curvyprobes.experiments.review_robustness import BOOT_SEED, cluster_bootstrap  # module-level would cycle

    out = {}
    for c in names:
        row = partial_row(cols[c], r2, Z, n_perm)
        row["boot"] = cluster_bootstrap(cols[c], r2, Z, blocks, n_boot, BOOT_SEED)
        row["median"] = float(np.nanmedian(cols[c]))
        out[c] = row
    return out


def _print_partials(d: int, name: str, rows: Dict[str, Dict[str, Any]], n_blocks: int) -> None:
    for c, r in rows.items():
        b = r["boot"]
        print(
            f"[denoise d={d}] {name:16s} {c:18s} partial {r['partial']:+.3f} p {r['p']:.4f}  "
            f"{n_blocks}-block [{b['lo']:+.3f}, {b['hi']:+.3f}]{' *' if b['excludes_zero'] else ''}",
            flush=True,
        )


def denoise_block(
    cfg: SplitRunConfig,
    X: np.ndarray,
    a: np.ndarray,
    panel: Dict[str, np.ndarray],
    geo: Dict[str, np.ndarray],
    per_label: Dict[str, Dict[str, Any]],
    lq: Dict[str, Any],
    lqA: Dict[str, Any] | None,
    lqB: Dict[str, Any] | None,
    phi: Dict[str, Dict[str, Any]] | None,
    d: int,
    n_perm: int,
    blocks: np.ndarray,
    record_path: Path,
) -> None:
    """One ``denoise`` row per label: the plain medians and partials, the cross-fit summary and partials and the halving
    control (with ``--xfit-product``, from lqA/lqB), the phi summary and partials (with ``--phi-hessian``), their
    agreement, and the analytic floor correction with its agreement with the cross-fit (with ``--floor-correction``)."""
    ginv = geo["ginv"]
    from curvyprobes.experiments.review_robustness import N_BOOT  # function-local: see partials_with_boot

    n_boot = N_BOOT if cfg.mode == "physics" else 200
    n_blocks = int(np.unique(blocks).size)
    lq_phi = None
    if phi is not None:  # phi at every row, and the label on phi's held-out rows only (a leakage-free comparator)
        targets: Dict[str, np.ndarray] = {}
        for n, f in phi.items():
            y_hold = np.full_like(per_label[n]["y"], np.nan)
            y_hold[f["holdout_idx"]] = per_label[n]["y"][f["holdout_idx"]]
            targets[f"f:{n}"], targets[f"yh:{n}"] = f["phi"], y_hold
        lq_phi = local_quadratics(X, a, panel["indices"], geo, targets, cfg.probe.min_finite)
    lf = None
    if cfg.floor_correction:
        pairs = {n: (L["y"], L["y_hat"]) for n, L in per_label.items()}
        lf = local_floors(X, a, panel["indices"], geo, pairs, cfg.probe.min_finite)
    for name, L in per_label.items():
        H_full, P = lq["hess"][f"y:{name}"], lq["hess"][f"p:{name}"]
        split = split_columns(geo, L["w"], L["b0"], H_full, P, d)
        K, sc = cast(np.ndarray, split["pf_full"]), split["cols"]
        K_norm = sc["pf_full"]
        row: Dict[str, Any] = {
            "experiment": EXPERIMENT,
            "row": "denoise",
            "mode": cfg.mode,
            "d": d,
            "label": name,
            "timestamp": utc_now(),
            "n_boot": n_boot,
            "n_blocks": n_blocks,
            "plain": {
                c: float(np.nanmedian(sc[c])) for c in ("hess_label", "pf_full", "probe_emp", "hess_mismatch_dec")
            },
            "plain_partials": partials_with_boot(sc, PLAIN_PARTIALS, L["r2"], L["Z_multi"], blocks, n_perm, n_boot),
            "xfit": None,
            "half": None,
            "phi": None,
            "agreement": None,
        }
        xc = pc = None
        if cfg.xfit_product and lqA is not None and lqB is not None:
            xc = crossfit_columns(lqA["hess"][f"y:{name}"], lqB["hess"][f"y:{name}"], H_full, K, ginv)
            row["xfit"] = {
                **crossfit_summary(xc, K_norm),
                "partials": partials_with_boot(xc, XFIT_PARTIALS, L["r2"], L["Z_multi"], blocks, n_perm, n_boot),
            }
            s = row["xfit"]
            print(
                f"\n[denoise d={d}] {name}: plain ||H|| p50 {s['hess_full_p50']:.4g}, ||K|| p50 {row['plain']['pf_full']:.4g}, "
                f"H/K {s['H_over_K_plain_medians']:.2f}; cross-fit ||H|| p50 {s['xfit_hess_p50']:.4g} "
                f"(negative share {s['negative_share']:.2f}, noise share p50 {s['noise_share_p50']:.2f}), H/K {s['H_over_K_xfit_medians']:.2f}",
                flush=True,
            )
            _print_partials(d, name, s["partials"], n_blocks)
            hc = half_columns(lqA["hess"][f"y:{name}"], lqB["hess"][f"y:{name}"], K, ginv)
            row["half"] = {
                "half_hess_p50": float(np.nanmedian(hc["half_hess_mean"])),
                "half_mismatch_p50": float(np.nanmedian(hc["half_mismatch_mean"])),
                "H_over_K_half_medians": _ratio(hc["half_hess_mean"], K_norm)["medians"],
                "partials": partials_with_boot(hc, HALF_PARTIALS, L["r2"], L["Z_multi"], blocks, n_perm, n_boot),
            }
            s = row["half"]
            print(
                f"[denoise d={d}] {name}: halving control: half-patch plain ||H|| p50 {s['half_hess_p50']:.4g}, "
                f"H/K {s['H_over_K_half_medians']:.2f}",
                flush=True,
            )
            _print_partials(d, name, s["partials"], n_blocks)
        if phi is not None and lq_phi is not None:
            pc = phi_columns(lq_phi["hess"][f"f:{name}"], H_full, K, P, ginv)
            H_hold = lq_phi["hess"][f"yh:{name}"]
            f = phi[name]
            row["phi"] = {
                **phi_summary(pc, K_norm),
                "cos_holdout_y_p25_p50_p75": [
                    float(v) for v in np.nanpercentile(_cos(lq_phi["hess"][f"f:{name}"], H_hold, ginv), [25, 50, 75])
                ],
                "cos_holdout_y_vs_full_p25_p50_p75": [
                    float(v) for v in np.nanpercentile(_cos(H_hold, H_full, ginv), [25, 50, 75])
                ],
                "holdout_fit_anchors": int(np.isfinite(H_hold[:, 0, 0]).sum()),
                "r2_train": f["r2_train"],
                "r2_holdout": f["r2_holdout"],
                "ridge_oof_r2": L["global_oof_r2"],
                "epochs": f["epochs"],
                "best_epoch": f["best_epoch"],
                "quad_r2_p50": float(np.nanmedian(lq_phi["r2_quad"][f"f:{name}"])),
                "partials": partials_with_boot(pc, PHI_PARTIALS, L["r2"], L["Z_multi"], blocks, n_perm, n_boot),
            }
            s = row["phi"]
            print(
                f"[denoise d={d}] {name}: phi ||H|| p50 {s['phi_hess_p50']:.4g}, H/K {s['H_over_K_phi_medians']:.2f}, "
                f"cos(K) p50 {s['cos_K_p25_p50_p75'][1]:+.2f}, cos(emp) p50 {s['cos_emp_p25_p50_p75'][1]:+.2f}, "
                f"cos(H plain) p50 {s['cos_H_p25_p50_p75'][1]:+.2f}, cos(H on phi's held-out rows) p50 "
                f"{s['cos_holdout_y_p25_p50_p75'][1]:+.2f} (that fit vs full {s['cos_holdout_y_vs_full_p25_p50_p75'][1]:+.2f}); "
                f"holdout R2 {s['r2_holdout']:.3f}",
                flush=True,
            )
            _print_partials(d, name, s["partials"], n_blocks)
        if lf is not None:
            fc = hf.floor_columns(lf[name], sc)
            agree = hf.floor_vs_crossfit(fc, xc) if xc is not None else None
            row["floor"] = {
                **hf.floor_summary(fc, K_norm),
                "vs_crossfit": agree,
                "partials": partials_with_boot(fc, hf.FLOOR_PARTIALS, L["r2"], L["Z_multi"], blocks, n_perm, n_boot),
            }
            hf.print_floor(d, name, row["floor"], agree)
            _print_partials(d, name, row["floor"]["partials"], n_blocks)
        if xc is not None and pc is not None:
            row["agreement"] = {
                "rho_xfit_sq_vs_phi_sq": spearman_finite(xc["xfit_hess_sq"], pc["phi_hess"] ** 2),
                "rho_xfit_vs_plain": spearman_finite(xc["xfit_hess_sq"], xc["hess_full_sq"]),
                "rho_phi_vs_plain": spearman_finite(pc["phi_hess"], np.sqrt(xc["hess_full_sq"])),
                "xfit_over_phi_medians": float(row["xfit"]["xfit_hess_p50"] / max(row["phi"]["phi_hess_p50"], 1e-300)),
                "cos_phi_vs_plain_p50": row["phi"]["cos_H_p25_p50_p75"][1],
            }
            g = row["agreement"]
            print(
                f"[denoise d={d}] {name}: agreement rho(<A,B>, ||H phi||^2) {g['rho_xfit_sq_vs_phi_sq']:+.2f}, "
                f"xfit/phi medians {g['xfit_over_phi_medians']:.2f}",
                flush=True,
            )
        append(row, record_path)
