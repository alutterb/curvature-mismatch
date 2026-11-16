"""Gains, intervals and tables for the held-out additive curvature test, from the arrays curv_additive.py stores.
`python -m curvyprobes curv-additive-analyse --npz curv_additive_<encoder>.npz --out-json <encoder>_nested.json`.

Pure numpy on per-anchor aggregates: no embedding, no label. Column 0 of every Gram matrix is the probe's residual,
columns 1.. are FEATURES in order. A model with features J and an intercept fitted on the training rows has test error
GS[0,0] - 2 gamma.GS[J,0] + gamma^T GS[J,J] gamma, so its gain over the intercept-only baseline is the last two terms.
Brought in from the cp-curv-additive analysis (2026-11-11) with its numbers unchanged; the bootstrap weights are the
package's ``stats.block_weights``, of which the script carried a copy.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np

from curvyprobes.stats import block_weights


N_BOOT, BOOT_SEED, Q = 2000, 20261112, (2.5, 97.5)
SINGLE = (
    "curv",
    "curv_full",
    "rand_normal",
    "rot_tangent",
    "shuffle",
    "generic",
    "iso",
    "lin_S",
    "undo_lit",
    "undo_glob",
)
PAIRS = (("curv", "undo_lit"), ("curv", "undo_glob"), ("lin_S", "curv"))
CONTROLS = ("rand_normal", "rot_tangent", "shuffle", "generic", "iso", "lin_S")


def solve(A: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Least-squares coefficients; the pseudo-inverse keeps a collinear pair (curv and undo_glob at alpha*) finite."""
    return cast(np.ndarray, np.einsum("...jk,...k->...j", np.linalg.pinv(A, rcond=1e-10, hermitian=True), c))


def d_sse(gamma: np.ndarray, GS: np.ndarray, J: List[int]) -> np.ndarray:
    """Drop in test squared error from adding gamma . features: 2 gamma.GS[J,0] - gamma^T GS[J,J] gamma."""
    c, A = GS[..., J, 0], GS[..., J, :][..., :, J]
    return cast(
        np.ndarray, 2.0 * np.einsum("...j,...j->...", gamma, c) - np.einsum("...j,...jk,...k->...", gamma, A, gamma)
    )


def per_anchor(GT: np.ndarray, GS: np.ndarray, J: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    """gamma (B, F, k) fitted on each anchor's training rows, and the drop in its test squared error (B, F)."""
    gamma = solve(GT[..., J, :][..., :, J], GT[..., J, 0])
    return gamma, d_sse(gamma, GS, J)


def shared(
    GT: np.ndarray, GS: np.ndarray, sstT: np.ndarray, J: List[int], w: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """One gamma per fold for all anchors: gamma_f = argmin sum_a w_a SSE_train,af / SST_train,af. w (B,) or (R, B).
    Returns gamma (..., F, k) and the per-anchor drop in test squared error (..., B, F)."""
    A = GT[..., J, :][..., :, J] / sstT[..., None, None]
    c = GT[..., J, 0] / sstT[..., None]
    gamma = solve(np.einsum("...b,bfjk->...fjk", w, A), np.einsum("...b,bfj->...fj", w, c))
    cs, As = GS[..., J, 0], GS[..., J, :][..., :, J]
    drop = 2.0 * np.einsum("...fj,bfj->...bf", gamma, cs) - np.einsum("...fj,bfjk,...fk->...bf", gamma, As, gamma)
    return gamma, drop


def interval(values: np.ndarray) -> List[float]:
    lo, hi = np.percentile(values, Q)
    return [float(lo), float(hi)]


def wmean(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return cast(np.ndarray, (w * x).sum(axis=-1) / w.sum(axis=-1))


def summarise(
    z: Any,
    label: str,
    setting: str,
    names: List[str],
    blocks: np.ndarray,
    floor_G: Optional[np.ndarray] = None,
    design: str = "nested",
) -> Dict[str, Any]:
    """Every reported number for one label at one penalty setting. design: 'nested' (primary) or 'oof'."""

    def key(k: str) -> np.ndarray:
        return np.asarray(z[f"{label}:{setting}:{k}"])

    GT, GS = (key("GT"), key("GS")) if design == "nested" else (key("GTo"), key("GSo"))
    sst, n, sstT, sse_raw, ceil = key("sst"), key("n"), key("sstT"), key("sse_raw"), key("ceil")
    ok = np.isfinite(sst)
    GT, GS, sst, n, sstT, sse_raw, ceil, blocks = (v[ok] for v in (GT, GS, sst, n, sstT, sse_raw, ceil, blocks))
    B = int(ok.sum())
    Wb = block_weights(blocks, N_BOOT, BOOT_SEED)
    col = {name: 1 + i for i, name in enumerate(names)}
    sse0 = GS[:, :, 0, 0].sum(axis=1)  # baseline: probe plus a patch intercept fitted on the training rows
    out: Dict[str, Any] = {
        "n_anchors": B,
        "local_r2_probe_patch_intercept_p50_mean": [float(np.median(1 - sse0 / sst)), float(np.mean(1 - sse0 / sst))],
        "local_r2_probe_as_fitted_p50": float(np.median(1 - sse_raw.sum(axis=1) / sst)),
        "intercept_gain_mean": float(np.mean((sse_raw.sum(axis=1) - sse0) / sst)),
        "models": {},
    }
    gains: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}

    def report(name: str, J: List[int], kind: str) -> None:
        if kind == "per_anchor":
            gamma, drop = per_anchor(GT, GS, J)
            g = drop.sum(axis=1) / sst
            boot = wmean(g[None, :], Wb)
            extra: Dict[str, Any] = {
                "gamma_p25_p50_p75": [float(v) for v in np.percentile(gamma[..., 0], [25, 50, 75])],
                "gamma_pos": float(np.mean(gamma[..., 0] > 0)),
            }
        else:
            gamma, drop = shared(GT, GS, sstT, J, np.ones(B))
            g = drop.sum(axis=1) / sst
            _, drop_b = shared(GT, GS, sstT, J, Wb)
            boot = wmean(drop_b.sum(axis=2) / sst[None, :], Wb)
            extra = {"gamma_by_fold": gamma.tolist()}
            drop_boot = drop_b
        res = {
            "gain_mean": float(g.mean()),
            "gain_ci": interval(boot),
            "gain_p50": float(np.median(g)),
            "help": float(np.mean(g > 0)),
            "rel_error_drop": float(drop.sum() / sse0.sum()),
            **extra,
        }
        if floor_G is not None:
            G = floor_G[ok]
            fin = np.isfinite(G)
            dm = drop.sum(axis=1) / n
            res["floor_share"] = float(dm[fin].sum() / G[fin].sum())
            if kind == "per_anchor":
                res["floor_share_ci"] = interval((Wb[:, fin] @ dm[fin]) / (Wb[:, fin] @ G[fin]))
            else:
                dmb = drop_boot.sum(axis=2) / n[None, :]
                res["floor_share_ci"] = interval((Wb[:, fin] * dmb[:, fin]).sum(axis=1) / (Wb[:, fin] @ G[fin]))
        if len(J) == 1 and kind == "shared":
            # the best any single gamma could do if it were chosen on the test rows themselves (an upper bound)
            eq, qq = GS[:, :, J[0], 0].sum(axis=1), GS[:, :, J[0], J[0]].sum(axis=1)
            g_or = (eq / sst).sum() / (qq / sst).sum()
            res["oracle"] = {
                "shared_gamma": float(g_or),
                "shared_gain_mean": float(((2 * g_or * eq - g_or**2 * qq) / sst).mean()),
                "per_anchor_gain_mean": float((eq**2 / (qq * sst)).mean()),
            }
        gains[(name, kind)] = (g, boot)
        out["models"].setdefault(name, {})[kind] = res

    for kind in ("per_anchor", "shared"):
        for name in SINGLE:
            report(name, [col[name]], kind)
        for pair in PAIRS:
            report("+".join(pair), [col[p] for p in pair], kind)
        for c in CONTROLS:  # curv minus control, paired over the same bootstrap draws
            diff_boot = gains[("curv", kind)][1] - gains[(c, kind)][1]
            out["models"]["curv"][kind][f"minus_{c}"] = {
                "mean": float((gains[("curv", kind)][0] - gains[(c, kind)][0]).mean()),
                "ci": interval(diff_boot),
            }
        for pair in PAIRS:  # what the second feature adds to the first
            first, both = gains[(pair[0], kind)], gains[("+".join(pair), kind)]
            out["models"]["+".join(pair)][kind]["over_first"] = {
                "mean": float((both[0] - first[0]).mean()),
                "ci": interval(both[1] - first[1]),
            }
    if design == "nested" and np.isfinite(ceil).any():
        for j, name in enumerate(("loc_lin", "loc_quad")):
            sse, cross = ceil[:, :, 3 * j].sum(axis=1), ceil[:, :, 3 * j + 1].sum(axis=1)
            real, xfit = (sse0 - sse) / sst, cross / sst
            out["models"][name] = {
                "realised_gain_mean": float(real.mean()),
                "realised_gain_ci": interval(wmean(real[None, :], Wb)),
                "realised_help": float(np.mean(real > 0)),
                "xfit_explained_mean": float(xfit.mean()),
                "xfit_explained_ci": interval(wmean(xfit[None, :], Wb)),
                "rel_error_drop": float((sse0 - sse).sum() / sse0.sum()),
            }
            if floor_G is not None:
                G = floor_G[ok]
                fin = np.isfinite(G)
                out["models"][name]["floor_share"] = float(((sse0 - sse) / n)[fin].sum() / G[fin].sum())
                out["models"][name]["xfit_floor_share"] = float((cross / n)[fin].sum() / G[fin].sum())
                out["models"][name]["xfit_floor_share_ci"] = interval(
                    (Wb[:, fin] @ (cross / n)[fin]) / (Wb[:, fin] @ G[fin])
                )
        if floor_G is not None:
            G = floor_G[ok]
            fin = np.isfinite(G)
            out["floor_G_mean"] = float(G[fin].mean())
            out["local_mse_baseline_mean"] = float((sse0 / n)[fin].mean())
            out["floor_over_baseline_mse"] = float(G[fin].sum() / (sse0 / n)[fin].sum())
            out["floor_local_r2_units_mean"] = float((G * n / sst)[fin].mean())  # G^_a over the patch's label variance
    out["_arrays"] = {"ok": ok, "r0": 1 - sse0 / sst, "Wb": Wb, "gains": gains}  # for cross-label contrasts; not saved
    return out


def contrasts(result: Dict[str, Any], labels: List[str]) -> None:
    """Contrasts across labels and settings on the same anchors and bootstrap draws: a real label minus its
    linear-null twin (curv, both gammas), and the share of the tuning gain the curvature term recovers at alpha = 100."""
    for label in labels:
        twin = f"null_{label}"
        for setting in ("alpha100", "alphastar"):
            s = result[label][setting]
            if twin in result and np.array_equal(s["_arrays"]["ok"], result[twin][setting]["_arrays"]["ok"]):
                t = result[twin][setting]
                for kind in ("per_anchor", "shared"):
                    (g, boot), (gt, boot_t) = (
                        s["_arrays"]["gains"][("curv", kind)],
                        t["_arrays"]["gains"][("curv", kind)],
                    )
                    s["models"]["curv"][kind]["minus_twin"] = {
                        "mean": float((g - gt).mean()),
                        "ci": interval(boot - boot_t),
                    }
        a, b = result[label]["alpha100"], result[label]["alphastar"]
        if np.array_equal(a["_arrays"]["ok"], b["_arrays"]["ok"]):
            Wb = a["_arrays"]["Wb"]
            tune = b["_arrays"]["r0"] - a["_arrays"]["r0"]
            tune_boot = wmean(tune[None, :], Wb)
            a["tuning_gain_local_r2_mean"] = float(tune.mean())
            for kind in ("per_anchor", "shared"):
                g, boot = a["_arrays"]["gains"][("curv", kind)]
                a["models"]["curv"][kind]["share_of_tuning_gain"] = {
                    "mean": float(g.mean() / tune.mean()),
                    "ci": interval(boot / tune_boot),
                }


def check_committed(z: Any, label: str, names: List[str], committed: Any) -> Dict[str, float]:
    """At alpha = 100 the all-out-of-fold vectors are those of the committed geometry-control run: its oof:S_model and
    oof:S cross products follow from this run's Gram matrix. Returns the largest relative difference per quantity."""
    G = z[f"{label}:alpha100:Go_all"]
    c, s = 1 + names.index("curv"), 1 + names.index("lin_S")
    mine = {
        "oof:S_model:eq": G[:, 0, c] + G[:, s, c],
        "oof:S_model:qq": G[:, c, c],
        "oof:S:eq": G[:, 0, s] + G[:, s, s],
        "oof:S:qq": G[:, s, s],
        "S:sst": z[f"{label}:alpha100:sst"],
    }
    res = {}
    for k, v in mine.items():
        ref = committed[f"{label}:ctl:{k}"][: v.shape[0]]
        m = np.isfinite(v) & np.isfinite(ref)
        res[k] = float(np.max(np.abs(v[m] - ref[m]) / np.maximum(np.abs(ref[m]), 1e-300)))
    return res


def fmt(x: float, ci: Optional[List[float]] = None, prec: int = 4) -> str:
    s = f"{x:+.{prec}f}"
    return s if ci is None else f"{s} [{ci[0]:+.{prec}f}, {ci[1]:+.{prec}f}]"


def tables(summ: Dict[str, Any], label: str, setting: str) -> str:
    m = summ["models"]
    lines = [
        f"### {label}, {setting}: {summ['n_anchors']} anchors; local R2 of the probe with a patch intercept, median "
        f"{summ['local_r2_probe_patch_intercept_p50_mean'][0]:.3f} (as fitted {summ['local_r2_probe_as_fitted_p50']:.3f})",
        "| feature | per-anchor gamma: mean gain [95%] | median | help | gamma p50 | shared gamma: mean gain [95%] | gamma (folds) | floor share (per-anchor / shared) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in list(SINGLE) + ["+".join(p) for p in PAIRS]:
        pa, sh = m[name]["per_anchor"], m[name]["shared"]
        gam = np.asarray(sh["gamma_by_fold"])
        fs = f"{pa['floor_share']:+.3f} / {sh['floor_share']:+.3f}" if "floor_share" in pa else "--"
        lines.append(
            f"| {name} | {fmt(pa['gain_mean'], pa['gain_ci'], 5)} | {pa['gain_p50']:+.5f} | {pa['help']:.2f} | "
            f"{pa['gamma_p25_p50_p75'][1]:+.3f} | {fmt(sh['gain_mean'], sh['gain_ci'], 5)} | "
            f"{', '.join(f'{v:+.3f}' for v in gam.mean(axis=0))} | {fs} |"
        )
    for name in ("loc_lin", "loc_quad"):
        if name in m:
            c = m[name]
            lines.append(
                f"| {name} (ceiling) | realised {fmt(c['realised_gain_mean'], c['realised_gain_ci'], 5)} | | "
                f"{c['realised_help']:.2f} | | cross-fitted {fmt(c['xfit_explained_mean'], c['xfit_explained_ci'], 5)} | | "
                f"{c.get('floor_share', float('nan')):+.3f} |"
            )
    lines.append("")
    lines.append("curv minus control, mean gain [95%], per-anchor gamma | shared gamma:")
    for c in CONTROLS + ("twin",):
        if f"minus_{c}" not in m["curv"]["per_anchor"]:
            continue
        a, b = m["curv"]["per_anchor"][f"minus_{c}"], m["curv"]["shared"][f"minus_{c}"]
        lines.append(f"- {c}: {fmt(a['mean'], a['ci'], 5)} | {fmt(b['mean'], b['ci'], 5)}")
    if "share_of_tuning_gain" in m["curv"]["per_anchor"]:
        a, b = m["curv"]["per_anchor"]["share_of_tuning_gain"], m["curv"]["shared"]["share_of_tuning_gain"]
        lines.append(
            f"- tuning raises this local R2 by {summ['tuning_gain_local_r2_mean']:+.4f}; curv recovers "
            f"{fmt(a['mean'], a['ci'], 3)} of it (per-anchor gamma) | {fmt(b['mean'], b['ci'], 3)} (shared)"
        )
    for p in PAIRS:
        a, b = m["+".join(p)]["per_anchor"]["over_first"], m["+".join(p)]["shared"]["over_first"]
        lines.append(f"- {p[1]} added to {p[0]}: {fmt(a['mean'], a['ci'], 5)} | {fmt(b['mean'], b['ci'], 5)}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--npz", required=True)
    p.add_argument("--floor-dir", help="results/floor (ViT-B): the local floor G^_a per anchor")
    p.add_argument("--committed-npz", help="the committed geometry-control arrays at alpha = 100, for the tie-in check")
    p.add_argument("--out-json")
    p.add_argument("--out-md")
    p.add_argument("--design", default="nested", choices=["nested", "oof"])
    args = p.parse_args(argv)
    z = np.load(args.npz)
    names = [str(v) for v in z["features"]]
    blocks = z["blocks"]
    labels = sorted({k.split(":")[0] for k in z.files if k.endswith(":sst")})
    result: Dict[str, Any] = {}
    md: List[str] = []
    for label in labels:
        floor_G = None
        if args.floor_dir and (Path(args.floor_dir) / f"floor_{label}_arrays.npz").exists():
            fz = np.load(Path(args.floor_dir) / f"floor_{label}_arrays.npz")
            assert np.array_equal(fz["anchor_idx"][: len(z["anchor_idx"])], z["anchor_idx"]), "floor anchors differ"
            assert np.array_equal(fz["blocks"][: len(blocks)], blocks), "floor blocks differ"
            floor_G = np.nanmean(np.stack([fz["side0_G"], fz["side1_G"]]), axis=0)[: len(blocks)]
        if args.committed_npz and f"{label}:ctl:oof:S:eq" in np.load(args.committed_npz).files:
            chk = check_committed(z, label, names, np.load(args.committed_npz))
            md.append(
                f"tie-in to the committed geometry-control arrays, {label}, alpha = 100, max relative difference: {chk}"
            )
            result.setdefault(label, {})["check_committed"] = chk
        for setting in ("alpha100", "alphastar"):
            result.setdefault(label, {})[setting] = summarise(z, label, setting, names, blocks, floor_G, args.design)
    contrasts(result, labels)
    for label in labels:
        for setting in ("alpha100", "alphastar"):
            md.append(tables(result[label][setting], label, setting))
            md.append("")
            result[label][setting].pop("_arrays")
    text = "\n".join(md)
    print(text)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(result, indent=1))
    if args.out_md:
        Path(args.out_md).write_text(text)


if __name__ == "__main__":
    main()
