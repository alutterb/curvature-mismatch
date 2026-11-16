"""Every statistic of the review checks' pre-registration from the stored per-anchor sums (review_checks.py), and
TABLE.md. `python -m curvyprobes review-checks-summary <record dir> --out <dir>`.

The sums are arrays (label, penalty, target, row set, anchor) with targets (label, twin, within-patch permutation)
and row sets (full patch, half A, half B). Shares, contrasts and medians are computed on the full sample and on each
of the 2,000 block resamples stored in the record (anchor counts), with group memberships fixed on the full sample.
Intervals are the 2.5 and 97.5 percentiles over the resamples; a pooled statistic is the mean over the four labels,
resample by resample. Definitions: curvature-experiment/results/review-checks/PREREGISTRATION.md.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

from curvyprobes.experiments.planted_labels import weighted_medians
from curvyprobes.experiments.review_checks_table import table
from curvyprobes.storage.records import read_rows


LABELS = ("mag_r", "photo_z", "smooth_fraction", "stellar_mass")
NEIGHBOURHOOD = ("mag_r", "photo_z", "smooth_fraction")
PENALTIES = ("fixed", "tuned")
LABEL, TWIN, PERM = 0, 1, 2
FULL, A, B = 0, 1, 2
BOUND_ONE_SE = 0.1587**2  # P(both halves below one standard error) when the true Gamma is >= 0


def load(record_dir: Path) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
    with np.load(record_dir / "review_checks_vit_base_d16.npz") as z:
        arrays = {k: np.asarray(z[k]) for k in z.files}
    return arrays, read_rows(record_dir / "review_checks_vit_base_d16.jsonl")


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def derived(s: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Per-anchor statistics, each (label, penalty, target, row set, anchor)."""
    den_R = s["RR"] - s["FL"]
    den_H = s["HH"] - s["FL"]
    return {
        "align": _ratio(s["RKs"], np.sqrt(np.maximum(den_R, 0.0)) * np.sqrt(s["KsKs"])),
        "align_rand": _ratio(s["RKv"], np.sqrt(np.maximum(den_R, 0.0)) * np.sqrt(s["KvKv"])),
        "weak_share": _ratio(s["HWk"] - s["FLW"], den_H),
        "t_hat": _ratio(s["RKs"], s["KsKs"]),
        "gamma": 2.0 * s["HK"] - s["KK"],
        "gamma_z": _ratio(2.0 * s["HK"] - s["KK"], 2.0 * np.sqrt(s["VK"])),
        "gamma_S": 2.0 * s["RKs"] - s["KsKs"],
        "gamma_S_z": _ratio(2.0 * s["RKs"] - s["KsKs"], 2.0 * np.sqrt(s["VKs"])),
        "gamma_spread": 2.0 * s["hq"] - s["qq"],
        "D_in": 2.0 * s["eq_in"] - s["qq"],
        "D_oof": 2.0 * s["eq_oof"] - s["qq_oof"],
        "t_star_oof": _ratio(s["eq_oof"], s["qq_oof"]),
        "capture": _ratio(2.0 * s["HK"] - s["KK"], den_H),
        "mismatch": s["HH"] - 2.0 * s["HK"] + s["KK"] - s["FL"],
        "sst": s["sst"],
    }


class Boot:
    """Weighted statistics on the full sample (weights 1) and on every block resample (anchor counts)."""

    def __init__(self, counts: np.ndarray):
        self.W = np.vstack([np.ones((1, counts.shape[1])), counts.astype(np.float64)])

    def mean(self, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
        w = self.W * mask[None, :]
        return np.asarray((w @ np.where(mask, x, 0.0)) / np.maximum(w.sum(axis=1), 1e-300))

    def median(self, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return weighted_medians(np.where(mask, x, np.nan), self.W)

    def spearman(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        m = np.isfinite(a) & np.isfinite(b)
        ra, rb = rankdata(a[m]), rankdata(b[m])
        w = self.W[:, m]
        mw = w.sum(axis=1, keepdims=True)
        ca = ra[None, :] - (w @ ra)[:, None] / mw
        cb = rb[None, :] - (w @ rb)[:, None] / mw
        return np.asarray((w * ca * cb).sum(1) / np.sqrt((w * ca**2).sum(1) * (w * cb**2).sum(1)))


def summary(v: np.ndarray, digits: int = 4) -> Dict[str, Any]:
    """The full-sample value and the 95% interval of a statistic computed by ``Boot`` (row 0 is the full sample)."""
    lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
    return {"value": round(float(v[0]), digits), "lo": round(float(lo), digits), "hi": round(float(hi), digits)}


def contrast(boot: Boot, sel: np.ndarray, outcome: np.ndarray, high_is_misaligned: bool = False) -> Dict[str, Any]:
    """Share of anchors with outcome < 0 in the most misaligned quintile of ``sel`` minus that in the least
    misaligned one (low ``sel`` is misaligned unless ``high_is_misaligned``), with the base rate."""
    m = np.isfinite(sel) & np.isfinite(outcome)
    q20, q80 = np.quantile(sel[m], [0.2, 0.8])
    lo, hi = m & (sel <= q20), m & (sel >= q80)
    worse, better = (hi, lo) if high_is_misaligned else (lo, hi)
    win = (outcome < 0).astype(np.float64)
    return {
        "boot": boot.mean(win, worse) - boot.mean(win, better),
        "misaligned": boot.mean(win, worse),
        "aligned": boot.mean(win, better),
        "base": boot.mean(win, np.isfinite(outcome)),  # every anchor with a defined outcome, not only the ranked ones
        "n": int(m.sum()),
        "n_quintile": int(worse.sum()),
    }


def _cells(fn: Callable[[int, int], Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    return {pen: {lab: fn(li, p) for li, lab in enumerate(LABELS)} for p, pen in enumerate(PENALTIES)}


def _pool(cells: Dict[str, Dict[str, Any]], key: str = "boot") -> np.ndarray:
    return np.asarray(np.mean([c[key] for c in cells.values()], axis=0))


def _report(cells: Dict[str, Dict[str, Dict[str, Any]]], keys: Sequence[str] = ("boot",)) -> Dict[str, Any]:
    """Per penalty: each label's value and interval for ``keys``, and the pooled ones."""
    out: Dict[str, Any] = {}
    for pen, by_label in cells.items():
        row: Dict[str, Any] = {}
        for lab, c in by_label.items():
            row[lab] = {k: summary(c[k]) for k in keys}
            row[lab].update({k: c[k] for k in ("n", "n_quintile") if k in c})
        row["pooled"] = {k: summary(_pool(by_label, k)) for k in keys}
        out[pen] = row
    return out


def owner_test(d: Dict[str, np.ndarray], boot: Boot) -> Dict[str, Any]:
    """Section 5 and 6: the quintile contrasts, their nulls and the reported-only variants."""

    def sel_test(sel_key: str, target: int, sel_set: int, out_set: int, high: bool = False) -> Any:
        return _cells(
            lambda li, p: contrast(boot, d[sel_key][li, p, target, sel_set], d["D_oof"][li, p, target, out_set], high)
        )

    real = sel_test("align", LABEL, A, B)
    twin = sel_test("align", TWIN, A, B)
    rand = _cells(lambda li, p: contrast(boot, d["align_rand"][li, p, LABEL, A], d["D_oof"][li, p, LABEL, B]))
    weak = sel_test("weak_share", LABEL, A, B, high=True)
    weak_twin = sel_test("weak_share", TWIN, A, B, high=True)
    keys = ("boot", "misaligned", "aligned", "base")
    out: Dict[str, Any] = {
        "align": _report(real, keys),
        "align_twin": _report(twin, keys),
        "align_random": _report(rand, keys),
        "weak_share": _report(weak, keys),
        "weak_share_twin": _report(weak_twin, keys),
        "reverse": _report(sel_test("align", LABEL, B, A), keys),
        "same_half": _report(sel_test("align", LABEL, A, A), keys),
        "t_hat": _report(sel_test("t_hat", LABEL, A, B), keys),
        "bars": {},
        "full_patch": {
            pen: {
                lab: {
                    "in_sample": round(float(np.nanmean(d["D_in"][li, p, LABEL, FULL] < 0)), 4),
                    "held_out": round(float(np.nanmean(d["D_oof"][li, p, LABEL, FULL] < 0)), 4),
                    "twin_held_out": round(float(np.nanmean(d["D_oof"][li, p, TWIN, FULL] < 0)), 4),
                    "label_minus_twin": summary(
                        boot.mean(
                            (d["D_oof"][li, p, LABEL, FULL] < 0).astype(np.float64),
                            np.isfinite(d["D_oof"][li, p, LABEL, FULL]),
                        )
                        - boot.mean(
                            (d["D_oof"][li, p, TWIN, FULL] < 0).astype(np.float64),
                            np.isfinite(d["D_oof"][li, p, TWIN, FULL]),
                        )
                    ),
                }
                for li, lab in enumerate(LABELS)
            }
            for p, pen in enumerate(PENALTIES)
        },
        "spearman_align_tstar": {
            pen: {
                lab: summary(boot.spearman(d["align"][li, p, LABEL, A], d["t_star_oof"][li, p, LABEL, B]), 3)
                for li, lab in enumerate(LABELS)
            }
            for p, pen in enumerate(PENALTIES)
        },
    }
    for pen in PENALTIES:
        pr = _pool(real[pen])
        out["bars"][pen] = {
            "B1": summary(pr),
            "B2": summary(pr - _pool(twin[pen])),
            "B3": summary(pr - _pool(rand[pen])),
            "B4": summary(_pool(weak[pen])),
        }
        for v in out["bars"][pen].values():
            v["held"] = bool(v["lo"] > 0)
    return out


def gamma_checks(d: Dict[str, np.ndarray], boot: Boot) -> Dict[str, Any]:
    """Section 7: split-half reproducibility, the one-standard-error bound, the held-out link and the chain."""
    out: Dict[str, Any] = {"reproducibility": {}, "below_one_se": {}, "signs": {}, "heldout_link": {}, "chain": {}}
    for p, pen in enumerate(PENALTIES):
        rep: Dict[str, Any] = {}
        one_se: Dict[str, Any] = {}
        signs: Dict[str, Any] = {}
        link: Dict[str, Any] = {}
        chain: Dict[str, Any] = {}
        rho_real: List[np.ndarray] = []
        rho_perm: List[np.ndarray] = []
        both_g: List[np.ndarray] = []
        both_s: List[np.ndarray] = []
        link_boot: Dict[str, List[np.ndarray]] = {}
        for li, lab in enumerate(LABELS):
            rr = boot.spearman(d["t_hat"][li, p, LABEL, A], d["t_hat"][li, p, LABEL, B])
            rp = boot.spearman(d["t_hat"][li, p, PERM, A], d["t_hat"][li, p, PERM, B])
            rho_real.append(rr)
            rho_perm.append(rp)
            rep[lab] = {"label": summary(rr, 3), "permutation": summary(rp, 3), "difference": summary(rr - rp, 3)}
            row = {}
            for key, store in (("gamma", both_g), ("gamma_S", both_s)):
                zA, zB = d[f"{key}_z"][li, p, LABEL, A], d[f"{key}_z"][li, p, LABEL, B]
                m = np.isfinite(zA) & np.isfinite(zB)
                both = boot.mean(((zA < -1) & (zB < -1)).astype(np.float64), m)
                store.append(both)
                row[key] = summary(both)
            one_se[lab] = row
            gA, gB = d["gamma"][li, p, LABEL, A], d["gamma"][li, p, LABEL, B]
            m = np.isfinite(gA) & np.isfinite(gB)
            signs[lab] = {
                "A_negative": round(float((gA[m] < 0).mean()), 4),
                "B_negative": round(float((gB[m] < 0).mean()), 4),
                "both_negative": round(float(((gA < 0) & (gB < 0))[m].mean()), 4),
                "B_negative_given_A_negative": round(float((gB[m & (gA < 0)] < 0).mean()), 4)
                if (m & (gA < 0)).any()
                else None,
            }
            win = (d["D_oof"][li, p, LABEL, B] < 0).astype(np.float64)
            link[lab] = {}
            for key in ("gamma", "gamma_S"):
                g = d[key][li, p, LABEL, A]
                m = np.isfinite(g) & np.isfinite(d["D_oof"][li, p, LABEL, B])
                v = boot.mean(win, m & (g < 0)) - boot.mean(win, m & (g >= 0))
                link_boot.setdefault(key, []).append(v)
                link[lab][key] = summary(v)
            chain[lab] = {}
            for rows, D_key in ((FULL, "D_in"), (B, "D_oof")):
                vals = [d[k][li, p, LABEL, rows] for k in ("gamma", "gamma_S", "gamma_spread", D_key)]
                m = np.all([np.isfinite(v) for v in vals], axis=0)
                neg = [round(float((v[m] < 0).mean()), 4) for v in vals]
                agree = [round(float(((a < 0) == (b < 0))[m].mean()), 4) for a, b in zip(vals, vals[1:])]
                absorbed = np.median((vals[3] - vals[2])[m] / np.maximum(d["sst"][li, p, LABEL, rows][m], 1e-300))
                chain[lab]["full" if rows == FULL else "B"] = {
                    "negative": dict(zip(("gamma", "gamma_S", "gamma_spread", "D"), neg)),
                    "sign_agreement": dict(zip(("gamma_vs_gamma_S", "gamma_S_vs_spread", "spread_vs_D"), agree)),
                    "absorbed_over_sst_p50": float(absorbed),
                }
        pooled_g, pooled_s = np.mean(both_g, axis=0), np.mean(both_s, axis=0)
        rep["pooled"] = {"difference": summary(np.mean(rho_real, axis=0) - np.mean(rho_perm, axis=0), 3)}
        one_se["pooled"] = {"gamma": summary(pooled_g), "gamma_S": summary(pooled_s)}
        link["pooled"] = {k: summary(np.mean(v, axis=0)) for k, v in link_boot.items()}
        out["reproducibility"][pen], out["below_one_se"][pen] = rep, one_se
        out["signs"][pen], out["heldout_link"][pen], out["chain"][pen] = signs, link, chain
        out.setdefault("bars", {})[pen] = {
            "B5": {**rep["pooled"]["difference"], "held": bool(rep["pooled"]["difference"]["lo"] > 0)},
            "B6": {**one_se["pooled"]["gamma"], "held": bool(one_se["pooled"]["gamma"]["lo"] > BOUND_ONE_SE)},
        }
    return out


def physics_bins(d: Dict[str, np.ndarray], nbhd: np.ndarray, boot: Boot) -> Dict[str, Any]:
    """Section 8: top minus bottom tercile of each neighbourhood variable, full patch."""
    out: Dict[str, Any] = {}
    excl = {"mismatch": 0, "gamma": 0, "capture": 0, "t0_share": 0}
    for j, var in enumerate(NEIGHBOURHOOD):
        x = nbhd[j]
        t1, t2 = np.quantile(x[np.isfinite(x)], [1 / 3, 2 / 3])
        bot, top = np.isfinite(x) & (x <= t1), np.isfinite(x) & (x >= t2)
        out[var] = {"terciles": [round(float(t1), 4), round(float(t2), 4)]}
        for p, pen in enumerate(PENALTIES):
            for li, lab in enumerate(LABELS):
                cell = {}
                for key in ("mismatch", "gamma", "capture"):
                    v = d[key][li, p, LABEL, FULL]
                    m = np.isfinite(v)
                    lo_v, hi_v = boot.median(v, m & bot), boot.median(v, m & top)
                    cell[key] = {
                        "bottom": summary(lo_v),
                        "top": summary(hi_v),
                        "top_minus_bottom": summary(hi_v - lo_v),
                    }
                win = d["D_oof"][li, p, LABEL, FULL]
                m = np.isfinite(win)
                w = (win < 0).astype(np.float64)
                lo_v, hi_v = boot.mean(w, m & bot), boot.mean(w, m & top)
                cell["t0_share"] = {
                    "bottom": summary(lo_v),
                    "top": summary(hi_v),
                    "top_minus_bottom": summary(hi_v - lo_v),
                }
                for key in excl:
                    t = cell[key]["top_minus_bottom"]
                    excl[key] += int(t["lo"] > 0 or t["hi"] < 0)
                out[var].setdefault(pen, {})[lab] = cell
    out["intervals_excluding_zero_of_24"] = excl
    return out


def build(record_dir: Path) -> Dict[str, Any]:
    s, rows = load(record_dir)
    d = derived(s)
    boot = Boot(s["boot_counts"])
    gate = next(r for r in rows if r.get("row") == "gate")
    part4 = {
        r["label"]: {k: v for k, v in r.items() if k not in ("experiment", "row", "label")}
        for r in rows
        if r.get("row") == "part4"
    }
    return {
        "gate": gate,
        "environment": next(r for r in rows if r.get("row") == "environment"),
        "owner_test": owner_test(d, boot),
        "gamma": gamma_checks(d, boot),
        "physics": physics_bins(d, s["neighbourhood"], boot),
        "part4": part4,
        "anchors_without_alignment": {
            pen: {lab: int((~np.isfinite(d["align"][li, p, LABEL, A])).sum()) for li, lab in enumerate(LABELS)}
            for p, pen in enumerate(PENALTIES)
        },
        "twin_anchors_without_alignment": {
            pen: {lab: int((~np.isfinite(d["align"][li, p, TWIN, A])).sum()) for li, lab in enumerate(LABELS)}
            for p, pen in enumerate(PENALTIES)
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("record_dir")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = build(Path(args.record_dir))
    (out / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "TABLE.md").write_text(table(res))


if __name__ == "__main__":
    main()
