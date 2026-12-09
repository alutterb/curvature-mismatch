"""Record readers for the scaling sweep, ported from the manuscript's appendix generator (appendix_gen.py)
so the sweep tables read records exactly the way the paper's appendix does. Ported, not imported: the
experiment code never depends on the manuscript tree.

Moved from curvature-experiment/sweep/extract.py (P3 step 10); read_rows is storage.records.read_rows and _indep is
stats.min_degree_independent (spec 5.4).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.stats

from curvyprobes.stats import min_degree_independent as _indep
from curvyprobes.storage.records import read_rows  # noqa: F401  (re-exported: sweep/aggregate.py reads it here)


LABELS = ("mag_r", "photo_z", "smooth_fraction", "stellar_mass")


def split_cells(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """(label, column) -> the multiscale block of every split result cell."""
    return {
        (r["label"], c): v["multiscale"] for r in rows if r.get("row") == "result"
        for c, v in r["columns"].items() if isinstance(v, dict) and "multiscale" in v
    }


def xfit_cells(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """(label, column) -> the cell of every xfit row."""
    return {(r["label"], c): v for r in rows if r.get("row") == "xfit" for c, v in r["columns"].items()}


def xfit_hess_cos_p50(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """Median split-half Hessian cosine per label (appendix_gen reads hessian_split_half_cos_p25_p50_p75[1])."""
    out: Dict[str, float] = {}
    for r in (r for r in rows if r.get("row") == "xfit"):
        if "hessian_split_half_cos_p25_p50_p75" in r:
            out[r["label"]] = float(r["hessian_split_half_cos_p25_p50_p75"][1])
        elif "hessian_split_half_cos_p50" in r:
            out[r["label"]] = float(r["hessian_split_half_cos_p50"])
    return out


def global_r2(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """Global OOF R^2 per label from the result rows."""
    return {r["label"]: r["global_oof_r2"] for r in rows if r.get("row") == "result" and "global_oof_r2" in r}


def var_explained(rows: List[Dict[str, Any]]) -> Optional[float]:
    """var_explained of the first fit row, else None."""
    vals = [r["var_explained"] for r in rows if r.get("row") == "fit"]
    return vals[0] if vals else None


def devices(rows: List[Dict[str, Any]]) -> List[str]:
    """Devices named by the environment rows (records written before the device flag carry none)."""
    return sorted({str(r["device"]) for r in rows if r.get("row") == "environment" and "device" in r})


def cf_summary(npz_path: str | Path, labels: Sequence[str] = LABELS) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Counterfactual help/hurt shares, median Delta R^2 at t = +-1 and (S_model) the median t* per label."""
    z = np.load(npz_path)
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for lab in labels:
        if f"{lab}:S_model:eq" not in z.files:
            continue
        out[lab] = {}
        for var in ("S_model", "random_qmatched"):
            eq, qq, cv = z[f"{lab}:{var}:eq"], z[f"{lab}:{var}:qq"], z[f"{lab}:{var}:r2_curve"]
            m = np.isfinite(eq)
            dp, dm = cv[m, 4] - cv[m, 2], cv[m, 0] - cv[m, 2]
            entry = {"help": float(np.mean(dp > 0)), "hurt": float(np.mean(dm < 0)), "d_r2_plus": float(np.median(dp)),
                     "d_r2_minus": float(np.median(dm))}
            if var == "S_model":
                entry["t_star"] = float(np.median(eq[m] / np.maximum(qq[m], 1e-300)))
            out[lab][var] = entry
    return out


def _ptex(p: float) -> str:
    """LaTeX upper bound of a p-value: c x 10^e with c in 1..9."""
    e = int(np.floor(np.log10(p)))
    c = int(np.ceil(p / 10**e - 1e-9))
    if c == 10:
        c, e = 1, e + 1
    return "%d\\times 10^{%d}" % (c, e) if c > 1 else "10^{%d}" % e


def sign_test(
    cf_npz: str | Path, thin_npz: str | Path, thr: float = 0.05, labels: Sequence[str] = LABELS
) -> Dict[str, Dict[str, float]]:
    """Help/hurt sign tests on the thinned (overlap <= thr) anchors per label."""
    # Ported from appendix_gen's thinned-anchor block: the mask is `keep & isfinite(r2_curve[:, 0])`
    # (not `isfinite(eq)`), and help/hurt compare r2_curve columns directly (4 > 2, 0 < 2).
    z = np.load(cf_npz)
    keep = _indep(np.load(thin_npz)["overlap"].astype(float), thr)
    out: Dict[str, Dict[str, float]] = {}
    for lab in labels:
        if f"{lab}:S_model:r2_curve" not in z.files:
            continue
        cv = z[f"{lab}:S_model:r2_curve"]
        m = keep & np.isfinite(cv[:, 0])
        n = int(m.sum())
        kh = int((cv[m, 4] > cv[m, 2]).sum())
        ku = int((cv[m, 0] < cv[m, 2]).sum())
        if n == 0:
            out[lab] = {"n": n, **dict.fromkeys(("help", "hurt", "p_help", "p_hurt"), float("nan"))}
            continue
        p_help, p_hurt = (float(scipy.stats.binomtest(k, n, 0.5, alternative="greater").pvalue) for k in (kh, ku))
        out[lab] = {"n": n, "help": kh / n, "hurt": ku / n, "p_help": p_help, "p_hurt": p_hurt}
    return out
