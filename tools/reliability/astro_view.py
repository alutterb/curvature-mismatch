"""Descriptive, post hoc (not in the reliability spec): where in the galaxy catalogue the probe is locally unreliable,
and whether the mismatch from one half of the galaxies flags it in the other half beyond the galaxy's own redshift and
magnitude. Inputs: results/reliability/reliability_{label}_arrays.npz (per-anchor columns per half) and
results/reliability/anchor_labels.npz (each anchor's own label values, from tools/reliability/anchor_labels_pod.py run
on the pod through split_reliability's sha-checked loader). Output: results/reliability/astro_view.json.

For each primary label (photo_z, mag_r) and each direction (mismatch from half a, local R^2 from half b):
- the Spearman of the anchor's own redshift and magnitude with local R^2 and with the mismatch (full sample);
- partial Spearman of the mismatch with the other half's local R^2 given the anchor's own redshift and magnitude;
- median local R^2 (half b) per quintile of the anchor's own property x mismatch tercile (half a), with a 32-block
  bootstrap 16th-84th percentile interval (1,000 replicates, seed 20261019) and the cell counts."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

R = Path(__file__).resolve().parents[2] / "results" / "reliability"
A = np.load(R / "anchor_labels.npz")
PROP = {"photo_z": "photo_z", "mag_r": "mag_r"}
rng = np.random.default_rng(20261019)


def partial(x, y, C):
    Z = np.column_stack([np.ones(len(x))] + [rankdata(c) for c in C])
    f = lambda v: rankdata(v) - Z @ np.linalg.lstsq(Z, rankdata(v), rcond=None)[0]  # noqa: E731
    return float(np.corrcoef(f(x), f(y))[0, 1])


out = {"note": "descriptive, post hoc; not pre-registered", "labels": {}}
for L, prop in PROP.items():
    z = np.load(R / f"reliability_{L}_arrays.npz")
    assert np.array_equal(z["anchor_idx"], A["anchor_idx"])
    p, blocks = A[prop], z["blocks"]
    full = {}
    okf = np.isfinite(z["full_r2"]) & np.isfinite(z["full_hess_mismatch_dec"])
    for q in ("photo_z", "mag_r"):
        m = okf & np.isfinite(A[q])
        full[q] = {"rho_local_r2": float(spearmanr(A[q][m], z["full_r2"][m])[0]),
                   "rho_mismatch": float(spearmanr(A[q][m], z["full_hess_mismatch_dec"][m])[0])}
    dirs = {}
    for a, b in (("P0", "P1"), ("P1", "P0")):
        mm, r2 = z[f"{a}_hess_mismatch_dec"], z[f"{b}_r2"]
        ok = np.isfinite(mm) & np.isfinite(r2) & np.isfinite(A["photo_z"]) & np.isfinite(A["mag_r"])
        dirs[f"{a}->{b}"] = {"n": int(ok.sum()), "raw": float(spearmanr(mm[ok], r2[ok])[0]),
                             "partial_given_own_z_mag": partial(mm[ok], r2[ok], [A["photo_z"][ok], A["mag_r"][ok]])}
    mm, r2 = z["P0_hess_mismatch_dec"], z["P1_r2"]
    ok = np.isfinite(mm) & np.isfinite(r2) & np.isfinite(p)
    qe = np.quantile(p[ok], [0, .2, .4, .6, .8, 1]); te = np.quantile(mm[ok], [1 / 3, 2 / 3])
    qi = np.clip(np.searchsorted(qe, p, side="right") - 1, 0, 4); ti = np.searchsorted(te, mm, side="right")
    ub = np.unique(blocks)
    med = np.full((5, 3), np.nan); cnt = np.zeros((5, 3), int); boot = np.full((1000, 5, 3), np.nan)
    for i in range(5):
        for j in range(3):
            m = ok & (qi == i) & (ti == j)
            cnt[i, j] = int(m.sum()); med[i, j] = float(np.median(r2[m])) if m.any() else np.nan
    for k in range(1000):
        w = rng.choice(ub, size=len(ub), replace=True)
        idx = np.concatenate([np.flatnonzero(blocks == u) for u in w])
        for i in range(5):
            for j in range(3):
                sel = idx[ok[idx] & (qi[idx] == i) & (ti[idx] == j)]
                if sel.size: boot[k, i, j] = np.median(r2[sel])
    lo, hi = np.nanpercentile(boot, [16, 84], axis=0)
    out["labels"][L] = {"property": prop, "full": full, "cross_half": dirs,
                        "binned": {"property_quintile_edges": qe.tolist(), "mismatch_tercile_edges_half0": te.tolist(),
                                   "median_local_r2_half1": med.tolist(), "interval_16_84": [lo.tolist(), hi.tolist()],
                                   "counts": cnt.tolist()}}
json.dump(out, open(R / "astro_view.json", "w"), indent=1)
for L, v in out["labels"].items():
    print(L, {d: (round(x["raw"], 3), round(x["partial_given_own_z_mag"], 3)) for d, x in v["cross_half"].items()})
    print("  medians low/mid/high per quintile:", np.round(np.array(v["binned"]["median_local_r2_half1"]), 3).tolist())
