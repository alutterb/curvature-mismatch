"""Read-only (Corollary 3 of the white paper): rank of A_x : N_x -> Sym^2, n -> <n, II_x>, at the 512 sealed anchors,
from the singular values of the full II (and the in-sphere II) in the orthonormal tangent frame."""
import json, numpy as np
from curvyprobes.geometry.local_fit import ii_frames
z = np.load("/path/to/data/effdim/probe-facing-out/probe-facing/09_probe_facing_geometry_d16.npz")
out = {}
for radial in (False, True):
    s = ii_frames(z["J"], z["Hess"], z["image"], radial=radial, traceless=False)["s"]
    rel = s / s[:, :1]
    rank = (rel > 1e-8).sum(axis=1)
    out["in_sphere" if radial else "full"] = {"m": int(s.shape[1]), "rank_min": int(rank.min()), "rank_median": float(np.median(rank)),
        "rank_max": int(rank.max()), "smallest_over_largest_sv_p05_p50_p95": [float(v) for v in np.percentile(rel[:, -1], [5, 50, 95])]}
json.dump(out, open("/path/to/data/EffDim/curvyprobes-floor/out/ii_rank_check.json", "w"), indent=1)
print(json.dumps(out)); print("RANK_DONE")
