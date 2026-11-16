"""Read-only: per label, Var(Y) over finite rows (white paper eq. 6) and the in-sample plug-in of eq. 7,
Var(Y) - c^T Sigma^+ c (with noisy Y: the total optimal linear risk R_Bayes + G, in-sample, so optimistic by ~p/n)."""
import argparse, json, numpy as np
from curvyprobes.experiments import split_reliability as sr
from curvyprobes.experiments.curvature_capacity import COLUMN, LABEL_TABLE, PARQUET
out = {}
for L in ("mag_r", "photo_z", "smooth_fraction", "stellar_mass"):
    a = argparse.Namespace(label=L, parquet_path=PARQUET, embedding_column=COLUMN, label_table=LABEL_TABLE, geometry=sr.GEOMETRY_D16)
    inp, _ = sr.load_inputs(a)
    ok = np.isfinite(inp.y); X = inp.X[ok].astype(np.float64); y = inp.y[ok]
    Xc = X - X.mean(0); yc = y - y.mean(); n = len(y)
    S = Xc.T @ Xc / n; c = Xc.T @ yc / n
    plug = float(yc @ yc / n - c @ np.linalg.pinv(S, rcond=1e-12) @ c)
    out[L] = {"n": int(n), "var_y": float(yc @ yc / n), "plugin_eq7": plug}
    print(L, out[L], flush=True)
json.dump(out, open("/path/to/data/EffDim/curvyprobes-floor/out/eq67.json", "w"), indent=1); print("EQ67_DONE")
