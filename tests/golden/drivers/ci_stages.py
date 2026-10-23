"""Golden driver for the float64, numpy-only stages that CI compares against stored goldens (spec 4.2 step 5):
ii_spectrum (12_ii_rank_run: ii_spectra, spectrum_metrics, run_encoder), scaling_at_anchor
(09_physics_normal_scaling_run) and local_quadratics (09_physics_probe_facing_split_run), on fixed seeded arrays.

The case runs single-threaded (OMP/OPENBLAS/MKL = 1, --threads 1 for the runner's own cap) with OpenBLAS pinned to its
Haswell kernels and NumPy to its X86_V3 dispatch, so the stored goldens do not depend on the CI machine's CPU; the
inputs are built from the seeded generator and polynomials only (no libm transcendental), so they do not depend on the C
library either.

Usage: python ci_stages.py STAGE --tree T --out DIR --threads 1     STAGE in ii_spectrum, scaling_at_anchor, local_quadratics
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def _load(runners: Path, name: str, alias: str):
    spec = importlib.util.spec_from_file_location(alias, runners / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sym(rng, *shape):
    A = rng.standard_normal(shape)
    return 0.5 * (A + np.swapaxes(A, -1, -2))


def _geometry(rng, b: int, D: int, d: int):
    J = rng.standard_normal((b, D, d))
    Hess = _sym(rng, b, D, d, d)
    image = rng.standard_normal((b, D))
    return J, Hess, image / np.linalg.norm(image, axis=1, keepdims=True)


def ii_spectrum(runners: Path, out: Path) -> None:
    ii = _load(runners, "12_ii_rank_run.py", "ii_rank_run")
    rng = np.random.default_rng(20261006)
    J, Hess, image = _geometry(rng, 40, 12, 3)
    spec = ii.ii_spectra(J, Hess, image)
    np.savez(out / "ii_spectra.npz", **spec)
    geo = out / "geometry" / "09_probe_facing_geometry_d3_seed0.npz"
    geo.parent.mkdir(parents=True)
    np.savez(geo, J=J.astype(np.float32), Hess=Hess.astype(np.float32), image=image.astype(np.float32))
    res, s_in = ii.run_encoder(geo)
    (out / "run_encoder.json").write_text(json.dumps({**res, "metrics_first": ii.spectrum_metrics(spec["s_insphere"][0])},
                                                     indent=1) + "\n")
    np.savez(out / "run_encoder_s_in.npz", s_in=s_in)


def scaling_at_anchor(runners: Path, out: Path) -> None:
    ns = _load(runners, "09_physics_normal_scaling_run.py", "physics_normal_scaling_run")
    rng = np.random.default_rng(20261007)
    D, d, k = 12, 3, 40
    J = rng.standard_normal((D, d)); g = J.T @ J; ginv = np.linalg.inv(g)
    II = _sym(rng, D, d, d)
    x0 = rng.standard_normal(D); xhat = x0 / np.linalg.norm(x0)
    Xn = x0[None, :] + 0.1 * rng.standard_normal((k, D)); yn = Xn @ rng.standard_normal(D) + 0.05 * rng.standard_normal(k)
    w = rng.standard_normal(D)
    res = ns.scaling_at_anchor(Xn, yn, x0, w, J, g, ginv, II, xhat, np.random.default_rng(5))
    (out / "scaling_at_anchor.json").write_text(json.dumps(res, default=float, indent=1) + "\n")


def local_quadratics(runners: Path, out: Path) -> None:
    pfs = _load(runners, "09_physics_probe_facing_split_run.py", "physics_probe_facing_split_run")
    rng = np.random.default_rng(20261008)
    n, D, d, b, k = 200, 12, 3, 5, 60
    X = rng.standard_normal((n, D))
    x0_idx = np.sort(rng.choice(n, size=b, replace=False))
    neigh = np.stack([np.argsort(np.linalg.norm(X - X[i], axis=1))[:k] for i in x0_idx])
    J, Hess, image = _geometry(rng, b, D, d)
    geo = pfs.geometry_from_arrays(J, Hess, image)
    y1 = X @ rng.standard_normal(D); y2 = X[:, 0] ** 3 - 0.5 * X[:, 0] + X[:, 1] ** 2   # no libm call in the inputs
    y2[rng.random(n) < 0.3] = np.nan
    lq = pfs.local_quadratics(X, x0_idx, neigh, geo, {"lin": y1, "nonlin_nan": y2}, 32)
    arrays = {"u_scale": lq["u_scale"]}
    for t in ("lin", "nonlin_nan"):
        arrays.update({f"hess:{t}": lq["hess"][t], f"r2_lin:{t}": lq["r2_lin"][t], f"r2_quad:{t}": lq["r2_quad"][t]})
    np.savez(out / "local_quadratics.npz", **arrays)


STAGES = {"ii_spectrum": ii_spectrum, "scaling_at_anchor": scaling_at_anchor, "local_quadratics": local_quadratics}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES)); ap.add_argument("--tree", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--threads", type=int, required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    STAGES[a.stage](Path(a.tree) / "curvature-experiment" / "runners", out)
    print(f"CI_STAGE_DONE {a.stage}")


if __name__ == "__main__":
    main()
