"""Golden driver for record keys that appear only on some branches (spec 4.2 step 2, conditional keys), with each
runner's own row writer:
  fx.partial_row on a mostly-NaN column ("reason", "undefined", p_display "undefined") and on a full column;
  ns.summarise when the decoder cross term is never positive (the None branches) and for a random variant;
  adj._fidelity_axes for a constant, a zero and a varying analytic field (constant_truth, not applicable).
The ppf.partial_row branch is reached on real data by the chain_galaxy step mostly_nan.

Usage: python conditional_keys.py --tree T --out DIR
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np


def _load(runners: Path, name: str, alias: str):
    spec = importlib.util.spec_from_file_location(alias, runners / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runners = Path(a.tree) / "curvature-experiment" / "runners"
    fx = _load(runners, "09_fixture_probe_decodability_run.py", "fixture_probe_decodability_run")
    ns = _load(runners, "09_physics_normal_scaling_run.py", "physics_normal_scaling_run")
    adj = fx.adj
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261006)
    x = rng.standard_normal(64); r2 = rng.standard_normal(64); Z = rng.standard_normal((64, 3))
    x_nan = x.copy(); x_nan[2:] = np.nan
    fx._append({"case": "fx_partial_mostly_nan", **fx.partial_row(x_nan, r2, Z, 20)}, out / "fx_rows.jsonl")
    fx._append({"case": "fx_partial_full", **fx.partial_row(x, r2, Z, 20)}, out / "fx_rows.jsonl")
    v = {"t_star": rng.standard_normal(64), "dR2": rng.standard_normal(64), "eq": rng.standard_normal(64),
         "qq": np.abs(rng.standard_normal(64)), "r2_curve": rng.standard_normal((64, len(ns.T_GRID)))}
    cross_neg = -np.abs(rng.standard_normal(64)); t_dec = rng.standard_normal(64); log_r = rng.standard_normal(64)
    for name in ("S", "random_matched"):
        ns.ppf._append({"case": f"ns_summarise_{name}_dec_never_positive", **ns.summarise(name, v, cross_neg, t_dec, log_r)},
                       out / "ns_rows.jsonl")
    H_var = rng.standard_normal((32, 6)); H_est = H_var + 0.1 * rng.standard_normal((32, 6))
    H_const = H_var / np.linalg.norm(H_var, axis=1, keepdims=True)
    for name, H_true in (("varying", H_var), ("constant", H_const), ("zero", np.zeros((32, 6)))):
        adj._append({"case": f"adj_fidelity_{name}", **adj._fidelity_axes(H_est, H_true)}, out / "adj_rows.jsonl")
    print("CONDITIONAL_KEYS_DONE")


if __name__ == "__main__":
    main()
