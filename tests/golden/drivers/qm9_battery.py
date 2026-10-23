"""Golden driver: the molecule battery as the job builder writes it (spec 4.2 step 2, "the sweep and QM9 fixtures"),
on CPU, as curvature-experiment/tests/test_qm9_e2e.py runs it: a toy 4,000-row table and 64-wide embeddings, a toy
manifest and d file, sweep.jobs.build_jobs(threads=2, d_file=...), the argv rewritten for CPU (device cpu, fewer
permutations, the robust guard in refit mode, rr TOLERANCE 0.02), then main_xfit, cf, thin and robust in order.

Usage: python qm9_battery.py --tree T --out DIR      (the jobs run with this interpreter, from T/curvature-experiment)
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

LABS = ("gap", "mu", "alpha", "cv")
N, D = 4000, 64


def toy(out: Path):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml
    rng = np.random.default_rng(0)
    z = rng.standard_normal((N, 4))
    X = np.tanh(z @ rng.standard_normal((4, D))) + 0.05 * rng.standard_normal((N, D))
    table = pd.DataFrame({"qm9_index": np.arange(1, N + 1), "gap": z[:, 0] + 0.3 * z[:, 1] ** 2,
                          "mu": np.sin(z[:, 1]) + 0.1 * rng.standard_normal(N), "alpha": z[:, 2] * z[:, 3],
                          "cv": z[:, 0] - z[:, 3] ** 2})
    lt = out / "toy_molecules.parquet"
    table.to_parquet(lt, index=False)
    emb = out / "root" / "hf" / "molecules" / "toy.parquet"
    emb.parent.mkdir(parents=True)
    col = pa.ListArray.from_arrays(pa.array(np.arange(0, N * D + 1, D, dtype=np.int32)), pa.array(X.astype(np.float32).ravel()))
    pq.write_table(pa.table({"toy_molecules": col}), emb)
    src = {"repo": "toy", "snapshot": "toy", "n_rows": N, "label_table": str(lt),
           "label_table_sha256": hashlib.sha256(lt.read_bytes()).hexdigest(), "labels": list(LABS),
           "label_map": "identity", "expected_rows": N,
           "encoders": [{"name": "toy", "family": "Toy", "dim": D, "params": 1, "params_source": "test", "in_paper": False,
                         "parquet_file": "molecules/toy.parquet", "column": "toy_molecules"}]}
    mp = out / "toy.yaml"
    mp.write_text(yaml.safe_dump(src, sort_keys=False))
    dp = out / "toy_d.json"
    dp.write_text(json.dumps({"toy": {"d_ID": 4, "d_run": 4, "estimates": {k: 4.0 for k in ("mle", "two_nn", "tle", "mind_mlk")}}}))
    return mp, dp


def cpu_argv(argv, suffix):
    a = list(argv)
    if "--device" in a:
        a[a.index("--device") + 1] = "cpu"
    if suffix == "main_xfit":
        a += ["--n-permutations", "50"]
    if suffix == "robust":
        a[a.index("--guard") + 1] = "refit"
        a += ["--n-perm", "50", "--n-boot", "20"]
    return a


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ce = Path(a.tree) / "curvature-experiment"
    sys.path.insert(0, str(ce))
    from sweep.jobs import Layout, build_jobs
    from sweep.manifest import load_manifest
    out = Path(a.out)
    out.mkdir(parents=True)
    mp, dp = toy(out)
    lay = Layout(out / "root")
    # the stored golden pins the script-form argv; trees with the entry parameter (P3 step 11 on) are asked for it
    kw = {"entry": "script"} if (Path(a.tree) / "src" / "curvyprobes").is_dir() else {}
    jobs = {j.suffix: j for j in build_jobs(load_manifest(mp), lay, sys.executable, ce / "runners", threads=2, d_file=dp, **kw)}
    (out / "jobs.json").write_text(json.dumps({s: list(j.argv[1:]) for s, j in jobs.items()}, indent=1) + "\n")
    for s in ("main_xfit", "cf", "thin", "robust"):
        for o in jobs[s].outputs:
            Path(o).parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(cpu_argv(jobs[s].argv, s), capture_output=True, text=True, cwd=str(ce))
        if r.returncode != 0:
            raise SystemExit(f"{s} exited {r.returncode}:\n{r.stderr[-2000:]}")
        print(f"QM9_BATTERY_JOB {s} ok", flush=True)
    print("QM9_BATTERY_DONE")


if __name__ == "__main__":
    main()
