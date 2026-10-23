"""II rank: in how many independent normal directions does the decoder manifold bend?

Moved from runners/12_ii_rank_run.py (P3 step 10), whose docstring describes the computation and its decision rule;
that file stays as its entry script and keeps the II_RANK thread setting in its __main__ guard. No torch.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from curvyprobes.geometry.ii_spectrum import run_encoder


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", required=True, help="sweep output root holding geometry/<encoder>/")
    p.add_argument("--encoders", required=True)
    p.add_argument("--d", type=int, default=16)
    p.add_argument("--seed-tag", default="seed0")
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=4)
    if prog is not None:  # cli.py: --help and argparse errors name the runner file
        p.prog = prog
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for enc in a.encoders.split(","):
        npz = Path(a.root) / "geometry" / enc / f"09_probe_facing_geometry_d{a.d}_{a.seed_tag}.npz"
        t0 = time.monotonic()
        res, s_in = run_encoder(npz)
        res.update({"encoder": enc, "geometry_npz": str(npz), "numpy": np.__version__, "wall_s": time.monotonic() - t0})
        (out / f"ii_rank_{enc}_d{a.d}.json").write_text(json.dumps(res, indent=1) + "\n")
        np.savez_compressed(out / f"ii_rank_{enc}_d{a.d}_spectra.npz", s_insphere=s_in.astype(np.float32))
        s = res["insphere_p25_p50_p75"]
        r = res["random_reference"]
        print(
            f"{enc}: D {res['D']} m {res['m']} | median erank {s['erank'][1]:.1f} pr {s['pr'][1]:.1f} "
            f"k90 {s['k90'][1]:.0f} k99 {s['k99'][1]:.0f} | random erank {r['erank']:.1f} k99 {r['k99']} | "
            f"radial dev max {res['radial_dev_max']:.1e} | {res['verdict']} ({res['wall_s']:.0f}s)",
            flush=True,
        )
    print("II_RANK_DONE", flush=True)
