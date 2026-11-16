"""The owner's test of the local-probe stage (PREREGISTRATION.md, section 7), from the committed per-anchor records:
for each label, the shadow at each neighbourhood against the optimal probe's local R^2, and where the refits gain,
read against the label's eight linear twins. Writes records/local_probes_owner_test_vit_base_d16.jsonl: one row per
label with every association, then the four marks H1 to H4. No label value is read; only per-anchor statistics.

    python curvature-experiment/results/local-probes/owner_test.py [records directory]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from curvyprobes.config import prereg_stats
from curvyprobes.experiments.local_probes_hypothesis import hypothesis_marks, owner_rows, summarise, views_of
from curvyprobes.storage.records import sha256_file


HERE = Path(__file__).resolve().parent


def main(records: Path) -> Path:
    base = records / "local_probes_vit_base_d16"
    rows = [json.loads(line) for line in base.with_suffix(".jsonl").read_text().splitlines()]
    env = rows[0]
    arrays = dict(np.load(base.with_suffix(".npz")))
    W = arrays["boot_counts"].astype(np.float64)
    views = views_of(next(r for r in rows if r["row"] == "label")["views"])
    n_twins, n_splits = env["constants"]["local"]["r1"]["n_twins"], env["constants"]["local"]["r1"]["n_splits"]
    out = base.parent / "local_probes_owner_test_vit_base_d16.jsonl"
    lines = [
        {
            "row": "environment",
            "source": {"path": base.with_suffix(".npz").name, "sha256": sha256_file(base.with_suffix(".npz"))},
            "n_permutations": prereg_stats.N_PERMUTATIONS,
            "permutation_seed": prereg_stats.PERMUTATION_SEED,
            "views": views,
        }
    ]
    for name in env["labels"]:
        t0 = time.monotonic()
        per = owner_rows(arrays, name, W, views, n_twins, n_splits, prereg_stats.N_PERMUTATIONS)
        summary = summarise(per, n_twins)
        lines.append({"row": "label", "label": name, "associations": summary, "wall_s": time.monotonic() - t0})
        lines.extend({"stage": "owner_test", **m} for m in hypothesis_marks(name, summary))
        print(f"{name}: {[(m['id'], m['result']) for m in lines[-4:]]}", flush=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in lines))
    return out


if __name__ == "__main__":
    print(main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "records"))
