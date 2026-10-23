"""Golden driver for the sealed label loader pl.load_label_table, offline: pyarrow.parquet.read_schema / read_table
are replaced by in-memory shards, as curvature-experiment/tests/test_physics_labels.py does (spec 4.2 step 2).

Records: the concatenated frame (shard order), and the messages of the missing-column KeyError, the row-count
ValueError and the empty-read ValueError.

Usage: python sealed_labels.py --tree T --out O.json
"""
import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.tree) / "curvature-experiment"))
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pu_manifold import physics_labels as pl
    pl.LABEL_N_SHARDS = 2
    shards = {0: pa.table({"mag_r_desi": [17.5, -99.0, 18.25], "photo_z": [0.1, float("nan"), 0.3]}),
              1: pa.table({"mag_r_desi": [19.0, 16.75], "photo_z": [0.5, 0.25]})}
    urls = []

    def fake_schema(url):
        urls.append(url)
        return shards[0].schema

    def fake_table(url, columns=None):
        urls.append(url)
        for index, t in shards.items():
            if f"{index:05d}-of-" in url:
                return t.select(columns) if columns else t
        raise AssertionError(url)

    pq.read_schema, pq.read_table = fake_schema, fake_table
    res = {}
    frame = pl.load_label_table(["mag_r_desi", "photo_z"], expected_rows=5)
    res["frame"] = {c: [None if v != v else float(v) for v in frame[c]] for c in frame.columns}
    res["masked_mag_r"] = [None if v != v else float(v) for v in pl.canonical_label(frame, "mag_r", pl.LABEL_COLUMN_MAP, pl.SENTINEL_VALUES)]
    res["urls"] = urls
    for label, call in (("missing_column", lambda: pl.load_label_table(["mag_r_desi", "no_such_column"], expected_rows=5)),
                        ("row_count", lambda: pl.load_label_table(["mag_r_desi"], expected_rows=10))):
        try:
            call()
            res[label] = None
        except (KeyError, ValueError) as e:
            res[label] = f"{type(e).__name__}: {e}"
    shards[0] = shards[0].slice(0, 0); shards[1] = shards[1].slice(0, 0)
    try:
        pl.load_label_table(["mag_r_desi"], expected_rows=5)
        res["empty"] = None
    except ValueError as e:
        res["empty"] = f"ValueError: {e}"
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print("SEALED_LABELS_DONE")


if __name__ == "__main__":
    main()
