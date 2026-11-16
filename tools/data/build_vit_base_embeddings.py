"""Build the ViT-B embedding entry the notebooks read, `physics_embeddings_ecb80982ad81fd93.npz`, in the record store.

Downloads `physics/vit_base_test.parquet` from the Hugging Face dataset `UniverseTBD/pu-embeddings` at the snapshot the
paper used, checks its sha256, and writes the entry with the package's own loader
(`curvyprobes.data.embeddings.load_physics_embeddings`: 86,471 rows of the `vit_base_galaxies` column, each scaled to
unit length). The entry's name is a hash of the loader's settings, so the notebooks find it by that name.

    python tools/data/build_vit_base_embeddings.py [--store DIR]

`--store` defaults to `$EFFDIM_CACHE_DIR`, else `curvature-experiment/.cache/`; point `EFFDIM_CACHE_DIR` at the same
directory when you run the notebooks. Needs network access once (245 MB) and about 3 GB of memory; a few minutes.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

REVISION = "bc081f8a5db4767edcd958653d96efde9137de0b"
FILENAME = "physics/vit_base_test.parquet"
PARQUET_SHA256 = "398f2b31d4a841b08f568f132ade3ba27be9ecb364f02f5a392c3004e19929a6"
STEM = "physics_embeddings_ecb80982ad81fd93"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", type=Path, default=None, help="record store directory (default: EFFDIM_CACHE_DIR)")
    args = ap.parse_args()
    if args.store is not None:
        os.environ["EFFDIM_CACHE_DIR"] = str(args.store.resolve())

    from huggingface_hub import hf_hub_download

    from curvyprobes.config import prereg_labels
    from curvyprobes.data.embeddings import load_physics_embeddings
    from curvyprobes.storage.paths import cache_dir

    store = cache_dir()
    local = Path(hf_hub_download("UniverseTBD/pu-embeddings", FILENAME, repo_type="dataset", revision=REVISION))
    got = sha256(local)
    if got != PARQUET_SHA256:
        raise SystemExit(f"{local}: sha256 {got}, expected {PARQUET_SHA256}")
    print(f"parquet {local} sha256 ok")

    # The loader keys the entry on the canonical hf:// URL; read that URL from the verified local download instead.
    import pyarrow.parquet as pq

    read_table = pq.read_table

    def read_local(path, *a, **k):  # type: ignore[no-untyped-def]
        return read_table(local if path == prereg_labels.PHYSICS_PARQUET_PATH else path, *a, **k)

    pq.read_table = read_local
    try:
        out = load_physics_embeddings(
            prereg_labels.PHYSICS_PARQUET_PATH,
            prereg_labels.PHYSICS_COLUMN,
            prereg_labels.EXPECTED_N_PHYSICS_ROWS,
            True,
            store,
        )
    finally:
        pq.read_table = read_table
    entry = store / f"{STEM}.npz"
    if not entry.exists():
        raise SystemExit(f"expected {entry}; the loader's settings no longer give the paper's entry name")
    print(f"wrote {entry}: X {out['X'].shape}")


if __name__ == "__main__":
    main()
