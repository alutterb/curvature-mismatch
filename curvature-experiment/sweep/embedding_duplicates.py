"""Exact duplicate rows in each molecule encoder's embeddings (pod CPU, after embed); moved to curvyprobes.qm9.intrinsic_dim (P3 step 11), whose duplicates command this is.

`python -m sweep.embedding_duplicates` runs curvyprobes.qm9.intrinsic_dim.duplicates_main.
"""
from curvyprobes.qm9.intrinsic_dim import duplicate_counts, load_embeddings  # noqa: F401
from curvyprobes.qm9.intrinsic_dim import duplicates_main as main
from curvyprobes.storage.records import sha256_file as _sha256_file  # noqa: F401
from curvyprobes.sweep.manifest import MOLECULES_PATH, Layout, load_manifest  # noqa: F401

if __name__ == "__main__":
    main()
