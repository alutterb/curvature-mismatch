"""test_sweep_aggregate.py: the committed results regenerate from the record store (CURVYPROBES_REQUIRE_DATA). Split from curvature-experiment/tests/test_sweep_aggregate.py (P3 step 14)."""
from _helpers.paths import CE, ROOT  # noqa: E402  (P3 step 14)
import json
from pathlib import Path
import numpy as np
from sweep.aggregate import aggregate
from sweep.extract import LABELS
from sweep.manifest import load_manifest
from sweep.aggregate import compare_cell
import filecmp
import os
import pytest
import hashlib
from sweep.aggregate import aggregate_molecules, read_timing
from _helpers.qm9 import MOL_LABELS, MOL_MANIFEST, write_d_file


SC = CE / ".cache" / "scaling"


RES = CE / "results" / "scaling"


TEN = ["vit_base", "clip_base", "convnext_base", "vit_large", "dinov3_vits16", "dinov3_vits16plus",
       "dinov3_vitb16", "dinov3_vitl16", "dinov3_vith16plus", "dinov3_vit7b16"]


PUB = Path(os.environ.get("EFFDIM_CACHE_DIR") or ROOT / "notebooks" / ".cache")


@pytest.mark.skipif(not (SC / "records").exists(), reason="scaling records absent")
def test_committed_results_regenerate(tmp_path):
    aggregate(load_manifest(), SC / "records", SC / "arrays", tmp_path, encoders=TEN, published_dir=PUB)
    for f in sorted(p.name for p in RES.iterdir() if p.suffix in (".tex", ".md")):
        assert filecmp.cmp(RES / f, tmp_path / f, shallow=False), f


QC = CE / ".cache" / "qm9"


QRES = CE / "results" / "qm9"


QDATA = CE / "data" / "qm9"


def first_sum_mismatch(sums: Path, roots):
    """The first SHA256SUMS path whose file (the first root holding it) is missing or has another sha256; None if all match."""
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        want, rel = line.split(maxsplit=1)
        rel = rel.lstrip("*")
        f = next((Path(r) / rel for r in roots if (Path(r) / rel).exists()), None)
        if f is None or hashlib.sha256(f.read_bytes()).hexdigest() != want:
            return rel
    return None


@pytest.mark.skipif(not (QC / "records").exists(), reason="qm9 records absent")
def test_qm9_results_regenerate(tmp_path):
    bad = first_sum_mismatch(QRES / "SHA256SUMS", (QC, QRES))
    assert bad is None, f"input differs from results/qm9/SHA256SUMS: {bad}"
    aggregate_molecules(load_manifest(MOL_MANIFEST), QC / "records", QC / "arrays", tmp_path, QDATA / "molecules_d.json",
                        timing_dir=QC / "timing", id_synthetic=QDATA / "id_synthetic.json",
                        duplicates=QDATA / "embedding_duplicates.json")
    assert filecmp.cmp(QRES / "QM9_REPORT.md", tmp_path / "QM9_REPORT.md", shallow=False)
