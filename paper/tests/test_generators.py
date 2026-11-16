"""appendix_gen.py and hess_floor_table_gen.py regenerate main.tex byte-for-byte from the records (paper/records/, or
EFFDIM_CACHE_DIR, the alpha* records, records.ALPHA_STAR, and the hess-denoise records)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PAPER = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("EFFDIM_CACHE_DIR") or PAPER / "records")
ALPHA_STAR = Path(os.environ.get("ALPHA_STAR_DIR") or PAPER.parent / "curvature-experiment" / "results" / "alpha-star" / "records")
needs_records = pytest.mark.skipif(not (CACHE / "09_physics_probe_facing_split.jsonl").exists(),
                                   reason="record cache not available")


@needs_records
def test_appendix_gen_reproduces_main_tex(tmp_path):
    sandbox = tmp_path / "paper"
    shutil.copytree(PAPER / "generate", sandbox / "generate")
    shutil.copytree(PAPER / "latex", sandbox / "latex")
    shutil.copy(PAPER / "records.py", sandbox / "records.py")
    env = dict(os.environ, EFFDIM_CACHE_DIR=str(CACHE), ALPHA_STAR_DIR=str(ALPHA_STAR))
    subprocess.run([sys.executable, str(sandbox / "generate" / "appendix_gen.py")], check=True, env=env, cwd=tmp_path)
    assert (sandbox / "latex" / "main.tex").read_bytes() == (PAPER / "latex" / "main.tex").read_bytes()


HESS_DENOISE = Path(os.environ.get("HESS_DENOISE_DIR")
                    or PAPER.parent / "curvature-experiment" / "results" / "hess-denoise" / "records")


@needs_records
@pytest.mark.skipif(not (HESS_DENOISE / "09_physics_probe_facing_split_denoise_alpha100_vit_base.jsonl").exists(),
                    reason="hess-denoise records not available")
def test_hess_floor_table_gen_reproduces_main_tex(tmp_path):
    sandbox = tmp_path / "paper"
    shutil.copytree(PAPER / "generate", sandbox / "generate")
    shutil.copytree(PAPER / "latex", sandbox / "latex")
    shutil.copy(PAPER / "records.py", sandbox / "records.py")
    # the split-cosine row reads the cross-fit rows of the paper's records and of the alpha* records
    env = dict(os.environ, HESS_DENOISE_DIR=str(HESS_DENOISE), EFFDIM_CACHE_DIR=str(CACHE), ALPHA_STAR_DIR=str(ALPHA_STAR))
    subprocess.run([sys.executable, str(sandbox / "generate" / "hess_floor_table_gen.py")], check=True, env=env, cwd=tmp_path)
    assert (sandbox / "latex" / "main.tex").read_bytes() == (PAPER / "latex" / "main.tex").read_bytes()
