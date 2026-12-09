"""Appendix A and B: the two tables spliced into main.tex by generators, and the weak-ridge paragraph.

Tables tab:xenc (paper/generate/appendix_gen.py, the APPENDIX AUTOGEN block) and tab:floor
(paper/generate/hess_floor_table_gen.py, the HESSFLOOR AUTOGEN block) are regenerated from the records in a scratch
copy of paper/; the value is the sha256 of the regenerated block, which must equal the block in main.tex. Weak ridge:
09_physics_probe_facing_split_alpha1.jsonl (alpha = 1) against the alpha = 100 split record, ViT-B, magnitude and
redshift, d = 16 and 20, multi-scale partials.

"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from _lib import ALPHA_STAR, CE, ENCS, LABELS, PAPER, RECORDS, common, env, of_kind, rng


BLOCKS = {"xenc": ("appendix_gen.py", "APPENDIX"), "floor": ("hess_floor_table_gen.py", "HESSFLOOR")}
DEC, ALIGN = "hess_mismatch_dec", "align_cos_tan"


def ms(r, c):
    """The multiscale statistics of column c of a table row."""
    return r["columns"][c]["multiscale"]


def digest(text, name):
    """The first 16 hex digits of the sha256 of the AUTOGEN block name in text, BEGIN and END lines included."""
    lines = text.splitlines(keepends=True)
    first, last = (next(i for i, line in enumerate(lines) if line.startswith(f"% {end} {name} AUTOGEN"))
                   for end in ("BEGIN", "END"))
    return hashlib.sha256("".join(lines[first:last + 1]).encode()).hexdigest()[:16]


def regenerate(script):
    with tempfile.TemporaryDirectory() as tmp:
        paper = Path(tmp) / "paper"
        shutil.copytree(PAPER / "generate", paper / "generate")
        shutil.copytree(PAPER / "latex", paper / "latex", ignore=shutil.ignore_patterns("*.pdf", "*.log", "*.aux"))
        shutil.copy(PAPER / "records.py", paper / "records.py")
        environ = dict(os.environ, EFFDIM_CACHE_DIR=str(RECORDS), ALPHA_STAR_DIR=str(ALPHA_STAR),
                       HESS_DENOISE_DIR=str(CE / "hess-denoise" / "records"))
        subprocess.run([sys.executable, str(paper / "generate" / script)], check=True, cwd=tmp, stdout=subprocess.DEVNULL,
                       env=environ)
        return (paper / "latex" / "main.tex").read_text()


def main_tex_digest(name):
    return digest((PAPER / "latex" / "main.tex").read_text(), name)


def values():
    alpha1 = RECORDS / "09_physics_probe_facing_split_alpha1.jsonl"
    a1 = [r for r in of_kind(alpha1, "result") if r["label"] in ("mag_r", "photo_z")]
    a100 = [r for r in of_kind(RECORDS / "09_physics_probe_facing_split.jsonl", "result")
            if r["label"] in ("mag_r", "photo_z")]
    significant = sum(common.sig(ms(r, c)) for r in a1 for c in (DEC, ALIGN))
    sphere = []
    for lab in LABELS:
        counts = []  # at alpha = 100, at alpha*
        for star in (False, True):
            rows = [r for enc in ENCS for (d, label), r in common.by_d_label(common.split_path(enc, star)).items()
                    if d == 16 and label == lab]
            counts.append(f"{sum(common.sig(ms(r, 'pf_rad')) for r in rows)} of {len(rows)}")
        sphere.append(f"{lab} {counts[0]} at alpha = 100, {counts[1]} at alpha*")
    return [(f"tab.{key}", f"sha256 {digest(regenerate(script), name)} of the regenerated block")
            for key, (script, name) in BLOCKS.items()] + [
        ("weak.alpha", f"alpha = {env(alpha1)['alpha']:g}"),
        ("weak.r2.100", rng(r["global_oof_r2"] for r in a100)),
        ("weak.r2.1", rng(r["global_oof_r2"] for r in a1)),
        ("weak.mismatch", rng(ms(r, DEC)["partial"] for r in a1)),
        ("weak.alignment", rng(ms(r, ALIGN)["partial"] for r in a1)),
        ("weak.significant", f"{significant} of {2 * len(a1)} partials significant (common.sig)"),
        ("tab.sphere", "; ".join(sphere)),
    ]
