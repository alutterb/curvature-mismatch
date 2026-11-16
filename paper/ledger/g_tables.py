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

from _lib import ALPHA_STAR, CE, PAPER, RECORDS, jsonl, rng
from common import sig

BLOCKS = {"xenc": ("appendix_gen.py", "APPENDIX"), "floor": ("hess_floor_table_gen.py", "HESSFLOOR")}


def block(text, name):
    lines = text.splitlines(keepends=True)
    a = next(i for i, s in enumerate(lines) if s.startswith(f"% BEGIN {name} AUTOGEN"))
    b = next(i for i, s in enumerate(lines) if s.startswith(f"% END {name} AUTOGEN"))
    return "".join(lines[a:b + 1])


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def regenerate(script):
    """main.tex as the generator writes it from the records, in a scratch copy of paper/."""
    with tempfile.TemporaryDirectory() as tmp:
        box = Path(tmp) / "paper"
        shutil.copytree(PAPER / "generate", box / "generate")
        shutil.copytree(PAPER / "latex", box / "latex", ignore=shutil.ignore_patterns("*.pdf", "*.log", "*.aux"))
        shutil.copy(PAPER / "records.py", box / "records.py")
        env = dict(os.environ, EFFDIM_CACHE_DIR=str(RECORDS), ALPHA_STAR_DIR=str(ALPHA_STAR),
                   HESS_DENOISE_DIR=str(CE / "hess-denoise" / "records"))
        subprocess.run([sys.executable, str(box / "generate" / script)], check=True, env=env, cwd=tmp,
                       stdout=subprocess.DEVNULL)
        return (box / "latex" / "main.tex").read_text()


def values():
    out = []
    for key, (script, name) in BLOCKS.items():
        out.append((f"tab.{key}", f"sha256 {digest(block(regenerate(script), name))} of the regenerated block"))
    a1 = [r for r in jsonl(RECORDS / "09_physics_probe_facing_split_alpha1.jsonl")
          if r.get("row") == "result" and r["label"] in ("mag_r", "photo_z")]
    a100 = [r for r in jsonl(RECORDS / "09_physics_probe_facing_split.jsonl")
            if r.get("row") == "result" and r["label"] in ("mag_r", "photo_z")]
    ms = lambda r, c: r["columns"][c]["multiscale"]  # noqa: E731
    env = next(r for r in jsonl(RECORDS / "09_physics_probe_facing_split_alpha1.jsonl") if r.get("row") == "environment")
    out += [("weak.alpha", f"alpha = {env['alpha']:g}"),
            ("weak.r2.100", rng(r["global_oof_r2"] for r in a100)), ("weak.r2.1", rng(r["global_oof_r2"] for r in a1)),
            ("weak.mismatch", rng(ms(r, "hess_mismatch_dec")["partial"] for r in a1)),
            ("weak.alignment", rng(ms(r, "align_cos_tan")["partial"] for r in a1)),
            ("weak.significant", f"{sum(sig(ms(r, c)) for r in a1 for c in ('hess_mismatch_dec', 'align_cos_tan'))}"
                                 f" of {2 * len(a1)} partials significant (common.sig)")]
    out.append(("tab.sphere", _sphere()))
    return out


def _sphere():
    """Per label, the encoders whose sphere-term partial (pf_rad, multi-scale) is significant at each penalty."""
    from common import ENCODERS, LABELS, sig, split_path

    out = []
    for lab in LABELS:
        n = {}
        for star in (False, True):
            rs = [r for _, stem in ENCODERS for r in jsonl(split_path(stem, star))
                  if r.get("row") == "result" and r.get("label") == lab and r.get("d") == 16]
            n[star] = (sum(sig(r["columns"]["pf_rad"]["multiscale"]) for r in rs), len(rs))
        out.append(f"{lab} {n[False][0]} of {n[False][1]} at alpha = 100, {n[True][0]} of {n[True][1]} at alpha*")
    return "; ".join(out)


def main_tex_digest(name):
    return digest(block((PAPER / "latex" / "main.tex").read_text(), name))
