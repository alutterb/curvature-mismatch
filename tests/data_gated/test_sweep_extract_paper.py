"""The record readers (curvyprobes.reports.extract) against the camera-ready text: the cross-encoder table and the
intervention shares of Section 5. Reads the committed records (paper/records/ and the alpha* records), or
EFFDIM_RECORDS when it is set."""
import os
from pathlib import Path

import pytest

from _helpers.paths import ROOT  # noqa: E402
from sweep.extract import cf_summary, read_rows, split_cells

REC = Path(os.environ.get("EFFDIM_RECORDS") or ROOT / "paper" / "records")
ALPHA_STAR = ROOT / "curvature-experiment" / "results" / "alpha-star" / "records"
MAIN_TEX = ROOT / "paper" / "latex" / "main.tex"
RUNS = ("vit_base_d16", "vit_base_d20", "dinov3_vitb16_d16", "clip_base_d16", "convnext_base_d16", "vit_large_d16")

needs = pytest.mark.skipif(not (REC / "09_physics_probe_facing_split_clip_base.jsonl").exists(), reason="paper records absent")


@needs
def test_split_cells_match_tab_xenc():
    """CLIP-B's mismatch partials at alpha = 100 are the cells the table prints (with the paper's * mark)."""
    cells = split_cells(read_rows(REC / "09_physics_probe_facing_split_clip_base.jsonl"))
    tex = MAIN_TEX.read_text()
    block = tex[tex.index(r"\label{tab:xenc}") - 6000: tex.index(r"\label{tab:xenc}")]
    for lab in ("mag_r", "photo_z"):
        v = cells[(lab, "hess_mismatch_dec")]
        s = f"${v['partial']:+.2f}" + ("^{*" if v["p"] > 0.05 else "")
        row = next(line for line in block.splitlines() if line.startswith(lab.replace("_", r"\_") + " & mismatch"))
        assert s in row, (lab, s, row)


def _range(values, scale=100):
    return f"{round(min(values) * scale)}--{round(max(values) * scale)}"


@needs
def test_cf_summary_matches_section_5():
    """The intervention shares Section 5 prints: t = 1 beats t = 0, for the decoder's bending and for a random
    direction of the same amplitude, over the six runs and four labels, at alpha = 100 and at alpha*."""
    tex = " ".join(MAIN_TEX.read_text().split())
    for path_of in (lambda run: REC / f"09_physics_normal_scaling_{run}.npz",
                    lambda run: ALPHA_STAR / f"09_physics_normal_scaling_alpha_star_{run}.npz"):
        help_, rand = [], []
        for run in RUNS:
            for v in cf_summary(path_of(run)).values():
                help_.append(v["S_model"]["help"])
                rand.append(v["random_qmatched"]["help"])
        assert len(help_) == 24
        for s in (_range(help_) + r"\%", _range(rand) + r"\%"):
            assert s in tex, s
