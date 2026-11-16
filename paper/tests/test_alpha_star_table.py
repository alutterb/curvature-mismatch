"""alpha_star_table_gen.py builds the alpha* comparison table from the records: alpha = 100 from the paper's records,
alpha* from the alpha-star records once they exist, "--" before."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

PAPER = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("EFFDIM_CACHE_DIR") or PAPER / "records")
_spec = importlib.util.spec_from_file_location("alpha_star_table_gen", PAPER / "generate" / "alpha_star_table_gen.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _split_row(lab, d, r2, dec, align):
    col = lambda v: {"multiscale": {"partial": v[0], "p": v[1]}}  # noqa: E731
    return {"row": "result", "label": lab, "d": d, "global_oof_r2": r2,
            "columns": {gen.DEC: col(dec), gen.ALIGN: col(align)}}


def _cf(path, lab, eq, qq):
    np.savez(path, **{f"{lab}:S_model:eq": np.asarray(eq, float), f"{lab}:S_model:qq": np.asarray(qq, float)})


@pytest.fixture
def dirs(tmp_path):
    rec, star = tmp_path / "records", tmp_path / "star"
    rec.mkdir()
    star.mkdir()
    _write(rec / "09_physics_probe_facing_split.jsonl",
           [{"row": "environment"}, _split_row("stellar_mass", 16, 0.48, (0.001, 0.9), (0.01, 0.8))])
    _cf(rec / "09_physics_normal_scaling_vit_base_d16.npz", "stellar_mass", [2.0, 3.0, np.nan], [1.0, 1.0, 1.0])
    _write(star / "12_alpha_select_vit_base.jsonl",
           [{"row": "environment"}, {"row": "result", "label": "stellar_mass", "alpha_star": 0.316, "oof_r2": 0.639,
                                     "at_grid_edge": False}])
    return rec, star


def test_before_the_alpha_star_runs_only_selection_and_alpha_100_cells_fill(dirs):
    rec, star = dirs
    c = next(c for c in gen.cells(rec, star) if c["run"] == "ViT-B, d=16" and c["label"] == "stellar_mass")
    assert c["alpha_star"] == 0.316 and c["r2_100"] == 0.48 and c["r2_star"] == 0.639  # R^2 from the selection
    assert c["dec_100"] == {"partial": 0.001, "sig": False, "ci": None} and c["dec_star"] is None
    assert c["t_100"] == 2.5 and c["t_star"] is None
    line = next(ln for ln in gen.markdown([c]) if "stellar_mass" in ln)
    assert line == "| ViT-B, d=16 | stellar_mass | 0.316 | 0.480 → 0.639 | +0.00 → -- | +0.01 → -- | 2.50 → -- | -- → -- |"


def test_alpha_star_records_fill_every_cell_with_both_marks(dirs):
    rec, star = dirs
    _write(star / "09_physics_probe_facing_split_alpha_star_vit_base.jsonl",
           [{"row": "environment"}, _split_row("stellar_mass", 16, 0.641, (-0.12, 0.01), (0.15, 0.001))])
    boot = lambda dec, al: {"32": {gen.DEC: {"excludes_zero": dec}, gen.ALIGN: {"excludes_zero": al}}}  # noqa: E731
    _write(star / "11_review_robustness_alpha_star_vit_base.jsonl",
           [{"row": "environment"},
            {"row": "result", "label": "stellar_mass", "alpha_mode": "published", "bootstrap": boot(False, False)},
            {"row": "result", "label": "stellar_mass", "alpha_mode": "alpha_star", "bootstrap": boot(False, True)}])
    _cf(star / "09_physics_normal_scaling_alpha_star_vit_base_d16.npz", "stellar_mass", [1.0, 1.2], [1.0, 1.0])
    c = next(c for c in gen.cells(rec, star) if c["run"] == "ViT-B, d=16" and c["label"] == "stellar_mass")
    assert c["r2_star"] == 0.641  # the geometry run's R^2 replaces the selection's
    assert c["dec_star"] == {"partial": -0.12, "sig": True, "ci": False}
    assert c["align_star"] == {"partial": 0.15, "sig": True, "ci": True}
    assert c["dec_100"]["ci"] is False and c["t_star"] == pytest.approx(1.1)
    md = next(ln for ln in gen.markdown([c]) if "stellar_mass" in ln)
    assert "+0.00 → -0.12*" in md and "+0.01 → +0.15*†" in md


def test_grid_edge_is_shown(dirs):
    rec, star = dirs
    _write(star / "12_alpha_select_vit_base.jsonl",
           [{"row": "result", "label": "stellar_mass", "alpha_star": 1e-6, "oof_r2": 0.6, "at_grid_edge": True}])
    c = next(c for c in gen.cells(rec, star) if c["label"] == "stellar_mass")
    assert "1e-06 (edge)" in gen.markdown([c])[2]


@pytest.mark.skipif(not (CACHE / "09_physics_probe_facing_split.jsonl").exists(), reason="record cache not available")
def test_alpha_100_column_is_the_paper_s(tmp_path):
    cs = {(c["run"], c["label"]): c for c in gen.cells(CACHE, tmp_path)}
    assert len(cs) == 24 and all(c["r2_100"] is not None and c["dec_star"] is None for c in cs.values())
    assert round(cs[("ViT-B, d=16", "mag_r")]["dec_100"]["partial"], 2) == -0.30   # main.tex: mismatch -0.30 to -0.39
    assert round(cs[("ViT-B, d=16", "photo_z")]["dec_100"]["partial"], 2) == -0.39


def _d16_cell(lab, partial, ci):
    v = {"partial": partial, "sig": True, "ci": ci}
    return {"run": "X, d=16", "label": lab, "dec_star": v}


def test_claim_bar_counts_negative_mismatch_with_interval_excluding_zero():
    cs = [_d16_cell("mag_r", -0.3, True)] * 3 + [_d16_cell("mag_r", -0.3, False), _d16_cell("mag_r", +0.2, True)]
    cs += [_d16_cell("stellar_mass", -0.1, True)] * 2 + [_d16_cell("stellar_mass", 0.0, False)] * 3
    cs += [_d16_cell("photo_z", -0.4, True)] * 4 + [{"run": "X, d=16", "label": "photo_z", "dec_star": None}]
    cs += [{"run": "X, d=20", "label": "mag_r", "dec_star": {"partial": -0.5, "sig": True, "ci": True}}]  # d=20 ignored
    bar = gen.claim_bar(cs, "dec_star")
    assert bar["mag_r"] == {"count": 3, "of": 5, "known": 5, "holds": True}  # a positive partial does not count
    assert bar["stellar_mass"]["holds"] is False and bar["stellar_mass"]["count"] == 2
    assert bar["photo_z"]["holds"] is None and bar["photo_z"]["known"] == 4  # one encoder not run yet: pending


def test_surrogate_fidelity_is_reported(dirs):
    rec, star = dirs
    surr = {"spearman": 0.81, "median_abs_diff": 0.042, "n": 500}
    _write(star / "11_review_robustness_alpha_star_vit_base.jsonl",
           [{"row": "result", "label": "stellar_mass", "alpha_mode": "alpha_star", "surrogate": surr,
             "bootstrap": {"32": {}}}])
    c = next(c for c in gen.cells(rec, star) if c["run"] == "ViT-B, d=16" and c["label"] == "stellar_mass")
    assert c["surr_star"] == surr and c["surr_100"] is None
    assert gen.markdown([c])[2].endswith("| -- → +0.81 / 0.042 |")
