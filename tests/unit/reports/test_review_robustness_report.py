"""Review robustness: concerns 2-5 on stored geometry: the report writer. Split from curvature-experiment/tests/test_review_robustness.py (P3 step 14)."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from curvyprobes.sweep import aggregate
from curvyprobes.reports import review_robustness as review_robustness_report
from curvyprobes.probes import ridge


def _res(enc, lab, mode, mis):
    part = {aggregate.MISMATCH: {"partial": mis, "p": 0.001}, aggregate.ALIGN: {"partial": 0.2, "p": 0.01}}
    boot = {c: {"lo": mis - 0.1, "hi": mis + 0.1, "excludes_zero": True, "n_ok": 2000, "n_skipped": 0} for c in (aggregate.MISMATCH, aggregate.ALIGN)}
    return {"row": "result", "encoder": enc, "label": lab, "alpha_mode": mode, "alpha": 100.0 if mode == "published" else 3.7,
            "global_oof_r2": 0.6, "partials": {"published_controls": part, "extended_controls": part},
            "bootstrap": {"16": boot, "32": boot, "64": boot}, "thinned": {c: {"partial": 0.1, "p": 0.3, "n_kept": 22} for c in part},
            "heldout": {"median": 0.03, "p05": 0.01, "p95": 0.05, "frac_pos": 1.0, "n_splits": 20},
            "cf": {"S_model": {"help": 0.8, "hurt": 0.9, "t_star": 0.7}, "random_qmatched": {"help": 0.4, "hurt": 0.5}},
            "sign_test": {"n": 15, "help": 0.8, "p_help": 0.01}, "surrogate": {"spearman": 0.95, "median_abs_diff": 0.001, "n": 512}}


def test_report_sections(tmp_path):
    rows = [{"row": "environment", "encoder": "vit_base", "numpy": "2.5.1"}, {"row": "guard", "encoder": "vit_base", "mode": "exact", "passed": True}]
    rows += [_res("vit_base", "mag_r", m, -0.3) for m in ("published", "tuned")] + [_res("vit_base", "mag_r", "tuned", -0.4)]
    p = tmp_path / "r.jsonl"; p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    data = review_robustness_report.load([p])
    assert len(data["rows"]) == 2
    review_robustness_report.write_report(data, tmp_path)
    text = (tmp_path / "REPORT.md").read_text()
    for h in ("## Concern 2", "## Concern 3", "## Concern 4", "## Concern 5", "## Limitation", "guard: exact PASS"):
        assert h in text, h
    assert "-0.400" in text      # the re-run tuned row won


def _res_full(enc, lab, mode, mis, lo, hi, alpha=100.0):
    r = _res(enc, lab, mode, mis)
    r["alpha"] = alpha; r["fold_alphas"] = [0.1] * 5
    r["bootstrap"]["32"][aggregate.MISMATCH].update({"lo": lo, "hi": hi, "excludes_zero": lo > 0 or hi < 0})
    r["cf"]["random_qmatched"]["help"] = 0.07; r["cf"]["S_model"]["t_star"] = 0.61
    return r


def test_report_discloses_alpha_edge_and_dependence_at_alpha_star(tmp_path):
    rows = [{"row": "environment", "encoder": "vit_base", "alpha_grid": list(ridge.ALPHA_GRID)},
            {"row": "guard", "encoder": "vit_base", "mode": "exact", "passed": True, "n_split": 8, "n_cf": 40,
             "max_abs_diff_split": 0.0, "max_abs_diff_cf": 0.0}]
    rows += [_res_full("vit_base", "stellar_mass", "published", -0.04, -0.2, 0.1),
             _res_full("vit_base", "stellar_mass", "tuned", -0.132, -0.274, 0.077, alpha=min(ridge.ALPHA_GRID))]
    p = tmp_path / "r.jsonl"; p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    review_robustness_report.write_report(review_robustness_report.load([p]), tmp_path)
    text = (tmp_path / "REPORT.md").read_text()
    assert "grid edge" in text and "0.1 x5" in text
    assert "(0.001..1e+04): the optimum is then not interior" in text
    assert "p-values are anchor-level permutation p's" in text
    assert "| vit_base | stellar_mass | alpha* | hess_mismatch_emp | -0.132 | [-0.274, +0.077] |" in text
    assert "8 split cells and 40 counterfactual values" in text and "max |diff| 0" in text
    assert "0.07" in text and "0.61" in text                     # random null help and t*
    assert "appendix" in text.lower() and "|local R2(surrogate) - local R2(probe)|" in text
