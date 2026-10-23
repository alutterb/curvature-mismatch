"""Tensor fidelity: full probe-facing tensors vs exact truth on the in-sphere fixture: the report writer. Split from curvature-experiment/tests/test_tensor_fidelity.py (P3 step 14)."""
import importlib.util
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
import json
from curvyprobes.config import tensor_fidelity as tensor_fidelity_config
from curvyprobes.reports import tensor_fidelity as tensor_fidelity_report


def _row(n, noise, seed, label, cos, rho, mode="small"):
    r = {"experiment": "tensor-fidelity", "row": "result", "mode": mode, "n": n, "noise_frac": noise, "seed": seed,
         "label": label, "rho_mismatch": rho, "rho_align": rho, "var_explained": 0.99}
    for t in tensor_fidelity_config.TENSORS:
        r.update({f"cos_{t}_p50": cos, f"cos_{t}_p25": cos, f"relerr_{t}_p50": 0.1, f"n_valid_{t}": 64})
    return r


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


LABELS = ["lin", "nonlin", "lam0", "lam0.5", "lam1", "lam2"]


def test_report_dedupes_reruns(tmp_path):
    p = tmp_path / "r.jsonl"
    _write(p, [{"row": "environment"}, _row(4000, 0.0, 0, "lin", 0.1, 0.1), _row(4000, 0.0, 0, "lin", 0.9, 0.9)])
    rows = tensor_fidelity_report.load_rows([p])
    assert len(rows) == 1 and rows[0]["cos_pf_full_p50"] == 0.9


def test_pass_lines_use_largest_n_and_skip_lam0_rho(tmp_path):
    rows = [_row(4000, 0.0, s, lab, 0.1, 0.1) for s in range(3) for lab in LABELS]            # small n fails
    rows += [_row(64000, 0.0, s, lab, 0.9, (0.0 if lab == "lam0" else 0.8)) for s in range(3) for lab in LABELS]
    rows += [_row(64000, 0.5, s, lab, 0.1, 0.1) for s in range(3) for lab in LABELS]           # noisy ignored
    pl = tensor_fidelity_report.pass_lines(rows)
    assert pl["n"] == 64000 and pl["pass"] is True
    assert pl["per_label"]["lam0"]["rho"] is None


def test_pass_lines_fail(tmp_path):
    rows = [_row(64000, 0.0, s, lab, 0.9, 0.5) for s in range(3) for lab in LABELS]
    assert tensor_fidelity_report.pass_lines(rows)["pass"] is False


def test_write_report(tmp_path):
    rows = [_row(n, nz, s, lab, 0.9, 0.8) for n in (4000, 16000) for nz in (0.0, 0.25) for s in range(2) for lab in LABELS]
    rows += [_row(86471, nz, 0, lab, 0.85, 0.75, mode="full") for nz in (0.0, 0.25) for lab in LABELS]
    tensor_fidelity_report.write_report(rows, tmp_path)
    text = (tmp_path / "REPORT.md").read_text()
    assert text.startswith("# Tensor fidelity") and "PASS" in text and "## Paper scale" in text
    assert (tmp_path / "fig_tensor_fidelity.png").stat().st_size > 0


def _row_t(n, noise, seed, label, cos, mode="small", **over):
    r = _row(n, noise, seed, label, cos, 0.8, mode=mode)
    r.update(over)
    return r


def test_report_headlines_pf_tan_beside_the_preregistered_line(tmp_path):
    """pf_full is dominated by the sphere's radial term, so pf_tan is reported as a co-headline."""
    rows = [_row_t(64000, 0.0, s, lab, 0.99, cos_pf_tan_p50=0.5) for s in range(3) for lab in LABELS]
    pl = tensor_fidelity_report.pass_lines(rows)
    assert pl["pass"] is True and pl["pass_tan"] is False
    assert pl["per_label"]["lin"]["cos_tan"] == 0.5
    tensor_fidelity_report.write_report(rows, tmp_path)
    text = (tmp_path / "REPORT.md").read_text()
    assert "**Pre-registered (pf_full): PASS**" in text
    assert "**In-sphere part (pf_tan, added after review): FAIL**" in text
    assert "radial" in text


def test_report_tables_show_relative_errors(tmp_path):
    rows = [_row_t(4000, 0.0, 0, lab, 0.9, relerr_hess_y_p50=1.234) for lab in LABELS]
    tensor_fidelity_report.write_report(rows, tmp_path)
    text = (tmp_path / "REPORT.md").read_text()
    assert "relerr hess_y" in text and "1.234" in text


def test_report_marks_lam0_mismatch_not_interpretable(tmp_path):
    rows = [_row_t(4000, 0.0, 0, lab, 0.9) for lab in LABELS]
    tensor_fidelity_report.write_report(rows, tmp_path)
    lam0 = [l for l in (tmp_path / "REPORT.md").read_text().splitlines() if l.startswith("| 4000 | 0 | lam0 |")]
    assert len(lam0) == 1 and lam0[0].count("n/i") == 2


def test_report_states_paper_scale_ranges(tmp_path):
    rows = [_row_t(4000, 0.0, 0, lab, 0.9) for lab in LABELS]
    rows += [_row_t(86471, 0.25, 0, lab, 0.99, mode="full", cos_pf_tan_p50=0.6 + 0.01 * i, relerr_hess_y_p50=1.2)
             for i, lab in enumerate(LABELS)]
    tensor_fidelity_report.write_report(rows, tmp_path)
    text = (tmp_path / "REPORT.md").read_text()
    assert "- noise 0.25: pf_tan cosine +0.600 to +0.650 (below the 0.8 line for 6 of 6 labels); relerr hess_y 1.200 to 1.200" in text
