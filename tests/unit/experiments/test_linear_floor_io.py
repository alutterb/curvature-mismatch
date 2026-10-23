"""experiments/linear_floor.py: alpha* from the review-robustness record, the anchors' labels, and the command line."""

import pytest

from curvyprobes.config import prereg_stats
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments import linear_floor as lf


def test_another_record_is_refused(tmp_path):
    bad = tmp_path / "rr.jsonl"
    bad.write_text(lf.ALPHA_RECORD.read_text() + "\n")
    with pytest.raises(SystemExit, match="not the review-robustness record"):
        lf.alpha_star_from_record(bad, "mag_r")


def test_the_budgets():
    assert set(lf.BUDGETS) == {"spec", "reduced"} and lf.BUDGETS["spec"] == {}
    spec, red = lf.Config(**lf.BUDGETS["spec"]), lf.Config(**lf.BUDGETS["reduced"])
    assert (spec.choose, spec.pure_cv, len(spec.gamma_c), len(spec.lam_k)) == ("every_fold", True, 7, 11)
    assert (red.choose, red.pure_cv) == ("first_fold", False)
    assert set(red.gamma_c) <= set(spec.gamma_c) and set(red.lam_k) <= set(spec.lam_k) and 1.0 in red.gamma_c


def test_the_command_rejects_another_label():
    with pytest.raises(SystemExit):
        lf.main(["--label", "redshift", "--out", "unused"])
