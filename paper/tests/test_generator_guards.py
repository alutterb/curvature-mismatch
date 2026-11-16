"""The appendix generators refuse to print prose the records do not support, and print -- for alpha* runs not made."""
import copy
import sys
from pathlib import Path

import pytest

GENERATE = Path(__file__).resolve().parents[1] / "generate"
sys.path.insert(0, str(GENERATE))
import ablation_gen  # noqa: E402
import appendix_gen  # noqa: E402
import common  # noqa: E402
import counterfactual_gen  # noqa: E402

needs_records = pytest.mark.skipif(
    not (common.split_path("vit_base").exists() and common.split_path("vit_base", star=True).exists()),
    reason="alpha = 100 or alpha* records not available")


def test_word_and_claim_raise():
    with pytest.raises(ValueError):
        common.word(6)
    with pytest.raises(RuntimeError, match="no longer support"):
        common.claim(False, "anything")


@needs_records
def test_claim_bar_count_must_match_the_interval_table():
    br = copy.deepcopy(appendix_gen._boot_rows())
    row = br[("ViT-B", "mag_r", "alpha_star")]
    row["bootstrap"]["32"][appendix_gen.DEC]["excludes_zero"] = not row["bootstrap"]["32"][appendix_gen.DEC]["excludes_zero"]
    with pytest.raises(RuntimeError, match="claim-bar count"):
        appendix_gen.appendix_b_boot(br)


@needs_records
def test_counterfactual_claims_fire(monkeypatch):
    st = counterfactual_gen.collect()
    st["star"]["help"][0] = 0.4  # the shape term no longer helps at a majority of anchors in one cell
    monkeypatch.setattr(counterfactual_gen, "collect", lambda: st)
    with pytest.raises(RuntimeError, match="helps at a majority"):
        counterfactual_gen.appendix_c()


def _ablation_row(tex, prefix=r"mag\_r & shape"):
    return next(r for r in tex.splitlines() if r.startswith(prefix)).removesuffix(r" \\").split(" & ")


@needs_records
def test_ablation_alpha_star_columns_are_filled():
    """All four alpha* ablation records exist: no cell prints PEND and no 'pending' note is written."""
    tex = "\n".join(ablation_gen.ablation())
    assert "pending" not in tex
    cells = _ablation_row(tex)
    assert len(cells) == 10 and common.PEND not in cells


@needs_records
def test_missing_alpha_star_runs_print_pending(monkeypatch, tmp_path):
    """An alpha* record that does not exist prints PEND in its column and is named in the pending note."""
    missing = tmp_path / "missing.jsonl"
    variants = [(n, f100, missing if n in ("seed 1", "$400^3$") else fstar) for n, f100, fstar in ablation_gen.VARIANTS]
    monkeypatch.setattr(ablation_gen, "VARIANTS", variants)
    tex = "\n".join(ablation_gen.ablation())
    assert "seed 1 and $400^3$ are pending" in tex and "run pending" in tex
    cells = _ablation_row(tex)
    assert cells[3] != common.PEND and cells[7] != common.PEND  # seed 0 and seed 2 alpha* runs exist
    assert cells[5] == cells[9] == common.PEND
    monkeypatch.setattr(ablation_gen, "VARIANTS", [(n, f100, missing) for n, f100, _ in ablation_gen.VARIANTS])
    tex = "\n".join(ablation_gen.ablation())
    assert "seed 0, seed 1, seed 2 and $400^3$ are pending" in tex
