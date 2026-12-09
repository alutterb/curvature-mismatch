"""The appendix generators refuse to print prose the records do not support."""
import sys
from pathlib import Path

import pytest

GENERATE = Path(__file__).resolve().parents[1] / "generate"
sys.path.insert(0, str(GENERATE))
import common  # noqa: E402


def test_word_and_claim_raise():
    with pytest.raises(ValueError):
        common.word(6)
    with pytest.raises(RuntimeError, match="no longer support"):
        common.claim(False, "anything")
