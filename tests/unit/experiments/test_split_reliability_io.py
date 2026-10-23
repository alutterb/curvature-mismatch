"""experiments/split_reliability.py: the committed reference (the stored d = 16 summaries) and the command line."""

import json

import pytest

from curvyprobes.experiments import split_reliability as sr


def test_the_command_rejects_another_label():
    with pytest.raises(SystemExit):
        sr.main(["--label", "redshift", "--out", "unused"])
