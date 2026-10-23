"""Review robustness report: records -> REPORT.md, one rebuttal-ready table per concern."""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


from curvyprobes.reports import review_robustness as _report  # noqa: E402  (P3 step 10)
from curvyprobes.reports.review_robustness import (  # noqa: E402,F401  (P3 step 10)
    ALIGN,
    DEFAULT_OUT,
    ENC_ORDER,
    LABELS,
    MISMATCH,
    PROBES,
    _encs,
    _f,
    _folds,
    _get,
    _guard_line,
    _p,
    load,
    write_report,
)


def main() -> None:
    """Entry (P3 step 10): reports/review_robustness.py parses sys.argv and writes the report."""
    _report.main()


if __name__ == "__main__":
    main()
