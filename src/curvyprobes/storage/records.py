"""Record rows: timestamp, JSONL append, reads, the production-record refusal, streamed sha256, repo head.

Each function is one merged copy (spec 5.2 principle 3): utc_now (the seven `_utc_now`), append (the `default=float`
`_append` of ppf and fx; adj's `default=str` one stays in experiments/adjudication.py), read_rows (sweep/extract.py),
refuse_production_record (adj and fx; the stems are a parameter because they differ per command), sha256_file (the
five streamed sha256 helpers), git_rev_parse (adj).
"""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append(row: Dict[str, Any], path: Path) -> None:
    """Append one JSON row to a JSONL file (default=float; NaN written as NaN)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(row, default=float) + "\n")


def read_rows(path: Union[str, Path]) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def refuse_production_record(path: Path, production_stems: Sequence[str]) -> None:
    if any(path.name.startswith(stem) for stem in production_stems):
        raise SystemExit(f"refusing to write to a Phase 9 production record path: {path}")


def sha256_file(path: Union[str, Path]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_rev_parse(cwd: Path) -> Optional[str]:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(cwd), capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None
