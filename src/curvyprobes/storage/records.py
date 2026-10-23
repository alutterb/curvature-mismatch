"""Record rows: timestamp, JSONL append, reads, the production-record refusal, streamed sha256, repo head.

Each function is one merged copy (spec 5.2 principle 3, checked by tools/ast_moved.py [[same]] entries):
utc_now (the seven `_utc_now`), append (the `default=float` `_append` of ppf and fx; adj's `default=str` one stays
in experiments/adjudication.py), read_rows (sweep/extract.py), refuse_production_record (adj and fx; the stems are
a parameter because they differ per command), sha256_file (the five streamed sha256 helpers), git_rev_parse (adj).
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
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row, default=float) + "\n")


def read_rows(path: Union[str, Path]) -> List[Dict[str, Any]]:
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def refuse_production_record(path: Path, production_stems: Sequence[str]) -> None:
    for stem in production_stems:
        if path.name.startswith(stem):
            raise SystemExit(f"refusing to write to a Phase 9 production record path: {path}")


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev_parse(cwd: Path) -> Optional[str]:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(cwd), capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None
