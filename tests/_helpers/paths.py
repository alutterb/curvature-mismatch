"""Paths the tests use, replacing the __file__-relative anchors of the old curvature-experiment/tests (P3 step 14)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
"""The checkout."""
CE = ROOT / "curvature-experiment"
"""curvature-experiment/: pu_manifold, sweep, runners, the manifests and data."""
RUNNERS = CE / "runners"
