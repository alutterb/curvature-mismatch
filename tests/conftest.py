"""Test paths (P3 step 14): curvature-experiment/ for pu_manifold and sweep, as curvature-experiment/conftest.py did,
and tests/ for _helpers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "curvature-experiment"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
