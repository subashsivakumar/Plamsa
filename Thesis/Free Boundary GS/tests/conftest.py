"""Add free_boundary_gs and gs_solver (sibling package) to sys.path so
tests can import both when run from the Free Boundary GS/ directory.
"""
from __future__ import annotations

import sys
from pathlib import Path

_THESIS_ROOT = Path(__file__).resolve().parents[2]    # ".../Thesis Code"

sys.path.insert(0, str(_THESIS_ROOT / "Free Boundary GS"))
sys.path.insert(0, str(_THESIS_ROOT / "Grad-Shafranov Solver"))
