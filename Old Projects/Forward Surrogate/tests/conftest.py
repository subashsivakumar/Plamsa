"""Test configuration — add forward_surrogate and gs_solver to sys.path.

Phase 9 lives in a sibling directory to Grad-Shafranov Solver; both packages
must be importable when running `pytest tests/` from inside Forward Surrogate/.
"""
from __future__ import annotations

import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_THESIS_ROOT = _THIS_DIR.parents[1]  # ".../Thesis Code"

# forward_surrogate package lives at Forward Surrogate/
sys.path.insert(0, str(_THESIS_ROOT / "Forward Surrogate"))
# gs_solver package lives at Grad-Shafranov Solver/
sys.path.insert(0, str(_THESIS_ROOT / "Grad-Shafranov Solver"))
