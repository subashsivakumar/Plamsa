"""Add bayesian_inversion, forward_surrogate, and gs_solver to sys.path
so tests can import all three when run from the Bayesian Inversion/ dir.
"""
from __future__ import annotations

import sys
from pathlib import Path

_THESIS_ROOT = Path(__file__).resolve().parents[2]   # ".../Thesis Code"

sys.path.insert(0, str(_THESIS_ROOT / "Bayesian Inversion"))
sys.path.insert(0, str(_THESIS_ROOT / "Forward Surrogate"))
sys.path.insert(0, str(_THESIS_ROOT / "Grad-Shafranov Solver"))
