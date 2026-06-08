"""forward_surrogate — Phase 9 surrogate bake-off package.

Public API
----------
PCESurrogate, MLPSurrogate
    The two measured candidates. Both subclass ForwardSurrogate and share
    fit / predict / jacobian / save / load.

TrainingData, load_training_data
    The single source of truth for the (theta, y) data both surrogates see.
    60/20/20 train/val/test split. Stores both y_clean (fit target) and
    y_noisy (one fixed noise realization, for downstream studies).

MetricsBundle, measure
    The five-test measurement protocol from Project Outline/Surrogate Strategy.

Decision, decide
    The PRE-REGISTERED decision rule. Thresholds are hard-coded constants
    in decision.py — changing them is a code change with git history.

write_artifact, read_artifact
    JSON run artifacts with full reproducibility metadata.
"""
from forward_surrogate.base import ForwardSurrogate, FitReport
from forward_surrogate.data import TrainingData, load_training_data
from forward_surrogate.metrics import MetricsBundle
from forward_surrogate.decision import Decision, decide

__all__ = [
    "ForwardSurrogate",
    "FitReport",
    "TrainingData",
    "load_training_data",
    "MetricsBundle",
    "Decision",
    "decide",
]
