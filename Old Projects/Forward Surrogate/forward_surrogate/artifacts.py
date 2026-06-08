"""artifacts.py — JSON run-artifact I/O for the Phase 9 bake-off.

Each Phase 9 run emits ONE JSON file capturing every datum needed to
re-derive the verdict six months later: the two MetricsBundle dumps, the
two FitReports, the active Decision (with thresholds!), the dataset
metadata, and the reproducibility block (git SHA, package versions,
CPU/platform, all random seeds).

The artifact is the audit hook.  If a future thesis reviewer asks "which
σ_median did you use, which threshold was active for criterion (c), which
chaospy version produced these Sobol numbers" — the answer is in this file.

Numpy arrays are converted to nested lists for JSON storage; the
``_to_jsonable`` helper handles all the common cases (ndarrays, numpy
scalars, dataclasses, dicts, tuples, lists).
"""
from __future__ import annotations

import importlib.metadata as ilm
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from forward_surrogate.base    import FitReport
from forward_surrogate.decision import Decision
from forward_surrogate.metrics import MetricsBundle


# ── Reproducibility metadata helpers ─────────────────────────────────────────

def _git_sha(cwd: str | None) -> str:
    """Return git HEAD SHA at ``cwd`` or 'not_a_git_repo' on failure."""
    if cwd is None:
        return "not_provided"
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass
    return "not_a_git_repo"


def _package_versions() -> dict:
    """Resolve installed versions of every Phase 9-relevant package."""
    pkgs = [
        "numpy", "scipy", "chaospy", "jax", "jaxlib", "equinox", "optax",
        "scikit-learn", "matplotlib", "h5py",
    ]
    out = {}
    for pkg in pkgs:
        try:
            out[pkg] = ilm.version(pkg)
        except Exception:
            out[pkg] = "not_installed"
    return out


def _cpu_info() -> dict:
    return {
        "platform":  platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python":    sys.version.split()[0],
    }


# ── Serialisation helper ─────────────────────────────────────────────────────

def _to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy + dataclass objects to JSON-safe primitives.

    - ndarray → nested list
    - numpy scalar → Python int/float
    - dataclass → its asdict (recursed)
    - dict → recurse on values
    - list/tuple → recurse element-wise
    - everything else → returned as-is (json.dump may further process)
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    return obj


# ── Public: write_artifact ───────────────────────────────────────────────────

def write_artifact(
    path: str,
    *,
    decision: Decision,
    pce_metrics: MetricsBundle,
    mlp_metrics: MetricsBundle,
    pce_fit_report: FitReport,
    mlp_fit_report: FitReport,
    data_metadata: dict,
    sigma_median: float,
    context_seeds: dict | None = None,
    notes: str = "",
    gs_solver_root: str | None = None,
) -> None:
    """Serialise a full Phase 9 run to JSON at ``path``.

    Parameters
    ----------
    path : str
        Output ``.json`` file path.  Parent directories are created if missing.
    decision : Decision
        Output of ``decide(pce_metrics, mlp_metrics, sigma_median)``.
    pce_metrics, mlp_metrics : MetricsBundle
        Output of ``measure(...)`` for each candidate.
    pce_fit_report, mlp_fit_report : FitReport
        Output of ``surrogate.fit(...)`` for each candidate.
    data_metadata : dict
        ``TrainingData.metadata`` — npz path, n_total, split_seed, ...
    sigma_median : float
        The σ_median value used as the noise-floor anchor in decide().
    context_seeds : dict | None
        ``MeasurementContext.seeds`` if available (calibration_seed,
        sobol_seed for the true-solver Sobol reference).
    notes : str
        Free-form text written to the ``notes`` field.  Use it for resolution
        decisions like "Strategy doc says Legendre+Gaussian; resolved to
        Hermite-on-N(0,1) since that's the orthogonal family."
    gs_solver_root : str | None
        Path to the Grad-Shafranov Solver checkout for the git SHA lookup.
    """
    payload = {
        "timestamp_iso":  time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        "sigma_median":   float(sigma_median),
        "data_metadata":  _to_jsonable(data_metadata),
        "context_seeds":  _to_jsonable(context_seeds or {}),
        "decision":       _to_jsonable(decision),
        "metrics_pce":    _to_jsonable(pce_metrics),
        "metrics_mlp":    _to_jsonable(mlp_metrics),
        "fit_report_pce": _to_jsonable(pce_fit_report),
        "fit_report_mlp": _to_jsonable(mlp_fit_report),
        "reproducibility": {
            "git_sha_gs_solver":  _git_sha(gs_solver_root),
            "package_versions":   _package_versions(),
            "cpu_info":           _cpu_info(),
        },
        "notes": notes,
    }

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=False)


# ── Public: read_artifact ────────────────────────────────────────────────────

def read_artifact(path: str) -> dict:
    """Load a JSON artifact written by ``write_artifact``.

    Returns the full dict; downstream consumers index into it by key
    (``decision``, ``metrics_pce``, ``metrics_mlp``, …).

    Raises a clear KeyError-style ValueError if the loaded dict is missing
    any of the top-level fields that ``write_artifact`` writes — this
    catches "old artifact, new code" mismatches early.
    """
    with open(path) as f:
        payload = json.load(f)
    required = {
        "timestamp_iso", "sigma_median", "data_metadata", "decision",
        "metrics_pce", "metrics_mlp", "fit_report_pce", "fit_report_mlp",
        "reproducibility", "notes",
    }
    missing = required - set(payload.keys())
    if missing:
        raise ValueError(
            f"Artifact at {path!r} is missing required fields: "
            f"{sorted(missing)}.  Either it predates write_artifact's "
            "current schema, or it was hand-edited."
        )
    return payload
