"""decision.py — PRE-REGISTERED decision rule for the Phase 9 bake-off.

This module is the structural enforcement of the Surrogate Strategy
methodological discipline: the criteria are written into code BEFORE any
.fit() is run, so the choice of primary surrogate cannot be retroactively
shifted to favour the candidate that happened to win on a particular split.

CHANGING THESE THRESHOLDS REQUIRES A CODE CHANGE — and therefore a git diff
that the thesis can cite.  Do NOT pass them as user arguments to ``decide``.
The active thresholds are also written into the run artifact, so the audit
trail records exactly which numbers were used for each Phase 9 run.

Criteria (from ``Project Outline/Surrogate Strategy`` §"Decision rule")
----------------------------------------------------------------------
The primary surrogate is the candidate that satisfies ALL THREE of:
  (a) Lower held-out RMSE on the common test set than its counterpart.
  (b) Held-out RMSE at least ~10× below the diagnostic noise floor.
  (c) Preserves the Fisher eigenspectrum vs. the true-solver FD Jacobian:
      (c1) Max column-norm relative error in J ≤ 5%.
      (c2) Eigenvalue ranking (top-k stiff) is preserved across all
           LHS test points.
      (c3) Max principal angle between surrogate and true Fisher
           eigenbases, RESTRICTED TO THE STIFF SUBSPACE, ≤ 5°.

Stiff subspace (sign-off issue C)
---------------------------------
The Fisher matrix is expected to be rank-deficient (it is the thesis's
central finding).  Eigenvectors corresponding to vanishing eigenvalues are
arbitrary up to rotation in the sloppy subspace, so a principal-angle
criterion over the full eigenbasis would fail both surrogates for the
wrong reason.  We restrict (c3) to eigenvectors with
λ_i ≥ ``_STIFF_SUBSPACE_TAU`` · λ_max.  The sloppy alignment is reported
in MetricsBundle as informational only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Import is type-checking-only to avoid a runtime circular import
    # (metrics.py needs _STIFF_SUBSPACE_TAU from this module).
    from forward_surrogate.metrics import MetricsBundle  # noqa: F401


# ── Pre-registered thresholds ────────────────────────────────────────────────
# These numbers are the criteria.  Edit the file, don't override at call-site.

_NOISE_FACTOR_THRESHOLD: float = 10.0
"""Criterion (b): rmse_overall ≤ σ_median / 10."""

_J_COL_RELERR_THRESHOLD: float = 0.05
"""Criterion (c1): max column-norm relative error in J ≤ 5%."""

_PRINCIPAL_ANGLE_STIFF_RAD: float = math.radians(5.0)
"""Criterion (c3): max stiff-subspace principal angle ≤ 5°."""

_STIFF_SUBSPACE_TAU: float = 1e-4
"""Stiff/sloppy split: eigvec is 'stiff' iff λ_i / λ_max ≥ τ."""

_PER_SENSOR_WARNING_RATIO: float = 1.0 / 3.0
"""Diagnostic-only warning trigger (does NOT alter the winner)."""


# ── Decision container ───────────────────────────────────────────────────────

@dataclass
class Decision:
    """Outcome of the pre-registered bake-off.

    Attributes
    ----------
    winner : "PCE" | "MLP" | "neither"
    primary_name, backup_name : str | None
    criteria_pce, criteria_mlp : dict
        Per-criterion pass/fail breakdown for each surrogate.
    warnings : list[str]
        Diagnostic warnings emitted (per-sensor rmse/σ excess, etc.).
        These never alter the winner — they are advisory signals.
    reasoning : list[str]
        Human-readable verdict trail, written into the artifact.
    thresholds : dict
        The active threshold values at decide() time.  Audit hook —
        if a future commit changes a threshold, the diff between this
        dict and the new value is the test.
    """
    winner: str
    primary_name: str | None
    backup_name:  str | None
    criteria_pce: dict
    criteria_mlp: dict
    warnings:     list = field(default_factory=list)
    reasoning:    list = field(default_factory=list)
    thresholds:   dict = field(default_factory=dict)


# ── Per-surrogate criterion evaluation ───────────────────────────────────────

def _evaluate(s: "MetricsBundle", sigma_median: float) -> dict:
    """Evaluate criteria (b) and (c) for one surrogate.

    Criterion (a) is comparative and is filled in by ``decide`` after both
    surrogates are evaluated here.
    """
    passes_b  = s.rmse_overall <= sigma_median / _NOISE_FACTOR_THRESHOLD
    passes_c1 = s.j_col_norm_relerr_max <= _J_COL_RELERR_THRESHOLD
    passes_c2 = bool(s.fisher_eigvals_ordering_preserved)
    passes_c3 = s.fisher_principal_angle_stiff_max_rad <= _PRINCIPAL_ANGLE_STIFF_RAD
    passes_c  = passes_c1 and passes_c2 and passes_c3
    return {
        "rmse_overall":      float(s.rmse_overall),
        "(b)_below_noise":   bool(passes_b),
        "(c1)_j_col_norm":   bool(passes_c1),
        "(c2)_fisher_order": bool(passes_c2),
        "(c3)_stiff_align":  bool(passes_c3),
        "passes_c":          bool(passes_c),
        "qualified":         bool(passes_b and passes_c),
    }


# ── Public decision function ─────────────────────────────────────────────────

def decide(pce: "MetricsBundle", mlp: "MetricsBundle", sigma_median: float) -> Decision:
    """Apply the pre-registered decision rule.

    Parameters
    ----------
    pce, mlp : MetricsBundle
        Filled by ``metrics.measure`` on the common test set.
    sigma_median : float
        Median per-observation noise σ.  Source: ``TrainingData.sigma_median``.

    Returns
    -------
    Decision : dataclass with winner, criteria breakdown, warnings, reasoning,
    and the active thresholds.
    """
    e_pce = _evaluate(pce, sigma_median)
    e_mlp = _evaluate(mlp, sigma_median)

    # Comparative (a) — strict; ties broken below.
    e_pce["(a)_lower_rmse"] = pce.rmse_overall < mlp.rmse_overall
    e_mlp["(a)_lower_rmse"] = mlp.rmse_overall < pce.rmse_overall

    reasoning: list[str] = []
    reasoning.append(
        f"σ_median = {sigma_median:.3e}; "
        f"noise-floor target = σ_median / {_NOISE_FACTOR_THRESHOLD:.1f} "
        f"= {sigma_median / _NOISE_FACTOR_THRESHOLD:.3e}."
    )
    reasoning.append(
        f"PCE rmse={pce.rmse_overall:.3e}: "
        f"(b)={e_pce['(b)_below_noise']}, (c1)={e_pce['(c1)_j_col_norm']}, "
        f"(c2)={e_pce['(c2)_fisher_order']}, (c3)={e_pce['(c3)_stiff_align']}, "
        f"qualified={e_pce['qualified']}."
    )
    reasoning.append(
        f"MLP rmse={mlp.rmse_overall:.3e}: "
        f"(b)={e_mlp['(b)_below_noise']}, (c1)={e_mlp['(c1)_j_col_norm']}, "
        f"(c2)={e_mlp['(c2)_fisher_order']}, (c3)={e_mlp['(c3)_stiff_align']}, "
        f"qualified={e_mlp['qualified']}."
    )

    pce_qual = e_pce["qualified"]
    mlp_qual = e_mlp["qualified"]

    if pce_qual and mlp_qual:
        if pce.rmse_overall < mlp.rmse_overall:
            winner = "PCE"
            reasoning.append("Both qualified; PCE has strictly lower RMSE.")
        elif mlp.rmse_overall < pce.rmse_overall:
            winner = "MLP"
            reasoning.append("Both qualified; MLP has strictly lower RMSE.")
        else:
            winner = "PCE"
            reasoning.append(
                "Both qualified and RMSE exactly tied; "
                "PCE tie-breaker (speed + analytic Sobol indices)."
            )
    elif pce_qual:
        winner = "PCE"
        reasoning.append(
            "Only PCE is qualified (passes b and c); MLP is the backup."
        )
    elif mlp_qual:
        winner = "MLP"
        reasoning.append(
            "Only MLP is qualified (passes b and c); PCE is kept as a "
            "smoothness/sparsity diagnostic."
        )
    else:
        winner = "neither"
        reasoning.append(
            "Neither surrogate passes (b) AND (c). Suggested remediations: "
            "(i) expand the training set; (ii) tighten the prior so G is "
            "smoother on its support; (iii) widen the surrogate class "
            "(deeper MLP / higher-degree PCE) and rerun."
        )

    primary_name = winner if winner != "neither" else None
    backup_name  = ("MLP" if primary_name == "PCE"
                    else "PCE" if primary_name == "MLP" else None)

    # Per-sensor warnings (do NOT change the verdict)
    warnings: list[str] = []
    if pce.rmse_over_sigma_max > _PER_SENSOR_WARNING_RATIO:
        warnings.append(
            f"PCE: max per-sensor rmse/σ = {pce.rmse_over_sigma_max:.3f} "
            f"exceeds {_PER_SENSOR_WARNING_RATIO:.3f}. "
            "Check per-sensor RMSE breakdown for sensors with σ near the floor."
        )
    if mlp.rmse_over_sigma_max > _PER_SENSOR_WARNING_RATIO:
        warnings.append(
            f"MLP: max per-sensor rmse/σ = {mlp.rmse_over_sigma_max:.3f} "
            f"exceeds {_PER_SENSOR_WARNING_RATIO:.3f}. "
            "Check per-sensor RMSE breakdown for sensors with σ near the floor."
        )

    thresholds = {
        "noise_factor_threshold":    _NOISE_FACTOR_THRESHOLD,
        "j_col_relerr_threshold":    _J_COL_RELERR_THRESHOLD,
        "principal_angle_stiff_rad": _PRINCIPAL_ANGLE_STIFF_RAD,
        "stiff_subspace_tau":        _STIFF_SUBSPACE_TAU,
        "per_sensor_warning_ratio":  _PER_SENSOR_WARNING_RATIO,
    }

    return Decision(
        winner=winner,
        primary_name=primary_name,
        backup_name=backup_name,
        criteria_pce=e_pce,
        criteria_mlp=e_mlp,
        warnings=warnings,
        reasoning=reasoning,
        thresholds=thresholds,
    )
