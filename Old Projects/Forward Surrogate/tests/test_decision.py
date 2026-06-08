"""Tests for forward_surrogate.decision — the pre-registered decision rule.

Every branch of the verdict logic is exercised: both qualified with PCE
lower, both qualified with MLP lower, both qualified tied, only-PCE,
only-MLP, neither.  Per-sensor warning emission is tested in isolation.

The thresholds are read back from the module so a future change shows up
as a test failure (forcing reviewer attention).  This is part of the
audit story.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from forward_surrogate.metrics import MetricsBundle
from forward_surrogate.decision import (
    Decision,
    decide,
    _NOISE_FACTOR_THRESHOLD,
    _J_COL_RELERR_THRESHOLD,
    _PRINCIPAL_ANGLE_STIFF_RAD,
    _STIFF_SUBSPACE_TAU,
    _PER_SENSOR_WARNING_RATIO,
)


# ── Helpers ──────────────────────────────────────────────────────────────────

K = 5
M = 8


def _baseline_bundle(name: str = "PCE", **overrides) -> MetricsBundle:
    """Build a MetricsBundle whose default state passes (b)+(c) cleanly.

    Each test then mutates one or two fields via `replace(...)` to land
    on a specific branch of decide().
    """
    n_jac = 3
    defaults = dict(
        surrogate_name=name,

        # (1) Predictive
        rmse_overall=1e-7,                              # well below σ_median/10 default
        rmse_per_sensor=np.full(M, 1e-7),
        rmse_over_noise_median=1e-2,
        rmse_over_sigma_per_sensor=np.full(M, 1e-3),
        rmse_over_sigma_max=1e-3,
        residual_mean=0.0, residual_std=1e-7, residual_max_abs=1e-6,

        # (2) Jacobian
        n_jacobian_points=n_jac,
        jacobian_points_theta=np.zeros((n_jac, K)),
        fd_step_h=1e-5,
        j_col_norm_relerr=np.full((n_jac, K), 1e-3),
        j_col_norm_relerr_max=1e-3,                    # ≪ 0.05 → passes (c1)

        # (3) Fisher
        fisher_stiff_tau=_STIFF_SUBSPACE_TAU,
        fisher_stiff_dim_per_point=np.full(n_jac, 3, dtype=int),
        fisher_eigvals_surr_per_point=np.tile(np.array([1.0, 0.5, 0.1, 1e-6, 1e-8]), (n_jac, 1)),
        fisher_eigvals_true_per_point=np.tile(np.array([1.0, 0.5, 0.1, 1e-6, 1e-8]), (n_jac, 1)),
        fisher_eigvals_spearman_rho=np.full(n_jac, 1.0),
        fisher_eigvals_ordering_preserved=True,        # passes (c2)
        fisher_principal_angle_stiff_per_dir=np.zeros((n_jac, 3)),
        fisher_principal_angle_stiff_max_rad=math.radians(0.5),   # passes (c3)
        fisher_principal_angle_sloppy_max_rad=math.radians(45.0), # informational

        # (4) Sobol
        sobol_first_order_surr=np.full(K, 0.2),
        sobol_total_surr=np.full(K, 0.25),
        sobol_first_order_true=np.full(K, 0.2),
        sobol_total_true=np.full(K, 0.25),
        sobol_first_order_l1=1e-3, sobol_total_l1=1e-3,
        n_sobol_samples_saltelli=128,

        # (5) Cost
        sec_per_call=1e-4, sec_per_jacobian=5e-4,

        # (6) Edge
        edge_definition="mahalanobis_ball_outer_5pct",
        n_edge_points=20,
        rmse_edge=2e-7,
        rmse_edge_over_noise_median=2e-2,

        seeds={"lhs_seed": 0, "sobol_seed": 1, "edge_seed": 2},
    )
    defaults.update(overrides)
    return MetricsBundle(**defaults)


# Use a σ_median value that makes the default RMSE comfortably pass (b)
_SIGMA_MEDIAN = 1e-3   # noise floor target = 1e-4; default rmse 1e-7 ≪ 1e-4


# ── 1. Both qualified — PCE has lower RMSE → PCE wins ───────────────────────

def test_both_qualified_pce_lower_rmse():
    pce = _baseline_bundle("PCE", rmse_overall=1.0e-7)
    mlp = _baseline_bundle("MLP", rmse_overall=2.0e-7)
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    assert d.winner == "PCE"
    assert d.primary_name == "PCE"
    assert d.backup_name  == "MLP"
    assert d.criteria_pce["qualified"]
    assert d.criteria_mlp["qualified"]
    assert any("PCE has strictly lower RMSE" in r for r in d.reasoning)


# ── 2. Both qualified — MLP has lower RMSE → MLP wins ───────────────────────

def test_both_qualified_mlp_lower_rmse():
    pce = _baseline_bundle("PCE", rmse_overall=3.0e-7)
    mlp = _baseline_bundle("MLP", rmse_overall=1.0e-7)
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    assert d.winner == "MLP"
    assert d.primary_name == "MLP"
    assert d.backup_name  == "PCE"
    assert any("MLP has strictly lower RMSE" in r for r in d.reasoning)


# ── 3. Both qualified — exact tie → PCE wins by tie-breaker ─────────────────

def test_both_qualified_exact_tie_pce_wins():
    pce = _baseline_bundle("PCE", rmse_overall=1.5e-7)
    mlp = _baseline_bundle("MLP", rmse_overall=1.5e-7)
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    assert d.winner == "PCE"
    assert any("tie-breaker" in r.lower() for r in d.reasoning)


# ── 4. Only PCE qualified (MLP fails criterion b) ───────────────────────────

def test_only_pce_qualified_mlp_fails_b():
    pce = _baseline_bundle("PCE")
    # σ_median/10 = 1e-4 → make MLP RMSE = 1e-3 (above noise floor)
    mlp = _baseline_bundle("MLP", rmse_overall=1.0e-3)
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    assert d.winner == "PCE"
    assert d.primary_name == "PCE"
    assert d.backup_name  == "MLP"
    assert not d.criteria_mlp["(b)_below_noise"]


# ── 5. Only MLP qualified (PCE fails criterion c1: jacobian col-norm) ───────

def test_only_mlp_qualified_pce_fails_c1():
    pce = _baseline_bundle("PCE", j_col_norm_relerr_max=0.10)   # > 0.05
    mlp = _baseline_bundle("MLP")
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    assert d.winner == "MLP"
    assert not d.criteria_pce["(c1)_j_col_norm"]
    assert d.criteria_mlp["qualified"]


# ── 6. Neither qualified — both fail b ──────────────────────────────────────

def test_neither_qualified_both_above_noise():
    pce = _baseline_bundle("PCE", rmse_overall=5e-3)
    mlp = _baseline_bundle("MLP", rmse_overall=7e-3)
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    assert d.winner == "neither"
    assert d.primary_name is None
    assert d.backup_name is None
    assert any("Suggested remediations" in r for r in d.reasoning)


# ── 7. Neither qualified — both fail c2 (Fisher order broken) ───────────────

def test_neither_qualified_both_fail_c2():
    pce = _baseline_bundle("PCE", fisher_eigvals_ordering_preserved=False)
    mlp = _baseline_bundle("MLP", fisher_eigvals_ordering_preserved=False)
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    assert d.winner == "neither"


# ── 8. Neither qualified — both fail c3 (stiff principal angle > 5°) ────────

def test_neither_qualified_both_fail_c3():
    pce = _baseline_bundle("PCE",
                           fisher_principal_angle_stiff_max_rad=math.radians(15.0))
    mlp = _baseline_bundle("MLP",
                           fisher_principal_angle_stiff_max_rad=math.radians(15.0))
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    assert d.winner == "neither"


# ── 9. Per-sensor warning emitted but does NOT change verdict ───────────────

def test_per_sensor_warning_emitted_but_pce_still_wins():
    pce = _baseline_bundle("PCE", rmse_over_sigma_max=0.5)   # > 1/3 → warning
    mlp = _baseline_bundle("MLP", rmse_overall=2.0e-7)
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    assert d.winner == "PCE"
    assert len(d.warnings) >= 1
    assert any("PCE" in w and "per-sensor" in w for w in d.warnings)


def test_per_sensor_warning_for_mlp_emitted():
    pce = _baseline_bundle("PCE")
    mlp = _baseline_bundle("MLP", rmse_over_sigma_max=0.5)
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    assert any("MLP" in w and "per-sensor" in w for w in d.warnings)


def test_per_sensor_warning_below_threshold_silent():
    pce = _baseline_bundle("PCE", rmse_over_sigma_max=0.1)
    mlp = _baseline_bundle("MLP", rmse_over_sigma_max=0.2)
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    assert d.warnings == []


# ── 10. Sloppy alignment is NOT a criterion (only stiff matters) ────────────

def test_sloppy_alignment_does_not_affect_verdict():
    """Even with sloppy alignment at 90°, if stiff is clean the surrogate
    passes (c3).  This is the structural enforcement of issue (C) from
    sign-off."""
    pce = _baseline_bundle("PCE",
                           fisher_principal_angle_sloppy_max_rad=math.radians(90.0))
    mlp = _baseline_bundle("MLP")
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    assert d.winner == "PCE"           # sloppy alignment doesn't fail (c3)
    assert d.criteria_pce["(c3)_stiff_align"]


# ── 11. Thresholds dict reflects what was used ──────────────────────────────

def test_thresholds_recorded_in_decision():
    pce = _baseline_bundle("PCE")
    mlp = _baseline_bundle("MLP")
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    t = d.thresholds
    assert t["noise_factor_threshold"]    == _NOISE_FACTOR_THRESHOLD
    assert t["j_col_relerr_threshold"]    == _J_COL_RELERR_THRESHOLD
    assert t["principal_angle_stiff_rad"] == pytest.approx(_PRINCIPAL_ANGLE_STIFF_RAD)
    assert t["stiff_subspace_tau"]        == _STIFF_SUBSPACE_TAU
    assert t["per_sensor_warning_ratio"]  == _PER_SENSOR_WARNING_RATIO


# ── 12. Threshold values themselves are locked in code ──────────────────────

def test_pre_registered_threshold_values():
    """If anyone changes these numbers, this test breaks — forcing
    reviewer attention.  This is the audit hook: a single-line value
    change in decision.py is no longer silent."""
    assert _NOISE_FACTOR_THRESHOLD    == 10.0
    assert _J_COL_RELERR_THRESHOLD    == 0.05
    assert _STIFF_SUBSPACE_TAU        == 1e-4
    assert _PER_SENSOR_WARNING_RATIO  == pytest.approx(1.0 / 3.0)
    assert _PRINCIPAL_ANGLE_STIFF_RAD == pytest.approx(math.radians(5.0))


# ── 13. Criterion (a) is comparative ────────────────────────────────────────

def test_criterion_a_filled_comparatively():
    pce = _baseline_bundle("PCE", rmse_overall=1e-7)
    mlp = _baseline_bundle("MLP", rmse_overall=2e-7)
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    assert d.criteria_pce["(a)_lower_rmse"] is True
    assert d.criteria_mlp["(a)_lower_rmse"] is False


def test_criterion_a_neither_strictly_lower_on_tie():
    pce = _baseline_bundle("PCE", rmse_overall=1e-7)
    mlp = _baseline_bundle("MLP", rmse_overall=1e-7)
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    # Strictly lower is False on an exact tie for both
    assert d.criteria_pce["(a)_lower_rmse"] is False
    assert d.criteria_mlp["(a)_lower_rmse"] is False
    # But verdict still goes to PCE by the tie-breaker
    assert d.winner == "PCE"


# ── 14. Reasoning trail mentions every relevant criterion ───────────────────

def test_reasoning_mentions_both_surrogates_and_noise_floor():
    pce = _baseline_bundle("PCE", rmse_overall=1e-7)
    mlp = _baseline_bundle("MLP", rmse_overall=3e-7)
    d = decide(pce, mlp, sigma_median=_SIGMA_MEDIAN)
    full = " ".join(d.reasoning)
    assert "σ_median" in full
    assert "PCE" in full
    assert "MLP" in full
    assert "qualified" in full
