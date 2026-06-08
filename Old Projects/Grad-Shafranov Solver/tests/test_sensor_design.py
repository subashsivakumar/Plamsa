"""Tests for sensor_design.py — Phase 13 OED helpers.

These tests defend the structural invariants of the OED machinery using
toy linear forward models, so the GS solver is not in the loop:
  - Rank-1 PSD contribution of a single sensor.
  - Greedy log-det objective is monotonically non-decreasing per the
    submodular property.
  - Greedy respects the sensor budget exactly.
  - Greedy on a toy rank-deficient column-space cannot push effective
    rank past the true rank (Phase 12 ceiling, in toy form).
  - Null-space projections of single-sensor Fisher rows are bounded by
    machine round-off for an analytically constructed kernel.

The driver (``Bayesian Inversion/scripts/run_phase13.py``) exercises
the real-GS path; these tests only cover the pure-numpy invariants.
"""
from __future__ import annotations

import numpy as np
import pytest

from gs_solver.sensor_design import (
    CandidateGrid,
    SingleSensorFisher,
    greedy_sensor_selection,
    _projections_from_row,
)
from gs_solver.identifiability import (
    compute_fisher_information,
    eigenspectrum_analysis,
)


# ── CandidateGrid construction validation ─────────────────────────────────

def test_candidate_grid_shape_check():
    """Length mismatches must raise."""
    with pytest.raises(ValueError):
        CandidateGrid(R=np.zeros(5), Z=np.zeros(4), types=["BR"]*5,
                      psinorm=0.85)


def test_candidate_grid_unknown_type_rejected():
    with pytest.raises(ValueError):
        CandidateGrid(R=np.zeros(3), Z=np.zeros(3), types=["BR", "BZ", "ESP"],
                      psinorm=0.85)


# ── Single-sensor Fisher contribution is rank-1 PSD ───────────────────────

def test_single_sensor_fisher_is_rank1_psd():
    """I_s = J_row^T J_row / sigma^2 has rank 1 and is PSD."""
    rng = np.random.default_rng(0)
    K = 6
    J_row = rng.standard_normal(K)
    sigma = 0.5
    I_s = np.outer(J_row, J_row) / (sigma ** 2)
    assert np.allclose(I_s, I_s.T)
    w = np.linalg.eigvalsh(I_s)
    # rank = 1 → exactly one positive eigenvalue, K-1 zeros
    assert np.sum(w > 1e-10) == 1
    assert np.all(w > -1e-10)                            # PSD


def test_single_sensor_fisher_dataclass_totals():
    """Stiff_total + null_total = sum of all per-eigvec contributions."""
    K = 5; r = 3
    rng = np.random.default_rng(1)
    J_row = rng.standard_normal(K)
    sigma = 0.7
    V, _ = np.linalg.qr(rng.standard_normal((K, K)))
    stiff, null = _projections_from_row(J_row, sigma, V, r)
    total = (J_row @ J_row) / (sigma ** 2)              # ‖J‖²/σ²
    assert np.isclose(stiff.sum() + null.sum(), total, atol=1e-10)


# ── Null projections vanish for sensor rows orthogonal to the row space ──

def test_null_projections_small_for_kernel_directions():
    """If J_row lies in the row space of A (a known rank-2 map), its
    projection onto the kernel directions of A^T A is zero."""
    rng = np.random.default_rng(2)
    K = 5
    # Construct A ∈ R^(m × K) with explicit rank 2 column space
    U = np.linalg.qr(rng.standard_normal((K, K)))[0]
    A = np.zeros((10, K))
    A[0, :] = 4.0 * U[:, 0]
    A[1, :] = 2.0 * U[:, 1]
    # A^T A has eigenvectors = U columns; eigvalues nonzero only for k<2
    AtA = A.T @ A
    spec = eigenspectrum_analysis(AtA, eps_rel=1e-12)
    r = spec.rank
    assert r == 2

    # A row of A (= a sensor row) lies in span(U[:,0], U[:,1]) by construction.
    J_row = A[0]
    sigma = 1.0
    stiff, null = _projections_from_row(J_row, sigma, spec.eigenvectors, r)
    # Null projections should be ~ 0; stiff should carry all the energy
    assert np.max(np.abs(null)) < 1e-20, (
        f"null projections too large: {null}"
    )
    assert stiff.sum() > 0


# ── Greedy log-det: monotone + budget exact ───────────────────────────────

def _mock_info_map(J, sigma, V, r):
    """Build a minimal info_map dict (enough for greedy)."""
    return {
        "J":             J,
        "sigma":         sigma,
        "candidates":    CandidateGrid(
            R=np.zeros(J.shape[0]),
            Z=np.zeros(J.shape[0]),
            types=["BR"] * J.shape[0],
            psinorm=0.85,
        ),
        "K":             J.shape[1],
        "r":             r,
        # Unused by greedy but include for completeness
        "stiff_total":   np.zeros(J.shape[0]),
        "null_total":    np.zeros(J.shape[0]),
        "mode_k_contribution": np.zeros((J.shape[1], J.shape[0])),
        "per_sensor":    [],
    }


def test_greedy_log_det_nondecreasing():
    """log-det(I) trajectory must be non-decreasing (Fisher info is PSD,
    adding more rows can only add information)."""
    rng = np.random.default_rng(3)
    n_cand, K = 30, 4
    J = rng.standard_normal((n_cand, K))
    sigma = np.ones(n_cand)
    info = _mock_info_map(J, sigma, np.eye(K), r=K)
    res = greedy_sensor_selection(info, m_budget=10, objective="log_det")
    traj = res["objective_traj"]
    assert traj.size == 10
    assert np.all(np.diff(traj) > -1e-12), (
        f"log-det dropped: trajectory = {traj}"
    )


def test_greedy_respects_budget_exactly():
    rng = np.random.default_rng(4)
    n_cand, K = 50, 5
    J = rng.standard_normal((n_cand, K))
    info = _mock_info_map(J, np.ones(n_cand), np.eye(K), r=K)
    res = greedy_sensor_selection(info, m_budget=12, objective="log_det")
    assert len(res["selected_indices"]) == 12
    assert res["layout"].n_sensors == 12
    # No duplicate selections
    assert len(set(res["selected_indices"])) == 12


def test_greedy_min_eigenvalue_objective_increases_or_holds():
    """The min-eigenvalue objective (E-optimal) is non-decreasing when
    every candidate has full-K Jacobian and we are below saturation."""
    rng = np.random.default_rng(5)
    n_cand, K = 40, 4
    # Rich candidates spanning all K directions
    J = rng.standard_normal((n_cand, K))
    info = _mock_info_map(J, np.ones(n_cand), np.eye(K), r=K)
    res = greedy_sensor_selection(
        info, m_budget=8, objective="min_eigenvalue",
        I_prior=np.eye(K) * 1e-6,
    )
    traj = res["objective_traj"]
    assert np.all(np.diff(traj) > -1e-12), (
        f"min-eigenvalue trajectory dropped: {traj}"
    )


# ── Greedy cannot push effective rank past true column-space rank ────────

def test_greedy_rank_invariant_on_rank_deficient_candidates():
    """When all candidate rows lie in a rank-2 subspace, the cumulative
    Fisher matrix is rank-2 no matter how many sensors are chosen."""
    rng = np.random.default_rng(6)
    K = 5
    # Random rank-2 row space embedded in R^K
    basis = np.linalg.qr(rng.standard_normal((K, 2)))[0]   # (K, 2)
    n_cand = 80
    coeffs = rng.standard_normal((n_cand, 2))
    J = coeffs @ basis.T                                   # (n_cand, K) rank 2
    info = _mock_info_map(J, np.ones(n_cand), np.eye(K), r=2)
    # Cannot run log_det greedy without a positive-definite I_prior, since
    # the Cholesky factor fails on the singular I after one selection.
    # Use a tiny prior so log_det stays finite.
    eps = 1e-6
    res = greedy_sensor_selection(
        info, m_budget=20, objective="log_det",
        I_prior=np.eye(K) * eps,
    )
    # Effective Fisher rank of the chosen sensors alone (subtract prior)
    I_data = res["I_final"] - np.eye(K) * eps
    spec = eigenspectrum_analysis(I_data, eps_rel=1e-8)
    assert spec.rank == 2, (
        f"Greedy must respect the rank-2 column space; got rank {spec.rank}"
    )
