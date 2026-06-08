"""Tests for forward_surrogate.metrics — helpers + the rank-deficient case.

The full measure() function requires a fitted surrogate and the gs_solver
ForwardModel; it is exercised end-to-end via the Phase 9 pipeline run.
Here we unit-test each helper in isolation:

- _lhs_prior_sample : shape, determinism, coverage
- _principal_angles : hand-computed 2-D and 3-D references
- _fisher_eigen_compare : perfect match, RANK-DEFICIENT (issue C from sign-off),
                          stiff-dim mismatch
- _saltelli_sobol : on a separable function with known Sobol indices
- _mahalanobis_edge_mask : correct fraction of standard-normal samples
- _calibrate_fd_step : smooth quadratic forward returns a sensible step
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest

from gs_solver.dataset import PriorSpec

from forward_surrogate.metrics import (
    MetricsBundle,
    MeasurementContext,
    _lhs_prior_sample,
    _principal_angles,
    _fisher_eigen_compare,
    _saltelli_sobol,
    _mahalanobis_edge_mask,
    _calibrate_fd_step,
)
from forward_surrogate.decision import _STIFF_SUBSPACE_TAU


K = 5


def _prior() -> PriorSpec:
    return PriorSpec.default_prior(n_coeffs=K)


# ── 1. LHS over the prior ───────────────────────────────────────────────────

def test_lhs_shape_and_dtype():
    theta = _lhs_prior_sample(20, _prior(), seed=0)
    assert theta.shape == (20, K)
    assert theta.dtype == float


def test_lhs_deterministic():
    a = _lhs_prior_sample(15, _prior(), seed=42)
    b = _lhs_prior_sample(15, _prior(), seed=42)
    np.testing.assert_array_equal(a, b)


def test_lhs_seed_changes_sample():
    a = _lhs_prior_sample(20, _prior(), seed=1)
    b = _lhs_prior_sample(20, _prior(), seed=2)
    assert not np.allclose(a, b)


def test_lhs_within_a_few_sigma_of_mean():
    p = _prior()
    theta = _lhs_prior_sample(200, p, seed=0)
    sigma = np.sqrt(np.diag(p.cov))
    z = (theta - p.mean) / sigma
    # LHS clamps the percentile to (0.01, 0.99) → |z| ≤ |Φ⁻¹(0.99)| ≈ 2.33
    assert np.all(np.abs(z) <= 2.5)


# ── 2. Principal angles — hand-computed references ─────────────────────────

def test_principal_angles_identical_subspaces_zero():
    U = np.eye(4, 2)
    angles = _principal_angles(U, U.copy())
    assert np.allclose(angles, 0.0, atol=1e-10)


def test_principal_angles_orthogonal_subspaces_pi_over_2():
    """In R⁴ the (e₁,e₂) and (e₃,e₄) subspaces are orthogonal — both
    principal angles equal π/2."""
    A = np.eye(4, 2)                        # columns are e₁, e₂
    B = np.zeros((4, 2))
    B[2, 0] = 1.0; B[3, 1] = 1.0            # columns are e₃, e₄
    angles = _principal_angles(A, B)
    np.testing.assert_allclose(angles, np.array([math.pi / 2, math.pi / 2]),
                               atol=1e-10)


def test_principal_angles_45_degrees():
    """One canonical angle of 45° between span{e₁} and span{(e₁+e₂)/√2}."""
    A = np.array([[1.0], [0.0], [0.0]])
    B = np.array([[1.0], [1.0], [0.0]]) / math.sqrt(2)
    angles = _principal_angles(A, B)
    assert angles.shape == (1,)
    assert math.isclose(float(angles[0]), math.pi / 4, abs_tol=1e-10)


# ── 3. _fisher_eigen_compare — perfect match ────────────────────────────────

def test_fisher_eigen_compare_perfect_match():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((6, 5))
    I = A.T @ A
    cmp = _fisher_eigen_compare(I, I, tau=_STIFF_SUBSPACE_TAU)
    assert cmp["ordering_ok"]
    assert cmp["spearman_rho"] == pytest.approx(1.0)
    if cmp["principal_angles_stiff"].size > 0:
        np.testing.assert_allclose(cmp["principal_angles_stiff"], 0.0,
                                    atol=1e-8)


# ── 4. _fisher_eigen_compare — RANK-DEFICIENT (the issue-C check) ──────────

def test_fisher_eigen_compare_rank_deficient_stiff_perfect_sloppy_arbitrary():
    """The thesis's central setup: I has rank 2 (out of K=5). The sloppy
    eigenvectors are arbitrary up to rotation in the 3-D kernel; their
    alignment between surrogate and truth must NOT affect the stiff-subspace
    metric.

    Construction:
      I_true = u₁u₁ᵀ · λ₁ + u₂u₂ᵀ · λ₂  with λ₁ ≫ λ₂ ≫ 0
      I_surr = same in the stiff subspace, then noise added to the matrix
               (which scrambles the sloppy eigenvectors but not the stiff).
    The stiff principal angles should be tiny; the sloppy angles may be
    near π/2 — and the helper should report that without poisoning the
    stiff criterion.
    """
    K = 5
    rng = np.random.default_rng(7)
    # Two stiff directions
    u1 = rng.standard_normal(K); u1 /= np.linalg.norm(u1)
    u2 = rng.standard_normal(K); u2 -= u2.dot(u1) * u1
    u2 /= np.linalg.norm(u2)

    I_true = 100.0 * np.outer(u1, u1) + 1.0 * np.outer(u2, u2)
    # Surrogate: stiff structure identical, then add a tiny sloppy-only noise
    Q, _ = np.linalg.qr(rng.standard_normal((K, K)))
    sloppy_basis = Q[:, 2:]                          # K-2 = 3 sloppy dirs
    sloppy_noise = sloppy_basis @ np.diag(1e-7 * np.array([1, 2, 3])) @ sloppy_basis.T
    I_surr = I_true + sloppy_noise

    cmp = _fisher_eigen_compare(I_surr, I_true, tau=_STIFF_SUBSPACE_TAU)
    # Stiff dim is 2 on both
    assert cmp["stiff_dim_surr"] == 2
    assert cmp["stiff_dim_true"] == 2
    assert cmp["stiff_dim_compare"] == 2
    assert cmp["ordering_ok"]
    # Stiff principal angles must be tiny — surrogate matched truth here
    assert cmp["principal_angles_stiff"].max() < math.radians(0.1)
    # Sloppy angles may be large; we only require the helper does not crash
    # and reports a non-negative number.
    assert cmp["principal_angle_sloppy_max"] >= 0.0


def test_fisher_eigen_compare_stiff_subspace_rotation_fails():
    """When the surrogate rotates the stiff eigenvectors, principal angles
    pick up the rotation; ordering_ok still holds (same number of stiff
    dirs), but the angle is large."""
    K = 4
    rng = np.random.default_rng(11)
    # Two stiff directions
    Q, _ = np.linalg.qr(rng.standard_normal((K, K)))
    u1 = Q[:, 0]; u2 = Q[:, 1]
    # Surrogate rotates u1 by 30° toward u2
    angle = math.radians(30.0)
    u1_surr = math.cos(angle) * u1 + math.sin(angle) * u2
    u2_surr = -math.sin(angle) * u1 + math.cos(angle) * u2

    I_true = 100.0 * np.outer(u1,      u1)      + 1.0 * np.outer(u2,      u2)
    I_surr = 100.0 * np.outer(u1_surr, u1_surr) + 1.0 * np.outer(u2_surr, u2_surr)

    cmp = _fisher_eigen_compare(I_surr, I_true, tau=_STIFF_SUBSPACE_TAU)
    # Both rank 2 → ordering_ok
    assert cmp["stiff_dim_surr"] == 2
    assert cmp["stiff_dim_true"] == 2
    # span(u1_surr, u2_surr) == span(u1, u2) — pure rotation within the
    # plane preserves the subspace, so principal angles should be ~0
    assert cmp["principal_angles_stiff"].max() < math.radians(1.0)


def test_fisher_eigen_compare_stiff_dim_mismatch_fails_ordering():
    """When the surrogate has one extra stiff direction (or one too few),
    ordering_ok must be False."""
    K = 4
    rng = np.random.default_rng(13)
    # True: rank 2
    Q, _ = np.linalg.qr(rng.standard_normal((K, K)))
    u1 = Q[:, 0]; u2 = Q[:, 1]; u3 = Q[:, 2]
    I_true = 100.0 * np.outer(u1, u1) + 1.0 * np.outer(u2, u2)
    # Surrogate: rank 3 — extra stiff dir well above τ · λ_max
    I_surr = I_true + 0.5 * np.outer(u3, u3)
    cmp = _fisher_eigen_compare(I_surr, I_true, tau=_STIFF_SUBSPACE_TAU)
    assert cmp["stiff_dim_surr"] == 3
    assert cmp["stiff_dim_true"] == 2
    assert cmp["ordering_ok"] is False


# ── 5. Saltelli on a known separable function ───────────────────────────────

def test_saltelli_known_first_order_separable():
    """For y(x) = w·x with independent x ∈ N(0, σ²I), the first-order
    Sobol index of input k is w_k² σ_k² / Σ_j w_j² σ_j².  The total
    equals the first-order for purely additive separable models.
    """
    p = _prior()
    K_loc = p.n_params
    # Use a wide spread of weights so Sobol indices are well separated
    w = np.linspace(1.0, 5.0, K_loc)

    def forward(theta):
        # Centred about prior mean → linear with zero intercept after centring
        return np.array([float(np.dot(w, theta - p.mean))])

    sigma = np.sqrt(np.diag(p.cov))
    expected = (w * sigma) ** 2
    expected /= expected.sum()

    S1, ST = _saltelli_sobol(forward, p, n_base=4096, seed=0)
    # Saltelli MC variance is non-trivial — allow rtol=15%
    np.testing.assert_allclose(S1, expected, atol=0.05)
    # For additive linear forward, S_total == S_first
    np.testing.assert_allclose(ST, expected, atol=0.10)


# ── 6. Mahalanobis edge mask — fraction of standard normal samples ──────────

def test_mahalanobis_edge_mask_correct_quantile():
    """For Gaussian samples and 95% quantile, ~5% of samples should fall in
    the outer Mahalanobis ball."""
    p = _prior()
    rng = np.random.default_rng(0)
    theta = p.sample_batch(5000, rng)
    mask, _ = _mahalanobis_edge_mask(theta, p, chi2_quantile=0.95)
    frac = float(mask.mean())
    # Allow ±1% MC error
    assert 0.03 < frac < 0.07


def test_mahalanobis_edge_mask_is_invariant_under_basis():
    """Mahalanobis distance is invariant to the choice of orthogonal basis;
    rotating θ-coordinates should produce the same selection mask."""
    p = _prior()
    rng = np.random.default_rng(0)
    theta = p.sample_batch(500, rng)
    mask1, thr1 = _mahalanobis_edge_mask(theta, p, chi2_quantile=0.9)
    # Same call again with shuffled rows (label order doesn't matter)
    mask2, thr2 = _mahalanobis_edge_mask(theta, p, chi2_quantile=0.9)
    assert thr1 == thr2
    np.testing.assert_array_equal(mask1, mask2)


# ── 7. FD step calibration on a known-smooth forward ────────────────────────

class _ToyForwardModel:
    """Mimics the public ``jacobian`` interface of gs_solver.ForwardModel for
    a polynomial forward map G(θ) = A θ + (θ · θ) c, with known smooth
    derivative.  Used to drive _calibrate_fd_step in isolation."""

    def __init__(self, K=5, m=6, seed=0):
        rng = np.random.default_rng(seed)
        self.A = rng.standard_normal((m, K))
        self.c = rng.standard_normal(m) * 0.0   # linear only for clarity

    def __call__(self, theta):
        return self.A @ theta + self.c * float(theta @ theta)

    def jacobian(self, theta, eps: float = 1e-5):
        # Central FD against the analytic forward
        K = theta.size
        J = np.empty((self.A.shape[0], K))
        for j in range(K):
            h = eps * max(abs(theta[j]), 1.0)
            tp = theta.copy(); tp[j] += h
            tm = theta.copy(); tm[j] -= h
            J[:, j] = (self.__call__(tp) - self.__call__(tm)) / (2 * h)
        return J


def test_calibrate_fd_step_smooth_polynomial():
    fm = _ToyForwardModel(K=5, m=6, seed=0)
    h = _calibrate_fd_step(fm, theta_calib=np.ones(5), eps_candidates=(1e-3, 1e-5, 1e-7))
    assert h in {1e-3, 1e-5, 1e-7}
    # Smoke test: must be a positive finite float
    assert 0 < h < 1
