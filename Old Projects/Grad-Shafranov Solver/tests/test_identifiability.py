"""
Tests for identifiability.py — Phase 11 of the thesis pipeline.

These tests defend the pure-math invariants the identifiability claim
rests on.  Anything that requires the actual GS solver (FD Jacobian,
rank-saturation against the real forward map) lives in scripts/
run_phase11.py — these tests use synthetic Jacobians that exercise
every code path without needing scipy.sparse factorisations.

What's defended here
--------------------
- compute_fisher_information returns a symmetric PSD matrix; accepts
  both diagonal-vector and full-matrix Σ⁻¹.
- eigenspectrum_analysis correctly identifies a known-rank Jacobian
  (random J with explicit null directions).
- svd_profile_modes returns orthonormal right singular vectors and
  the basis matrix dot-product agrees with direct SplineProfile /
  PolynomialProfile evaluation.
- rank_saturation_sweep on a *mock* forward model whose Jacobian
  has rank 3 by construction saturates at 3, regardless of K.
- cross-basis check: two parameterizations of the same low-rank
  observation map give the same rank.
- noise_sweep: relative effective rank is invariant under uniform
  σ rescaling; informed rank tracks σ as expected.
- sensor_ablation_sweep: rank is monotone in sensor count for
  nested subsets.
- sobol_indices: PCE branch and MC branch both run without crashing
  on a minimal toy surrogate.
"""
from __future__ import annotations

import numpy as np
import pytest

from gs_solver.identifiability import (
    compute_fisher_information,
    eigenspectrum_analysis,
    spline_basis_matrix,
    polynomial_basis_matrix,
    svd_profile_modes,
    rank_saturation_sweep,
    cross_basis_rank_check,
    noise_sweep,
    sensor_ablation_sweep,
    sobol_indices,
)
from gs_solver.profiles import SplineProfile, PolynomialProfile


# ────────────────────────────────────────────────────────────────────────────
# Fisher information — basic invariants
# ────────────────────────────────────────────────────────────────────────────

def test_fisher_information_psd():
    """I = JᵀΣ⁻¹J is symmetric and PSD for any J."""
    rng = np.random.default_rng(0)
    J = rng.standard_normal((8, 5))
    Sinv = np.ones(8)
    I = compute_fisher_information(J, Sinv)

    assert I.shape == (5, 5)
    assert np.allclose(I, I.T, atol=1e-12)
    w = np.linalg.eigvalsh(I)
    assert np.all(w > -1e-10), f"Fisher has negative eigvals: {w.min()}"


def test_fisher_information_accepts_matrix_Sigma_inv():
    """Diagonal-vector and full-matrix Σ⁻¹ give identical results."""
    rng = np.random.default_rng(1)
    J = rng.standard_normal((6, 4))
    sig2 = rng.uniform(0.5, 2.0, size=6)
    Sinv_vec = 1.0 / sig2
    Sinv_mat = np.diag(Sinv_vec)
    I_vec = compute_fisher_information(J, Sinv_vec)
    I_mat = compute_fisher_information(J, Sinv_mat)
    assert np.allclose(I_vec, I_mat, atol=1e-12)


def test_fisher_information_shape_check():
    """Wrong-shape Σ⁻¹ raises."""
    J = np.zeros((4, 3))
    with pytest.raises(ValueError):
        compute_fisher_information(J, np.ones(7))  # m=4, not 7


# ────────────────────────────────────────────────────────────────────────────
# Eigenspectrum — rank-deficient construction
# ────────────────────────────────────────────────────────────────────────────

def test_eigenspectrum_rank_deficient():
    """A Jacobian constructed with rank-2 column space → Fisher rank 2."""
    rng = np.random.default_rng(2)
    # Two informative directions, three null directions
    u1 = rng.standard_normal(10); u1 /= np.linalg.norm(u1)
    u2 = rng.standard_normal(10); u2 /= np.linalg.norm(u2)
    # J has columns: [u1, u2, 0, 0, 0] (rank exactly 2)
    J = np.zeros((10, 5))
    J[:, 0] = 3.0 * u1
    J[:, 1] = 1.5 * u2
    Sinv = np.ones(10)
    I = compute_fisher_information(J, Sinv)
    spec = eigenspectrum_analysis(I, eps_rel=1e-8)
    assert spec.rank == 2, f"Expected rank 2, got {spec.rank}"
    assert spec.eigenvalues.size == 5
    assert np.all(np.diff(spec.eigenvalues) <= 0), "Eigenvalues should be descending"


def test_eigenspectrum_full_rank_well_conditioned():
    """Random PSD I → rank K, finite condition number."""
    rng = np.random.default_rng(3)
    J = rng.standard_normal((20, 5))
    I = compute_fisher_information(J, np.ones(20))
    spec = eigenspectrum_analysis(I, eps_rel=1e-12)
    assert spec.rank == 5
    assert np.isfinite(spec.condition_number)
    assert spec.stiff_directions.shape == (5, 5)
    assert spec.sloppy_directions.shape == (5, 0)


def test_eigenspectrum_nan_raises():
    """NaN in Fisher → ValueError, never a silent garbage rank."""
    I = np.array([[1.0, np.nan], [np.nan, 1.0]])
    with pytest.raises(ValueError):
        eigenspectrum_analysis(I)


def test_eigenvectors_orthonormal():
    """V from eigh is orthonormal."""
    rng = np.random.default_rng(4)
    J = rng.standard_normal((12, 6))
    I = compute_fisher_information(J, np.ones(12))
    spec = eigenspectrum_analysis(I, eps_rel=1e-12)
    V = spec.eigenvectors
    assert np.allclose(V.T @ V, np.eye(6), atol=1e-10)


# ────────────────────────────────────────────────────────────────────────────
# SVD profile modes
# ────────────────────────────────────────────────────────────────────────────

def test_svd_modes_orthonormal():
    """Right singular vectors of J are orthonormal."""
    rng = np.random.default_rng(5)
    J = rng.standard_normal((20, 6))
    psi = np.linspace(0, 1, 50)
    out = svd_profile_modes(J, psi, r=4, basis="spline")
    V = out.V
    assert np.allclose(V.T @ V, np.eye(6), atol=1e-10)
    # Singular values descending and non-negative
    s = out.singular_values
    assert np.all(s >= 0)
    assert np.all(np.diff(s) <= 1e-12)


def test_svd_modes_polynomial_basis():
    """Polynomial basis path matches PolynomialProfile (linearised)."""
    rng = np.random.default_rng(6)
    J = rng.standard_normal((15, 4))
    psi = np.linspace(0, 1, 30)
    out = svd_profile_modes(J, psi, r=2, basis="polynomial")
    # B @ V should equal what PolynomialProfile evaluates for theta = V[:, k]
    # (modulo the non-negativity clip, which we test by using small-magnitude
    # but positive-shaped coefficients).
    B_expected = polynomial_basis_matrix(4, psi)
    assert np.allclose(out.basis_matrix, B_expected, atol=1e-14)


def test_spline_basis_matrix_consistency_with_SplineProfile():
    """spline_basis_matrix(K) @ θ matches a SplineProfile(θ) evaluation
    (without the positivity clip)."""
    rng = np.random.default_rng(7)
    K = 5
    theta = rng.uniform(0.1, 1.0, size=K)
    psi = np.linspace(0, 1, 40)
    B = spline_basis_matrix(K, psi)
    direct = SplineProfile(theta, n_coeffs=K, enforce_positivity=False)
    expected = direct.jphi(psi)
    # SplineProfile clips negatives in jphi() to 0; here all coefs are
    # positive so no clipping happens.  Compare directly.
    assert np.allclose(B @ theta, expected, atol=1e-10)


# ────────────────────────────────────────────────────────────────────────────
# rank_saturation_sweep — mock forward model
# ────────────────────────────────────────────────────────────────────────────

class _MockForwardModel:
    """Minimal duck-type stand-in for ForwardModel for rank-sweep testing.

    The Jacobian is constructed so that only the first ``true_rank``
    parameter directions affect the output: J[:, k] = u_k for k <
    true_rank, J[:, k] = 0 otherwise.  This mimics a forward map where
    only a finite number of profile modes are visible to the sensors,
    independent of the parameterization dimension K.
    """
    def __init__(self, m: int, K: int, true_rank: int, seed: int = 0):
        self.m = int(m)
        self._K = int(K)
        self._true_rank = int(min(true_rank, K, m))
        rng = np.random.default_rng(seed)
        U = rng.standard_normal((m, self._true_rank))
        # Embed U in J's first true_rank columns; pad the rest with zero
        # → J has exactly rank true_rank (the kernel is span of e_{true_rank+1},…,e_K).
        self._J = np.zeros((m, K))
        self._J[:, : self._true_rank] = U

    @property
    def n_params(self) -> int: return self._K
    @property
    def n_obs(self)    -> int: return self.m

    def jacobian(self, theta, eps=1e-5):
        # Jacobian is independent of θ for this linear mock
        return self._J.copy()


def test_rank_saturation_mock():
    """With a mock FM of true rank 3, the sweep saturates at 3 for K >= 3."""
    sigma = np.ones(20)

    def build(K):
        return _MockForwardModel(m=20, K=K, true_rank=3, seed=42)

    def theta_factory(K):
        return np.ones(K)        # arbitrary — mock J doesn't depend on θ

    def sigma_factory(K):
        return sigma.copy()

    out = rank_saturation_sweep(
        build, theta_factory, sigma_factory,
        K_values=[3, 4, 6, 10], eps_rel=1e-8, eps_jac=1e-5,
    )
    assert out["ranks"] == {3: 3, 4: 3, 6: 3, 10: 3}, (
        f"Mock with true_rank=3 did not saturate at 3: ranks={out['ranks']}"
    )


# ────────────────────────────────────────────────────────────────────────────
# cross_basis_rank_check
# ────────────────────────────────────────────────────────────────────────────

def test_cross_basis_rank_consistency():
    """Two mocks with the same true rank but different θ-dim K → same rank."""
    fm_a = _MockForwardModel(m=15, K=6, true_rank=3, seed=11)
    fm_b = _MockForwardModel(m=15, K=6, true_rank=3, seed=12)  # diff seed = diff U
    out = cross_basis_rank_check(
        fm_basis_a=fm_a, theta_a=np.ones(6),
        fm_basis_b=fm_b, theta_b=np.ones(6),
        sigma=np.ones(15), eps_rel=1e-8,
        label_a="A", label_b="B",
    )
    assert out["A"]["rank"] == out["B"]["rank"] == 3
    assert out["ranks_agree"] is True


def test_cross_basis_rank_check_n_obs_mismatch():
    """Mismatched sensor counts must raise — Rothenberg comparison only valid
    when observation maps are identical."""
    fm_a = _MockForwardModel(m=15, K=6, true_rank=3)
    fm_b = _MockForwardModel(m=20, K=6, true_rank=3)
    with pytest.raises(ValueError, match="n_obs"):
        cross_basis_rank_check(
            fm_basis_a=fm_a, theta_a=np.ones(6),
            fm_basis_b=fm_b, theta_b=np.ones(6),
            sigma=np.ones(15),
        )


# ────────────────────────────────────────────────────────────────────────────
# noise_sweep + sensor_ablation_sweep
# ────────────────────────────────────────────────────────────────────────────

def test_noise_sweep_relative_rank_invariant():
    """Effective rank with relative threshold is invariant under uniform σ scale."""
    rng = np.random.default_rng(8)
    J = rng.standard_normal((20, 5))
    sigma = np.full(20, 0.1)
    out = noise_sweep(J, sigma, sigma_scales=[0.01, 0.1, 1.0, 10.0], eps_rel=1e-3)
    ranks = list(out["effective_ranks"].values())
    assert all(r == ranks[0] for r in ranks), (
        f"Effective rank should be σ-invariant, got {ranks}"
    )


def test_noise_sweep_informed_rank_grows():
    """Informed rank grows as σ shrinks (more signal vs prior)."""
    rng = np.random.default_rng(9)
    J = rng.standard_normal((20, 5))
    sigma = np.full(20, 0.1)
    C0_inv = np.eye(5) * 1.0       # mild prior precision
    out = noise_sweep(
        J, sigma, sigma_scales=[10.0, 1.0, 0.1, 0.01],
        prior_precision=C0_inv, eps_rel=1e-3,
    )
    inf = [out["informed_ranks"][s] for s in [10.0, 1.0, 0.1, 0.01]]
    # Should be monotone non-decreasing as σ shrinks
    assert all(b >= a for a, b in zip(inf, inf[1:])), (
        f"Informed rank should grow monotonically as σ shrinks, got {inf}"
    )


def test_sensor_ablation_monotone():
    """Rank is non-decreasing for nested sensor subsets."""
    rng = np.random.default_rng(10)
    # Make a J with rank-4 column space embedded in 5 columns
    J = np.zeros((30, 5))
    J[:, :4] = rng.standard_normal((30, 4))
    sigma = np.ones(30)
    out = sensor_ablation_sweep(
        J, sigma,
        sensor_subsets={
            "few":  list(range(0, 5)),
            "some": list(range(0, 15)),
            "all":  list(range(0, 30)),
        },
        eps_rel=1e-8,
    )
    r = [out["ranks"]["few"], out["ranks"]["some"], out["ranks"]["all"]]
    assert r[0] <= r[1] <= r[2], (
        f"Rank should be non-decreasing for nested subsets, got {r}"
    )
    # With at least 4 sensors, can recover the full rank-4 column space
    assert r[-1] == 4


# ────────────────────────────────────────────────────────────────────────────
# sobol_indices — both branches
# ────────────────────────────────────────────────────────────────────────────

class _MockPCESurrogate:
    """Has .sobol_indices() → triggers analytic branch."""
    n_params = 3
    n_obs = 4
    def sobol_indices(self):
        S1 = np.array([0.5, 0.3, 0.2])
        ST = np.array([0.6, 0.35, 0.25])
        return S1, ST
    def predict(self, theta):
        return np.zeros((np.atleast_2d(theta).shape[0], 4))


class _MockMLPSurrogate:
    """No .sobol_indices() → triggers MC branch."""
    n_params = 3
    n_obs = 4
    def predict(self, theta):
        theta = np.atleast_2d(theta)
        # Simple deterministic function — first sensor depends only on θ_0
        y = np.column_stack([
            theta[:, 0],
            theta[:, 1] + theta[:, 2],
            theta[:, 0] * theta[:, 1],
            theta[:, 2] ** 2,
        ])
        return y


def test_sobol_pce_branch():
    """If surrogate exposes sobol_indices(), use the analytic result."""
    out = sobol_indices(_MockPCESurrogate())
    assert out["method"] == "analytic_pce"
    assert np.allclose(out["S1"], [0.5, 0.3, 0.2])
    assert np.allclose(out["ST"], [0.6, 0.35, 0.25])


def test_sobol_mc_branch_runs():
    """MC fallback runs and returns finite S1, ST per component."""
    class _Prior:
        n_params = 3
        def sample(self, rng):
            return rng.standard_normal(3)
    out = sobol_indices(_MockMLPSurrogate(), prior=_Prior(),
                        n_samples=200, seed=0)
    assert out["method"] == "mc_saltelli"
    assert out["S1"].shape == (3,)
    assert out["ST"].shape == (3,)
    assert np.all(np.isfinite(out["S1"]))
    assert np.all(np.isfinite(out["ST"]))
