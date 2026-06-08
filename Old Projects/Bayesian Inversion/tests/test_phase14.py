"""Tests for the Phase 14 driver helpers (SBC + OED cross-check).

These tests defend the pure-math invariants of the SBC machinery and
the OED-projection helper, using toy data so neither NUTS nor the GS
solver is in the loop:

  - compute_sbc_ranks: rank is 0 when θ* is below every sample, L_thin
    when it is above every sample, and matches the analytical count
    when it falls in the middle.
  - sbc_chi2_uniformity: uniform synthetic ranks yield a large p-value;
    biased synthetic ranks (concentrated in one bin) yield a small one.
  - map_and_laplace_through_true_solver: posterior covariance is SPD;
    posterior mean is finite (linear toy model).
  - oed_laplace_crosscheck consistency: on a linear toy where the two
    "layouts" have identical column space, the empirical narrowing
    ratios equal 1 to within round-off and match the CR prediction.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Make run_phase14 importable
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "Bayesian Inversion" / "scripts"))

from run_phase14 import (              # noqa: E402
    compute_sbc_ranks,
    sbc_chi2_uniformity,
    map_and_laplace_through_true_solver as _map_lap,
)


# ── compute_sbc_ranks ─────────────────────────────────────────────────

def test_sbc_ranks_extremes():
    """θ* below all samples → rank 0; above all samples → rank L_thin."""
    L = 50
    n_samples = 100
    K = 3
    rng = np.random.default_rng(0)
    samples = rng.uniform(0, 1, size=(n_samples, K))
    # θ* below the min of every sample
    theta_low = samples.min(axis=0) - 0.1
    ranks_low = compute_sbc_ranks(samples, theta_low, L_thin=L)
    assert np.all(ranks_low == 0), f"expected all zeros, got {ranks_low}"
    # θ* above the max
    theta_high = samples.max(axis=0) + 0.1
    ranks_high = compute_sbc_ranks(samples, theta_high, L_thin=L)
    assert np.all(ranks_high == L), f"expected all {L}, got {ranks_high}"


def test_sbc_ranks_known_count():
    """Construct samples with a known count below θ* and verify."""
    L = 10
    n_samples = 100      # stride = 10
    K = 2
    samples = np.zeros((n_samples, K))
    # Make every 10th sample equal to its index (0, 10, 20, ..., 90).
    # After thinning every 10th, we get [0, 10, 20, ..., 90].  Take first L=10.
    samples[:, 0] = np.arange(n_samples)
    samples[:, 1] = np.arange(n_samples)
    theta_star = np.array([35.5, 75.5])
    # Thinned samples for param 0 are [0,10,20,30,40,50,60,70,80,90] → 4 < 35.5
    # Thinned samples for param 1: 8 < 75.5
    ranks = compute_sbc_ranks(samples, theta_star, L_thin=L)
    assert ranks[0] == 4, f"expected 4, got {ranks[0]}"
    assert ranks[1] == 8, f"expected 8, got {ranks[1]}"


def test_sbc_ranks_thin_too_large_raises():
    """L_thin > n_samples must raise."""
    samples = np.zeros((10, 2))
    with pytest.raises(ValueError):
        compute_sbc_ranks(samples, np.zeros(2), L_thin=100)


# ── sbc_chi2_uniformity ──────────────────────────────────────────────

def test_chi2_uniform_passes():
    """Synthetic uniform ranks → high p-value."""
    rng = np.random.default_rng(1)
    L = 100; N = 500; K = 3
    ranks = rng.integers(0, L + 1, size=(N, K))
    chi2, pvals, dof = sbc_chi2_uniformity(ranks, L_thin=L, n_bins=20)
    # All p > 0.01 with overwhelming probability for true uniform data
    assert np.all(pvals > 0.01), f"uniform data flagged: p = {pvals}"
    assert chi2.shape == (K,)
    assert np.all(dof == 19)


def test_chi2_biased_fails():
    """All ranks in one bin → near-zero p-value."""
    L = 100; N = 200; K = 1
    ranks = np.zeros((N, K), dtype=int)            # all ranks = 0
    chi2, pvals, dof = sbc_chi2_uniformity(ranks, L_thin=L, n_bins=20)
    assert pvals[0] < 1e-10, f"biased data not flagged: p = {pvals[0]}"
    assert chi2[0] > 100   # huge chi-sq


# ── map_and_laplace_through_true_solver ───────────────────────────────

class _LinearFM:
    """Toy linear ForwardModel-like object: y = A @ theta."""
    def __init__(self, A, grid=None):
        self.A = np.asarray(A, dtype=float)
        self._n_params = A.shape[1]
        self._n_obs    = A.shape[0]
        self.solver = type("S", (), {"grid": grid})()
    def __call__(self, theta):
        return self.A @ np.asarray(theta, dtype=float)
    def jacobian(self, theta, eps=1e-5):
        return self.A.copy()
    @property
    def n_params(self): return self._n_params
    @property
    def n_obs(self):    return self._n_obs


def test_map_laplace_linear_recovers_truth():
    """Linear forward + Gaussian prior + Gaussian likelihood ⇒ MAP at the
    analytical maximum, Sigma_post = (A^T Sigma^-1 A + C0^-1)^-1, SPD."""
    rng = np.random.default_rng(2)
    K = 3; m = 10
    A = rng.standard_normal((m, K))
    theta_true = np.array([1.0, -0.5, 2.0])
    sigma = np.ones(m) * 0.1
    y_obs = A @ theta_true + rng.standard_normal(m) * sigma

    from gs_solver.dataset import PriorSpec
    prior = PriorSpec(
        mean=np.zeros(K), cov=np.eye(K) * 10.0,
        cov_inv=np.eye(K) * 0.1,
        bounds=(-np.ones(K) * 100, np.ones(K) * 100),
    )
    fm = _LinearFM(A)
    res = _map_lap(fm, prior, y_obs, sigma, verbose=False)

    # Analytical posterior: Sigma_post = (A^T A / sigma^2 + 0.1 I)^-1
    expected_Sigma = np.linalg.inv(A.T @ A / 0.01 + 0.1 * np.eye(K))
    expected_mean  = expected_Sigma @ (A.T @ y_obs / 0.01)

    assert np.allclose(res["Sigma_post"], expected_Sigma, atol=1e-6)
    assert np.allclose(res["theta_map"], expected_mean, atol=5e-3)
    # SPD
    w = np.linalg.eigvalsh(res["Sigma_post"])
    assert np.all(w > 0)


# ── oed_laplace_crosscheck: linear identical-layout sanity check ──────

def test_oed_crosscheck_identical_layouts_give_ratio_one():
    """If the two 'layouts' are identical, the empirical narrowing must
    be 1 (no change) and the predicted narrowing must also be 1, by
    construction."""
    rng = np.random.default_rng(3)
    K = 3; m = 8
    A = rng.standard_normal((m, K))
    A[:, -1] *= 1e-3                        # one near-null direction

    from gs_solver.diagnostics import SensorLayout
    from gs_solver.config import DiagnosticConfig
    from gs_solver.dataset import PriorSpec
    from run_phase14 import oed_laplace_crosscheck

    sigma = np.ones(m) * 0.1
    prior = PriorSpec(
        mean=np.ones(K), cov=np.eye(K),
        cov_inv=np.eye(K),
        bounds=(-np.ones(K) * 100, np.ones(K) * 100),
    )
    # Identical layouts (mixed BR/flux to satisfy DiagnosticConfig
    # constraints); types match the helper's expectations.
    R = np.linspace(5.0, 8.0, m)
    Z = np.zeros(m)
    types = ["BR"] * (m - 1) + ["flux"]
    layout = SensorLayout(R=R, Z=Z, types=types)
    diag_cfg = DiagnosticConfig(
        n_bprobes=m - 1, n_flux_loops=1, probe_psinorm=0.85,
        noise_level=0.01, noise_floor_B=1e-4, noise_floor_psi=1e-3,
    )

    # fm_factory returns the SAME linear FM for both calls; the sensors
    # are encoded in A, not in the layout object (toy uses A directly).
    def fm_factory(layout_arg):
        return _LinearFM(A)

    out = oed_laplace_crosscheck(
        fm_factory, layout, layout,                # same layout twice
        prior, diag_cfg, seed=4, r_effective=2,
        verbose=False,
    )

    # Both empirical and predicted ratios should be exactly 1 for stiff
    # eigvecs (within floating-point round-off).
    assert np.allclose(out["narrowing_empirical"][:2], 1.0, atol=1e-6)
    assert np.allclose(out["narrowing_predicted"][:2], 1.0, atol=1e-6)
