"""Tests for the Phase 12 driver helpers.

These tests defend the three pure-math invariants the Phase 12 stress
tests rely on, using toy linear forward models so the GS solver does
not have to run:

- find_nonidentifiable_pair: a perturbation along the kernel of a
  rank-deficient linear A produces zero observation discrepancy
  (modulo floating-point); perturbing along a stiff direction
  produces non-zero discrepancy.
- posterior_vs_prior_projection: with a posterior cov constructed in
  the Fisher eigenvector basis, the stiff projections give the
  prescribed ratio and the sloppy projections give ratio ≈ 1.
- dense sensor sweep: rank is non-decreasing in m for nested
  sensor subsets of a fixed linear J.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Make run_phase12 importable
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "Bayesian Inversion" / "scripts"))

from run_phase12 import (              # noqa: E402
    find_nonidentifiable_pair,
    posterior_vs_prior_projection,
)
from gs_solver.identifiability import (
    compute_fisher_information,
    eigenspectrum_analysis,
)


# ── tiny linear forward model duck-typed as ForwardModel ───────────────────

class _LinearFM:
    """G(theta) = A @ theta.  Pretends to be a ForwardModel for callers
    that only use __call__ (find_nonidentifiable_pair does not call
    jacobian())."""
    def __init__(self, A: np.ndarray):
        self.A = np.asarray(A, dtype=float)
    def __call__(self, theta):
        return self.A @ np.asarray(theta, dtype=float)
    @property
    def n_params(self): return self.A.shape[1]
    @property
    def n_obs(self):    return self.A.shape[0]


# ── Task 2 helper: find_nonidentifiable_pair ───────────────────────────────

def test_find_nonidentifiable_pair_null_direction():
    """Linear A with explicit rank-2 column space, K=4.

    Two left-null parameter directions exist (the orthogonal complement
    of the row space of A).  Perturbing theta along such a direction
    leaves G(theta) = A theta unchanged; delta_y must therefore be
    exactly 0 (linear case, no nonlinearity).
    Perturbing along a row of A (a stiff direction) must produce non-zero
    delta_y.
    """
    rng = np.random.default_rng(0)
    K = 4
    m = 6
    # Build A with rank exactly 2: pick 2 orthonormal directions in θ-space
    # as the row span of A.
    U = np.linalg.qr(rng.standard_normal((K, K)))[0]
    A = np.zeros((m, K))
    A[0, :] = 5.0 * U[:, 0]                              # row aligned w/ stiff dir 0
    A[1, :] = 3.0 * U[:, 1]                              # row aligned w/ stiff dir 1
    # The kernel of A is span(U[:,2], U[:,3]).
    v_null  = U[:, 2]
    v_stiff = U[:, 0]

    fm = _LinearFM(A)
    theta_ref = np.array([1.0, 2.0, 3.0, 4.0])
    sigma = np.ones(m) * 0.1
    B = np.eye(4)                                        # identity profile basis

    # Along the null direction: delta_y must be ~0 at every alpha
    out_null = find_nonidentifiable_pair(
        fm, theta_ref, v_null, [0.01, 0.1, 1.0, 5.0], sigma, B,
    )
    assert np.all(out_null["delta_y"] < 1e-10), (
        f"Null-direction perturbation produced non-zero delta_y: "
        f"{out_null['delta_y']}"
    )
    # delta_j scales linearly with alpha
    assert np.all(np.diff(out_null["delta_j"]) > 0), (
        f"delta_j should grow with alpha, got {out_null['delta_j']}"
    )

    # Along the stiff direction: delta_y grows
    out_stiff = find_nonidentifiable_pair(
        fm, theta_ref, v_stiff, [0.01, 0.1, 1.0], sigma, B,
    )
    assert np.all(np.diff(out_stiff["delta_y"]) > 0), (
        f"Stiff-direction delta_y should grow, got {out_stiff['delta_y']}"
    )
    assert out_stiff["delta_y"][-1] > 1.0, (
        f"Stiff-direction at largest alpha should exceed noise floor, "
        f"got delta_y = {out_stiff['delta_y'][-1]}"
    )


def test_find_nonidentifiable_pair_rejects_zero_direction():
    """direction = 0 must raise — otherwise alpha_scale is meaningless."""
    fm = _LinearFM(np.eye(3))
    with pytest.raises(ValueError):
        find_nonidentifiable_pair(
            fm, np.ones(3), np.zeros(3), [0.1], np.ones(3) * 0.1, np.eye(3),
        )


# ── Task 3 helper: posterior_vs_prior_projection ───────────────────────────

def test_posterior_projection_stiff_sloppy():
    """Posterior cov = diag([0.01, 0.01, 1.0, 1.0]) in Fisher-eigvec basis,
    prior cov = I, eigenvectors = I, r = 2.

    Stiff projections (k=0, 1) should give ratio = 0.1; sloppy (k=2, 3)
    should give ratio = 1.0.
    """
    K = 4
    Sigma_post = np.diag([0.01, 0.01, 1.0, 1.0])
    C0         = np.eye(K)
    V          = np.eye(K)
    r = 2
    proj = posterior_vs_prior_projection(Sigma_post, C0, V, r)
    assert np.allclose(proj["ratio"][:r], 0.1, atol=1e-10), (
        f"Stiff ratios should be 0.1, got {proj['ratio'][:r]}"
    )
    assert np.allclose(proj["ratio"][r:], 1.0, atol=1e-10), (
        f"Sloppy ratios should be 1.0, got {proj['ratio'][r:]}"
    )
    assert np.isclose(proj["stiff_ratio_mean"], 0.1, atol=1e-10)
    assert np.isclose(proj["sloppy_ratio_mean"], 1.0, atol=1e-10)


def test_posterior_projection_shape_check():
    """Mismatched shapes raise."""
    Sp = np.eye(4); C0 = np.eye(4); V = np.eye(3)
    with pytest.raises(ValueError):
        posterior_vs_prior_projection(Sp, C0, V, r=1)


# ── Task 1 invariant: rank is non-decreasing in sensor count ──────────────

def test_dense_sensor_rank_nondecreasing():
    """For nested sensor subsets of a fixed J, rank(J_sub^T J_sub) is
    non-decreasing in |subset| — more measurements can never reduce
    identifiability."""
    rng = np.random.default_rng(42)
    K = 8
    # Construct J with true column-space rank 5 embedded in 8 parameters
    J = np.zeros((100, K))
    J[:, :5] = rng.standard_normal((100, 5))
    sigma = np.ones(100)
    subset_sizes = [10, 25, 50, 100]
    ranks = []
    for n in subset_sizes:
        J_sub = J[:n, :]
        sig_sub = sigma[:n]
        I = compute_fisher_information(J_sub, 1.0 / (sig_sub * sig_sub))
        spec = eigenspectrum_analysis(I, eps_rel=1e-8)
        ranks.append(spec.rank)
    assert all(b >= a for a, b in zip(ranks, ranks[1:])), (
        f"Rank should be non-decreasing in m, got {ranks}"
    )
    # With 100 samples of a rank-5 column space, the final rank should hit 5
    assert ranks[-1] == 5, f"Final rank should saturate at 5, got {ranks[-1]}"
