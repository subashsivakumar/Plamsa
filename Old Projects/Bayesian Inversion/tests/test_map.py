"""Tests for map_estimate — L-BFGS MAP on closed-form Gaussian cases."""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from bayesian_inversion import _config  # noqa: F401
from bayesian_inversion.map_estimate import find_map


# ── 1. Closed-form scalar Gaussian (K=1) ────────────────────────────────────

def test_map_closed_form_scalar_gaussian():
    """For G(θ) = aθ, y_obs = b, prior θ~N(μ₀, τ²), noise σ²,
    the posterior is Gaussian with mean
        μ_post = (a·b/σ² + μ₀/τ²) / (a²/σ² + 1/τ²).
    """
    a = 2.0
    b = 3.0
    sigma = 0.5
    mu0 = 0.0
    tau = 1.0

    def log_posterior(theta):
        t = theta[0]
        resid = b - a * t
        return -0.5 * (resid * resid) / (sigma * sigma) \
               -0.5 * (t - mu0) ** 2 / (tau * tau)

    mu_post_expected = (a * b / sigma**2 + mu0 / tau**2) / (a**2 / sigma**2 + 1 / tau**2)

    theta_map, info = find_map(log_posterior, jnp.zeros(1), max_iter=2000, tol=1e-10)
    assert info["converged"]
    np.testing.assert_allclose(float(theta_map[0]), mu_post_expected, atol=1e-5)


# ── 2. Closed-form multivariate Gaussian (K=3) ──────────────────────────────

def test_map_closed_form_multivariate_gaussian():
    """For G(θ) = Aθ, y_obs = y0, prior N(μ₀, C₀), noise diag(σ²),
    the posterior is Gaussian with mean
        μ_post = (AᵀΣ⁻¹A + C₀⁻¹)⁻¹ (AᵀΣ⁻¹y0 + C₀⁻¹μ₀).
    """
    K, M = 3, 5
    rng = np.random.default_rng(0)
    A    = rng.standard_normal((M, K))
    y0   = rng.standard_normal(M)
    sigma = np.full(M, 0.3)
    mu0   = np.ones(K) * 2.0
    C0    = 0.5 * np.eye(K) + 0.1 * np.ones((K, K))    # not diagonal — fine for test
    C0_inv = np.linalg.inv(C0)
    Sigma_inv = np.diag(1.0 / (sigma ** 2))

    A_j  = jnp.asarray(A, dtype=jnp.float64)
    y0_j = jnp.asarray(y0, dtype=jnp.float64)
    s_j  = jnp.asarray(sigma, dtype=jnp.float64)
    mu_j = jnp.asarray(mu0, dtype=jnp.float64)
    Ci_j = jnp.asarray(C0_inv, dtype=jnp.float64)

    def log_posterior(theta):
        resid = y0_j - A_j @ theta
        d     = theta - mu_j
        return -0.5 * jnp.sum(resid * resid / (s_j * s_j)) \
               - 0.5 * jnp.dot(d, Ci_j @ d)

    H_post   = A.T @ Sigma_inv @ A + C0_inv
    rhs      = A.T @ Sigma_inv @ y0 + C0_inv @ mu0
    mu_post_expected = np.linalg.solve(H_post, rhs)

    theta_map, info = find_map(log_posterior, jnp.zeros(K), max_iter=2000, tol=1e-10)
    np.testing.assert_allclose(np.asarray(theta_map), mu_post_expected, atol=1e-5)


# ── 3. Gradient norm at returned θ is below tol when converged ──────────────

def test_map_gradient_norm_below_tol_on_convergence():
    K = 3
    rng = np.random.default_rng(1)
    A = rng.standard_normal((4, K))
    y0 = rng.standard_normal(4)

    def log_posterior(theta):
        resid = y0 - A @ theta
        return -0.5 * jnp.sum(resid * resid) - 0.5 * jnp.sum(theta ** 2)

    theta_map, info = find_map(log_posterior, jnp.zeros(K), max_iter=2000, tol=1e-8)
    if info["converged"]:
        grad = jax.grad(lambda t: -log_posterior(t))(theta_map)
        assert float(jnp.linalg.norm(grad)) < 1e-7


# ── 4. Info dict has the documented keys ────────────────────────────────────

def test_map_info_dict_keys():
    def log_posterior(theta):
        return -0.5 * jnp.sum(theta ** 2)
    theta_map, info = find_map(log_posterior, jnp.ones(2), max_iter=200, tol=1e-9)
    for k in ("n_iter", "grad_norm", "converged", "final_value", "trajectory_values"):
        assert k in info, f"missing key {k} in info"
    # The trajectory is one entry per iteration; one entry per iter
    assert isinstance(info["trajectory_values"], list)
    assert len(info["trajectory_values"]) == info["n_iter"]


# ── 5. Does not raise on a degenerate convex case (constant function) ──────

def test_map_handles_constant_function():
    """L-BFGS on a function with zero gradient should converge immediately."""
    def log_posterior(theta):
        return jnp.array(0.0)
    theta_map, info = find_map(log_posterior, jnp.ones(2), max_iter=50, tol=1e-8)
    # Should not crash; gradient is zero everywhere → converged
    assert info["converged"]
    assert info["grad_norm"] < 1e-8
