"""Tests for log_posterior — the JAX bridge over the PCE surrogate.

What these tests defend
-----------------------
- ``pce_to_jax`` reproduces ``surrogate.predict`` exactly (the algebraic
  identity between chaospy ndpoly evaluation and the monomial sum
  representation).
- ``jax.grad(log_posterior)`` matches a numpy finite-difference gradient.
- ``jax.hessian(log_posterior)`` produces a finite SPD K×K matrix when
  the prior is proper (this is what Phase 10 actually depends on).
- At θ = θ* with y_obs = G̃(θ*), the likelihood term vanishes and
  log_posterior equals the prior term.
"""
from __future__ import annotations

import warnings

import numpy as np
import jax
import jax.numpy as jnp
import pytest

# Sibling-package imports go through tests/conftest.py
from gs_solver.dataset       import PriorSpec
from gs_solver.config        import DiagnosticConfig
from gs_solver.diagnostics   import NoiseModel
from forward_surrogate.data  import TrainingData
from forward_surrogate.pce   import PCESurrogate

from bayesian_inversion.log_posterior import pce_to_jax, make_log_posterior


K = 5
M = 6


def _prior() -> PriorSpec:
    return PriorSpec.default_prior(n_coeffs=K)


def _make_linear_pce(seed=0):
    """Fit a small PCE on a linear forward map; useful for tests because
    the analytic answers are closed-form."""
    p = _prior()
    rng = np.random.default_rng(seed)
    sigma0 = np.sqrt(np.diag(p.cov))
    A = rng.standard_normal((M, K)) * 1e-3
    def forward(theta):
        xi = (theta - p.mean) / sigma0
        return A @ xi
    n_total = 400
    theta_all = p.sample_batch(n_total, rng)
    y_all = np.stack([forward(t) for t in theta_all], axis=0)
    nm = NoiseModel(sigma=np.full(M, 1e-3))
    perm = rng.permutation(n_total)
    n_tr = int(0.6 * n_total); n_va = int(0.2 * n_total)
    data = TrainingData(
        theta_train=theta_all[perm[:n_tr]],
        theta_val  =theta_all[perm[n_tr:n_tr + n_va]],
        theta_test =theta_all[perm[n_tr + n_va:]],
        y_train_clean=y_all[perm[:n_tr]],
        y_val_clean  =y_all[perm[n_tr:n_tr + n_va]],
        y_test_clean =y_all[perm[n_tr + n_va:]],
        y_train_noisy=y_all[perm[:n_tr]],
        y_val_noisy  =y_all[perm[n_tr:n_tr + n_va]],
        y_test_noisy =y_all[perm[n_tr + n_va:]],
        prior=p, noise_model=nm,
        metadata={"K": K, "m": M, "n_total": n_total,
                  "split_seed": 0, "noise_seed": 0,
                  "sigma_median": float(np.median(nm.sigma)),
                  "n_train": n_tr, "n_val": n_va,
                  "n_test": n_total - n_tr - n_va,
                  "npz_path": "synthetic"},
    )
    pce = PCESurrogate(p, max_degree=2, q_norm=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pce.fit(data)
    return pce, p, nm, A, forward


# ── 1. pce_to_jax reproduces surrogate.predict ──────────────────────────────

def test_pce_to_jax_matches_numpy_predict():
    pce, p, _nm, _A, _fwd = _make_linear_pce(seed=0)
    predict_jax = pce_to_jax(pce)
    rng = np.random.default_rng(42)
    for _ in range(5):
        theta = p.sample(rng)
        y_np  = pce.predict(theta)
        y_jx  = np.asarray(predict_jax(jnp.asarray(theta)))
        np.testing.assert_allclose(y_np, y_jx, atol=1e-10)


# ── 2. JAX jacobian matches surrogate.jacobian ──────────────────────────────

def test_jax_jacobian_matches_pce_jacobian():
    pce, p, _nm, _A, _fwd = _make_linear_pce(seed=1)
    predict_jax = pce_to_jax(pce)
    jac_jax = jax.jacobian(predict_jax)
    rng = np.random.default_rng(7)
    theta = p.sample(rng)
    J_pce = pce.jacobian(theta)
    J_jx  = np.asarray(jac_jax(jnp.asarray(theta)))
    np.testing.assert_allclose(J_pce, J_jx, atol=1e-8, rtol=1e-8)


# ── 3. log_posterior shape and finite-difference gradient ────────────────────

def _fd_gradient(f, theta, eps=1e-5):
    """Central-difference gradient of a scalar Python f on numpy θ."""
    g = np.zeros_like(theta, dtype=float)
    for i in range(theta.size):
        h = eps * max(abs(theta[i]), 1.0)
        tp = theta.copy(); tp[i] += h
        tm = theta.copy(); tm[i] -= h
        g[i] = (f(tp) - f(tm)) / (2.0 * h)
    return g


def test_log_posterior_shape_and_grad():
    pce, p, nm, _A, fwd = _make_linear_pce(seed=2)
    rng = np.random.default_rng(0)
    theta_star = p.sample(rng)
    y_obs = fwd(theta_star) + rng.standard_normal(M) * nm.sigma
    logp = make_log_posterior(pce, p, y_obs, nm.sigma)
    # Scalar shape
    theta = p.mean.copy()
    val = float(logp(jnp.asarray(theta)))
    assert isinstance(val, float)

    # JAX gradient
    grad_jx = np.asarray(jax.grad(logp)(jnp.asarray(theta)))
    assert grad_jx.shape == (K,)

    # FD gradient (numpy)
    def logp_np(t):
        return float(logp(jnp.asarray(t)))
    grad_fd = _fd_gradient(logp_np, theta, eps=1e-4)
    # Relative tolerance 1% — log-posterior magnitudes are dominated by
    # large-amplitude likelihood terms with O(1e-3) σ
    np.testing.assert_allclose(
        grad_jx, grad_fd,
        rtol=1e-2,
        atol=1e-1 * (np.abs(grad_fd).max() + 1e-12),
    )


# ── 4. Hessian is finite and (with proper prior) SPD ────────────────────────

def test_log_posterior_hessian_finite_and_spd():
    pce, p, nm, _A, fwd = _make_linear_pce(seed=3)
    rng = np.random.default_rng(0)
    theta_star = p.sample(rng)
    y_obs = fwd(theta_star)              # noiseless for cleanest SPD check
    logp = make_log_posterior(pce, p, y_obs, nm.sigma)
    H_log = np.asarray(jax.hessian(logp)(jnp.asarray(p.mean.copy())))
    assert H_log.shape == (K, K)
    assert np.all(np.isfinite(H_log))
    # -log_posterior Hessian = -H_log should be SPD with a proper prior
    H_neg = -H_log
    eigs = np.linalg.eigvalsh(H_neg)
    assert np.all(eigs > 0), f"Smallest eigenvalue of -∇²log_p = {eigs.min():.3e}; expected > 0"


# ── 5. Noiseless reduction: likelihood vanishes at the truth ────────────────

def test_log_posterior_reduces_to_prior_at_truth_noiseless():
    pce, p, nm, _A, fwd = _make_linear_pce(seed=4)
    rng = np.random.default_rng(0)
    theta_star = p.sample(rng)
    y_obs = fwd(theta_star)               # exactly G(θ*), no noise
    logp = make_log_posterior(pce, p, y_obs, nm.sigma)

    # Log-prior at θ*:  -½ (θ* − μ₀)ᵀ C₀⁻¹ (θ* − μ₀)
    d = theta_star - p.mean
    log_prior_expected = -0.5 * float(d @ p.cov_inv @ d)

    val = float(logp(jnp.asarray(theta_star)))
    # Surrogate is not the exact map (it's a PCE fit), so y_obs − G̃(θ*) is
    # not strictly zero — but should be tiny (linear forward, degree-2 PCE
    # captures it perfectly).  Tolerate small residual.
    sigma_floor = float(np.median(nm.sigma))
    assert abs(val - log_prior_expected) < 0.5, (
        f"At θ*: log_p = {val:.3e}, log_prior = {log_prior_expected:.3e}; "
        f"difference = {abs(val - log_prior_expected):.3e} exceeds tolerance."
    )


# ── 6. Shape validation ─────────────────────────────────────────────────────

def test_y_obs_sigma_shape_mismatch_raises():
    pce, p, nm, _A, fwd = _make_linear_pce(seed=5)
    y_obs = np.zeros(M)
    bad_sigma = np.ones(M - 1)
    with pytest.raises(ValueError, match="shape"):
        make_log_posterior(pce, p, y_obs, bad_sigma)


def test_y_obs_wrong_m_raises():
    pce, p, nm, _A, fwd = _make_linear_pce(seed=6)
    y_obs = np.zeros(M + 1)
    sigma = np.ones(M + 1)
    with pytest.raises(ValueError, match="n_obs"):
        make_log_posterior(pce, p, y_obs, sigma)
