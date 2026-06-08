"""log_posterior.py — JAX-traceable log p(θ | y_obs) built on the PCE surrogate.

Design choice (deviation from the Phase 10 prompt, documented here)
-------------------------------------------------------------------
The prompt suggests wrapping the numpy/chaospy PCE via
``jax.pure_callback`` + ``jax.custom_vjp``.  That works for first-order
gradients but is fragile under second-order autodiff (``jax.hessian``)
because the callback breaks the trace.  Instead we EXTRACT the chaospy
polynomial coefficients and exponents into JAX arrays once, then
evaluate the polynomial as a sum of monomials in pure JAX:

    G̃_i(θ) = Σ_α  c^{(i)}_α  · ∏_k  ξ_k^{α_k},      ξ = (θ − μ₀) / σ₀.

This is mathematically equivalent to chaospy's evaluation (verified in
``test_log_posterior``), and is fully JAX-traceable.  ``jax.grad`` and
``jax.hessian`` work natively without any callback gymnastics.  This is
the right tool: PCE is a polynomial, JAX differentiates polynomials
exactly.

Posterior form
--------------
For a Gaussian likelihood with diagonal covariance and a Gaussian
prior,

    log p(θ | y_obs)
      = −½ (y_obs − G̃(θ))ᵀ Σ⁻¹ (y_obs − G̃(θ))
        − ½ (θ − μ₀)ᵀ C₀⁻¹ (θ − μ₀)
        + const.

The additive constant is dropped (it cancels in posterior gradients,
MAP and NUTS).  The returned callable takes a JAX array of shape (K,)
and returns a scalar.
"""
from __future__ import annotations

from typing import Callable, TYPE_CHECKING

# Must be imported BEFORE any JAX array is created so x64 mode is active.
from bayesian_inversion import _config  # noqa: F401

import numpy as np
import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from forward_surrogate.pce import PCESurrogate
    from gs_solver.dataset     import PriorSpec


# ── PCE → JAX bridge ────────────────────────────────────────────────────────

def pce_to_jax(surrogate: "PCESurrogate") -> Callable:
    """Extract chaospy polynomial coefficients and exponents into JAX arrays
    and return a JIT-compiled ``predict(theta) → (m,)`` function.

    Mathematical contract: for every θ in physical units,
    ``predict(theta)`` returns the same vector as
    ``surrogate.predict(theta)`` up to floating-point round-off.
    Verified in ``test_log_posterior.py``.
    """
    if not getattr(surrogate, "_fitted_per_output", None):
        raise RuntimeError("PCE surrogate is not fitted; cannot bridge to JAX.")
    K = int(surrogate._K)
    m = int(surrogate._m)
    mu0    = np.asarray(surrogate._mu0,    dtype=np.float64)
    sigma0 = np.asarray(surrogate._sigma0, dtype=np.float64)

    coeffs_per_output: list[np.ndarray] = []
    exps_per_output:   list[np.ndarray] = []
    for poly in surrogate._fitted_per_output:
        cofs = np.asarray(
            [float(np.asarray(c).item()) for c in poly.coefficients],
            dtype=np.float64,
        )
        exps = np.asarray(poly.exponents, dtype=np.int32)
        if exps.ndim != 2 or exps.shape[1] != K:
            raise RuntimeError(
                f"chaospy polynomial has unexpected exponents shape {exps.shape}; "
                f"expected (n_terms, {K})."
            )
        coeffs_per_output.append(cofs)
        exps_per_output.append(exps)

    n_terms_per_output = [len(c) for c in coeffs_per_output]
    max_terms = max(n_terms_per_output)
    coeffs_padded = np.zeros((m, max_terms), dtype=np.float64)
    exps_padded   = np.zeros((m, max_terms, K), dtype=np.int32)
    for i in range(m):
        n = n_terms_per_output[i]
        coeffs_padded[i, :n]   = coeffs_per_output[i]
        exps_padded[i, :n, :]  = exps_per_output[i]

    max_deg = int(exps_padded.max()) if exps_padded.size else 0
    coeffs_j = jnp.asarray(coeffs_padded)
    exps_j   = jnp.asarray(exps_padded)
    mu0_j    = jnp.asarray(mu0)
    sigma0_j = jnp.asarray(sigma0)
    k_idx_j  = jnp.arange(K)

    @jax.jit
    def predict(theta: jnp.ndarray) -> jnp.ndarray:
        xi = (theta - mu0_j) / sigma0_j                 # (K,)
        # Build [xi^0, xi^1, …, xi^max_deg] (K,) each, by multiplication
        # only.  This avoids ``jnp.power``'s NaN-gradient at xi=0
        # (∂(xi^0)/∂xi = 0·xi^{-1} = NaN under jnp.power's autodiff rule).
        powers = [jnp.ones_like(xi)]
        cur = jnp.ones_like(xi)
        for _ in range(max_deg):
            cur = cur * xi
            powers.append(cur)
        xi_pows = jnp.stack(powers, axis=0)           # (max_deg+1, K)
        # Fancy index: select xi_pows[α_{i,t,k}, k]  →  (m, T, K)
        selected = xi_pows[exps_j, k_idx_j]
        monomials = jnp.prod(selected, axis=-1)       # (m, T)
        return jnp.sum(coeffs_j * monomials, axis=-1) # (m,)

    return predict


# ── log posterior ───────────────────────────────────────────────────────────

def make_log_posterior(
    surrogate: "PCESurrogate",
    prior: "PriorSpec",
    y_obs: np.ndarray,
    sigma: np.ndarray,
) -> Callable:
    """Return a JAX-traceable ``log_posterior(theta) → scalar``.

    Parameters
    ----------
    surrogate : PCESurrogate (fitted)
        Forward surrogate G̃.  Internally bridged to JAX via ``pce_to_jax``.
    prior : PriorSpec
        Gaussian prior on θ.  Uses ``prior.mean`` and ``prior.cov_inv``.
    y_obs : ndarray, shape (m,)
        The single observation vector to condition on.
    sigma : ndarray, shape (m,)
        Per-sensor noise standard deviations (Σ = diag(sigma²)).  Must
        match the representative noise model used elsewhere in the Phase 9/10
        pipeline — pass ``NoiseModel.sigma`` directly.
    """
    y_obs_a = np.asarray(y_obs, dtype=np.float64).ravel()
    sigma_a = np.asarray(sigma, dtype=np.float64).ravel()
    if y_obs_a.shape != sigma_a.shape:
        raise ValueError(
            f"y_obs shape {y_obs_a.shape} ≠ sigma shape {sigma_a.shape}."
        )
    if y_obs_a.size != int(surrogate.n_obs):
        raise ValueError(
            f"y_obs has {y_obs_a.size} entries but surrogate has "
            f"n_obs={surrogate.n_obs}."
        )

    predict = pce_to_jax(surrogate)
    K = int(prior.n_params)

    mu_prior     = jnp.asarray(prior.mean,    dtype=jnp.float64)
    cov_inv_j    = jnp.asarray(prior.cov_inv, dtype=jnp.float64)
    y_obs_j      = jnp.asarray(y_obs_a)
    sigma_sq_inv = jnp.asarray(1.0 / (sigma_a * sigma_a))

    @jax.jit
    def log_posterior(theta: jnp.ndarray) -> jnp.ndarray:
        y_pred = predict(theta)
        resid  = y_obs_j - y_pred
        log_lik   = -0.5 * jnp.sum(resid * resid * sigma_sq_inv)
        d         = theta - mu_prior
        log_prior = -0.5 * jnp.dot(d, cov_inv_j @ d)
        return log_lik + log_prior

    # Sanity attributes — useful for tests + downstream code
    log_posterior._K = K
    log_posterior._m = int(y_obs_a.size)
    return log_posterior
