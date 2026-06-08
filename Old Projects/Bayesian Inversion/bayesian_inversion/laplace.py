"""laplace.py — Laplace approximation at the MAP.

Computes three K×K matrices and two covariances:
  * ``H_exact``: exact posterior Hessian via ``jax.hessian`` of
    ``-log_posterior`` at θ_MAP.  The thesis's primary curvature object —
    includes the second-order residual term that the Gauss-Newton
    approximation drops.
  * ``H_gn``:   I(θ_MAP) + C₀⁻¹ — Gauss-Newton approximation, computed
    directly from the surrogate's Jacobian.  Reported alongside H_exact
    so the GN error can be quantified (see Section 8.4 of the progress
    report).
  * ``I_fisher``: J(θ_MAP)ᵀ Σ⁻¹ J(θ_MAP), the expected Fisher information
    — singular when rank-deficient.  NOT to be inverted.
  * ``cov_exact = H_exact⁻¹`` and ``cov_gn = H_gn⁻¹`` via
    ``np.linalg.solve``, NEVER ``np.linalg.inv``.

If H_exact is not positive definite (can happen at a saddle, or in
heavy non-linearities), the function logs a warning and sets
``cov_exact = None`` instead of raising.  ``cov_gn`` is always defined
under a proper Gaussian prior because I + C₀⁻¹ is SPD by construction.
"""
from __future__ import annotations

import warnings
from typing import Callable, TYPE_CHECKING

from bayesian_inversion import _config  # noqa: F401

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from forward_surrogate.pce import PCESurrogate
    from gs_solver.dataset     import PriorSpec


def laplace_approximation(
    log_posterior: Callable,
    theta_map:     jnp.ndarray | np.ndarray,
    prior:         "PriorSpec",
    surrogate:     "PCESurrogate",
    y_obs:         np.ndarray,
    sigma:         np.ndarray,
) -> dict:
    """Compute Laplace covariance(s) at θ_MAP.

    Returns
    -------
    dict with keys:
        H_exact     : (K, K) exact posterior Hessian via jax.hessian
        H_gn        : (K, K) Gauss-Newton approximation = I_fisher + C₀⁻¹
        cov_exact   : (K, K) np.linalg.solve(H_exact, I) — or None if not SPD
        cov_gn      : (K, K) np.linalg.solve(H_gn,    I)
        I_fisher    : (K, K) Fisher information Jᵀ Σ⁻¹ J at θ_MAP
        spd_exact   : bool — whether H_exact is positive definite
        min_eig_exact, min_eig_gn : float — smallest eigenvalues (diagnostics)
        notes       : str — human-readable summary
    """
    theta_np = np.asarray(theta_map, dtype=float).ravel()
    theta_j  = jnp.asarray(theta_np, dtype=jnp.float64)
    K = int(theta_np.size)
    if int(prior.n_params) != K:
        raise ValueError(
            f"prior.n_params={prior.n_params} ≠ len(theta_map)={K}.")

    sigma_arr = np.asarray(sigma, dtype=float).ravel()
    if sigma_arr.size != int(surrogate.n_obs):
        raise ValueError(
            f"sigma has {sigma_arr.size} entries, surrogate has "
            f"n_obs={surrogate.n_obs}.")

    # ── H_exact via JAX autodiff (PCE is pure JAX after pce_to_jax) ──
    neg_log_p = jax.jit(lambda t: -log_posterior(t))
    H_exact = np.asarray(jax.hessian(neg_log_p)(theta_j))
    H_exact = 0.5 * (H_exact + H_exact.T)        # symmetrise vs. round-off

    # ── H_gn from the surrogate's analytic Jacobian ──
    J = np.asarray(surrogate.jacobian(theta_np), dtype=float)        # (m, K)
    inv_var = 1.0 / (sigma_arr * sigma_arr)
    I_fisher = J.T @ (J * inv_var[:, None])
    I_fisher = 0.5 * (I_fisher + I_fisher.T)

    C0_inv = np.asarray(prior.cov_inv, dtype=float)
    H_gn   = I_fisher + C0_inv
    H_gn   = 0.5 * (H_gn + H_gn.T)

    eye_K = np.eye(K)
    # Cov via solve, never inv
    try:
        cov_gn = np.linalg.solve(H_gn, eye_K)
        cov_gn = 0.5 * (cov_gn + cov_gn.T)
        min_eig_gn = float(np.linalg.eigvalsh(H_gn).min())
    except np.linalg.LinAlgError as e:
        warnings.warn(f"H_gn singular: {e}.  cov_gn = None.")
        cov_gn = None
        min_eig_gn = float("nan")

    eigvals_exact = np.linalg.eigvalsh(H_exact)
    min_eig_exact = float(eigvals_exact.min())
    spd_exact = bool(min_eig_exact > 0)

    if spd_exact:
        cov_exact = np.linalg.solve(H_exact, eye_K)
        cov_exact = 0.5 * (cov_exact + cov_exact.T)
    else:
        warnings.warn(
            f"H_exact not positive definite at θ_MAP "
            f"(min eigenvalue {min_eig_exact:.3e}).  cov_exact = None.  "
            "MAP may be at a saddle, or the second-order residual "
            "term dominates the Gauss-Newton positive part."
        )
        cov_exact = None

    notes = (
        f"H_exact SPD={spd_exact}; min eig H_exact={min_eig_exact:.3e}, "
        f"min eig H_gn={min_eig_gn:.3e}; "
        f"||H_exact - H_gn||_F / ||H_gn||_F = "
        f"{np.linalg.norm(H_exact - H_gn) / max(np.linalg.norm(H_gn), 1e-300):.3e}"
    )

    return {
        "theta_map":    theta_np,
        "H_exact":      H_exact,
        "H_gn":         H_gn,
        "cov_exact":    cov_exact,
        "cov_gn":       cov_gn,
        "I_fisher":     I_fisher,
        "spd_exact":    spd_exact,
        "min_eig_exact": min_eig_exact,
        "min_eig_gn":   min_eig_gn,
        "notes":        notes,
    }
