"""map_estimate.py — L-BFGS MAP via optax.lbfgs.

Maximises log_posterior by minimising ``neg_log_posterior = -log_posterior``
with Optax's L-BFGS solver.  Convergence criterion: gradient norm of
neg_log_posterior below ``tol``.  On non-convergence the best iterate
(lowest neg_log_p) is returned with ``converged=False``; no exception is
raised so calling code can decide what to do.

Why Optax and not scipy.optimize.minimize: the inversion stack is
JAX-throughout; this lets the MAP run share the JIT'd log_posterior with
Laplace and NUTS without any host-callbacks.
"""
from __future__ import annotations

from typing import Callable

from bayesian_inversion import _config  # noqa: F401

import jax
import jax.numpy as jnp
import numpy as np
import optax


def find_map(
    log_posterior: Callable,
    theta_init: jnp.ndarray,
    max_iter: int = 2000,
    tol: float = 1e-7,
    verbose: bool = False,
) -> tuple[jnp.ndarray, dict]:
    """L-BFGS MAP estimation.

    Parameters
    ----------
    log_posterior : Callable
        JAX-traceable scalar log p(θ|y) (output of ``make_log_posterior``).
    theta_init : array-like, shape (K,)
        Initial iterate.  Caller passes prior mean μ₀ for the primary
        Phase 10 run; tests may pass a known θ*.
    max_iter : int
        Hard cap on L-BFGS iterations.
    tol : float
        Convergence threshold on the gradient norm of -log_posterior.
    verbose : bool
        If True, print iter / value / grad_norm every 50 iterations.

    Returns
    -------
    theta_map : jnp.ndarray, shape (K,)
        Best iterate found (lowest neg_log_p).  Equal to the final iterate
        on successful convergence; the historic best on divergence.
    info : dict with keys
        ``n_iter``, ``grad_norm`` (at returned iterate),
        ``converged`` (bool), ``final_value`` (neg_log_p at returned iterate),
        ``trajectory_values`` (list of neg_log_p per iter, for diagnostics).
    """
    theta_init = jnp.asarray(theta_init, dtype=jnp.float64)
    K = int(theta_init.size)

    neg_log_p = jax.jit(lambda t: -log_posterior(t))
    value_and_grad_fn = optax.value_and_grad_from_state(neg_log_p)

    solver = optax.lbfgs()
    state  = solver.init(theta_init)
    theta  = theta_init

    best_theta = theta
    best_value = float("inf")
    grad_norm  = float("inf")
    trajectory: list[float] = []

    @jax.jit
    def _one_step(theta, state):
        value, grad = value_and_grad_fn(theta, state=state)
        updates, new_state = solver.update(
            grad, state, theta,
            value=value, grad=grad, value_fn=neg_log_p,
        )
        new_theta = optax.apply_updates(theta, updates)
        return new_theta, new_state, value, grad

    i = 0
    for i in range(max_iter):
        new_theta, new_state, value, grad = _one_step(theta, state)
        v = float(value)
        gn = float(jnp.linalg.norm(grad))
        trajectory.append(v)

        if not np.isfinite(v) or not np.all(np.isfinite(np.asarray(grad))):
            # Divergence — keep best so far, stop.
            if verbose:
                print(f"  L-BFGS diverged at iter {i}: value={v}, grad_norm={gn}")
            grad_norm = gn
            break
        if v < best_value:
            best_value = v
            best_theta = theta            # the input to this step achieved this value
        if verbose and (i % 50 == 0 or i == max_iter - 1):
            print(f"  iter {i:4d}  -log p = {v:.6e}  ||g|| = {gn:.3e}")

        theta, state = new_theta, new_state
        grad_norm = gn
        if gn < tol:
            # Accept the just-updated iterate as the converged MAP.
            best_theta = theta
            best_value = v
            break

    converged = (grad_norm < tol) and np.isfinite(grad_norm)
    info = {
        "n_iter":     int(i + 1),
        "grad_norm":  float(grad_norm),
        "converged":  bool(converged),
        "final_value": float(best_value),
        "trajectory_values": trajectory,
    }
    return best_theta, info
