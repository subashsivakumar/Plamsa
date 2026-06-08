"""nuts.py — BlackJAX NUTS posterior sampler.

Window adaptation (dual-averaging step size + diagonal mass matrix) over
``n_warmup`` steps, then ``n_samples`` post-warmup draws per chain.
``n_chains`` independent chains initialised by drawing from the Laplace
approximation N(θ_MAP, cov_exact) — NOT all from θ_MAP, so R̂ has the
between-chain spread it needs to be meaningful.

ESS and R̂ are computed via ArviZ on the (n_chains, n_samples, K)
samples array.  Divergences per chain are logged; > 1% is a red flag
in the artifact's notes but not an abort.
"""
from __future__ import annotations

from typing import Callable

from bayesian_inversion import _config  # noqa: F401

import jax
import jax.numpy as jnp
import numpy as np
import blackjax
import arviz as az


def run_nuts(
    log_posterior: Callable,
    laplace_result: dict,
    n_warmup:  int = 1000,
    n_samples: int = 1000,
    n_chains:  int = 4,
    seed:      int = 0,
    verbose:   bool = True,
) -> dict:
    """Run BlackJAX NUTS with window adaptation, multi-chain.

    Parameters
    ----------
    log_posterior : Callable
        JAX-traceable log p(θ|y) scalar function.
    laplace_result : dict
        Output of ``laplace_approximation``.  Must contain ``theta_map``
        and a covariance (``cov_exact`` if available else ``cov_gn``)
        used to disperse initial chain positions.
    n_warmup, n_samples, n_chains : int
    seed : int

    Returns
    -------
    dict with keys:
        samples         : (n_chains, n_samples, K) float64 array
        n_divergences   : (n_chains,) int — divergent transitions per chain
        ess             : (K,) effective sample size per parameter (arviz)
        r_hat           : (K,) Gelman-Rubin R-hat per parameter (arviz)
        accept_rate     : (n_chains,) mean acceptance rate per chain
        initial_thetas  : (n_chains, K) chain starting points
        step_sizes      : (n_chains,) adapted step size per chain
        notes           : str — health summary (R-hat flags, divergence rate)
    """
    theta_map = np.asarray(laplace_result["theta_map"], dtype=float).ravel()
    K = int(theta_map.size)

    cov_init = laplace_result.get("cov_exact")
    cov_source = "cov_exact"
    if cov_init is None:
        cov_init = laplace_result["cov_gn"]
        cov_source = "cov_gn (cov_exact was not SPD)"
    cov_init = np.asarray(cov_init, dtype=float)

    # ── Initial dispersion: draw from N(θ_MAP, cov_init) ──
    rng_np = np.random.default_rng(int(seed))
    initial_thetas = rng_np.multivariate_normal(theta_map, cov_init, size=int(n_chains))

    rng_key = jax.random.PRNGKey(int(seed))
    chain_keys = jax.random.split(rng_key, int(n_chains))

    all_samples:    list[np.ndarray] = []
    all_accept:     list[float] = []
    all_divs:       list[int] = []
    all_stepsizes:  list[float] = []

    for ic in range(int(n_chains)):
        theta_init = jnp.asarray(initial_thetas[ic], dtype=jnp.float64)
        key_warmup, key_sample = jax.random.split(chain_keys[ic])

        # Window adaptation: tunes step_size and inverse_mass_matrix
        warmup = blackjax.window_adaptation(blackjax.nuts, log_posterior)
        (init_state, parameters), _ = warmup.run(
            key_warmup, theta_init, num_steps=int(n_warmup)
        )

        kernel = blackjax.nuts(log_posterior, **parameters).step

        @jax.jit
        def one_step(state, key):
            new_state, info = kernel(key, state)
            return new_state, (new_state.position, info.acceptance_rate, info.is_divergent)

        sample_keys = jax.random.split(key_sample, int(n_samples))
        _, (positions, accept, is_div) = jax.lax.scan(one_step, init_state, sample_keys)

        positions_np = np.asarray(positions)
        accept_np    = np.asarray(accept)
        is_div_np    = np.asarray(is_div)

        all_samples.append(positions_np)
        all_accept.append(float(np.mean(accept_np)))
        all_divs.append(int(np.sum(is_div_np)))
        all_stepsizes.append(float(parameters["step_size"]))

        if verbose:
            print(
                f"  chain {ic + 1}/{n_chains}: "
                f"mean accept={all_accept[-1]:.2%}, "
                f"divergences={all_divs[-1]}/{n_samples}, "
                f"step_size={all_stepsizes[-1]:.3e}"
            )

    samples = np.stack(all_samples, axis=0)                  # (n_chains, n_samples, K)

    # ── ESS / R-hat via ArviZ (1.x API: dict_to_dataset) ──
    # ArviZ expects (chain, draw, *param_shape).
    ds = az.dict_to_dataset({"theta": samples})
    ess_vals  = np.asarray(az.ess(ds).theta.values).ravel()      # (K,)
    rhat_vals = np.asarray(az.rhat(ds).theta.values).ravel()     # (K,)

    # ── Health notes ──
    divergent_rate = sum(all_divs) / float(n_chains * n_samples)
    flags = []
    if divergent_rate > 0.01:
        flags.append(f"divergent_rate={divergent_rate:.3f} > 1%")
    if np.any(rhat_vals > 1.01):
        flags.append(f"max R-hat={float(rhat_vals.max()):.4f} > 1.01")
    if np.any(ess_vals < 400):
        flags.append(f"min ESS={float(ess_vals.min()):.0f} < 400")
    notes = ("OK" if not flags else "; ".join(flags))

    return {
        "samples":         samples,
        "n_divergences":   np.array(all_divs, dtype=int),
        "ess":             ess_vals,
        "r_hat":           rhat_vals,
        "accept_rate":     np.array(all_accept, dtype=float),
        "initial_thetas":  initial_thetas,
        "step_sizes":      np.array(all_stepsizes, dtype=float),
        "cov_source":      cov_source,
        "notes":           notes,
    }
