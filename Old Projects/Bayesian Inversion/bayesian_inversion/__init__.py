"""bayesian_inversion — Phase 10 of the thesis pipeline.

MAP + Laplace + NUTS Bayesian inversion on top of the Phase 9 PCE surrogate.

Public API
----------
make_log_posterior   build a JAX-traceable log p(θ|y) from a PCESurrogate
find_map             L-BFGS MAP via Optax
laplace_approximation exact + Gauss-Newton Hessian at the MAP
run_nuts             BlackJAX NUTS sampler

Critical contracts:
- The GS solver is NOT called anywhere in Phase 10.  y_obs is generated
  once by the run script and frozen.  All Jacobians come from the PCE
  surrogate.
- The exact posterior Hessian uses ``jax.hessian`` (PCE is JAX-traceable
  via monomial extraction; no callbacks needed).  The Gauss--Newton
  approximation I(θ) + C₀⁻¹ is computed separately as a baseline.
- NUTS chains start dispersed from the Laplace approximation, NOT all
  at θ_MAP.
"""
# Public API is populated lazily as the submodules are added.
# Tests import from the submodules directly to avoid module-load failures
# while the package is being built up.
__all__ = [
    "make_log_posterior",
    "pce_to_jax",
    "find_map",
    "laplace_approximation",
    "run_nuts",
]


def __getattr__(name):
    """Lazy import — fetch on first access so partial builds still load."""
    mapping = {
        "make_log_posterior":    ("log_posterior",  "make_log_posterior"),
        "pce_to_jax":            ("log_posterior",  "pce_to_jax"),
        "find_map":              ("map_estimate",   "find_map"),
        "laplace_approximation": ("laplace",        "laplace_approximation"),
        "run_nuts":              ("nuts",           "run_nuts"),
    }
    if name in mapping:
        submod, attr = mapping[name]
        from importlib import import_module
        return getattr(import_module(f"bayesian_inversion.{submod}"), attr)
    raise AttributeError(f"module 'bayesian_inversion' has no attribute {name!r}")
