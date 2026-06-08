"""_config.py — enable JAX float64 globally for the Phase 10 inversion.

The default JAX precision is float32, which is insufficient for the
exact-Hessian / Laplace / NUTS stack:
- log-posterior values vary over many orders of magnitude;
- ``jax.hessian`` of a function with float32 underflow returns NaN;
- prior covariance inversion needs precision better than 1e-7.

Importing this module flips JAX into float64 mode for the rest of the
process.  Every other module in ``bayesian_inversion`` imports it
first so the flag is set before any JAX array is created.
"""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)
