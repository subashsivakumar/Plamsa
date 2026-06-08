"""Heteroscedastic additive Gaussian noise model (THESIS_SPEC.md §3.3).

    y_obs = G(theta) + eps,   eps ~ N(0, Sigma),   Sigma = diag(sigma_i^2)
    sigma_i = sigma_rel * |y_i| + sigma_abs

The absolute floor ``sigma_abs`` keeps ``sigma_i`` strictly positive so the
likelihood and its gradient are well defined even where ``y_i = 0``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


@dataclass(frozen=True)
class NoiseModel:
    """Per-channel heteroscedastic Gaussian noise.

    Attributes:
        sigma_rel: relative noise fraction (e.g. 0.01 for 1%).
        sigma_abs: absolute noise floor in the units of ``y``.
    """

    sigma_rel: float = 0.01
    sigma_abs: float = 1.0e-6


def noise_std(y: Float[Array, " m"], model: NoiseModel) -> Float[Array, " m"]:
    """Per-channel standard deviations ``sigma_i`` for clean observables ``y``."""
    return model.sigma_rel * jnp.abs(y) + model.sigma_abs


def noise_cov_diag(y: Float[Array, " m"], model: NoiseModel) -> Float[Array, " m"]:
    """Diagonal of the noise covariance ``Sigma`` (i.e. ``sigma_i^2``)."""
    s = noise_std(y, model)
    return s * s


def sample_noise(
    key: jax.Array, y: Float[Array, " m"], model: NoiseModel
) -> Float[Array, " m"]:
    """Draw one noisy observation ``y_obs = y + eps`` with ``eps ~ N(0, Sigma)``."""
    eps = noise_std(y, model) * jax.random.normal(key, shape=y.shape)
    return y + eps
