"""Inference parameterization theta and its structured view (THESIS_SPEC.md §3.2).

The inference target is a flat vector ``theta in R^d`` assembled, in order, from:

    [ c_p (n_p) | c_F (n_F) | I_coils (n_c) | I_p (1) ]

where ``c_p`` are basis coefficients of ``p'(psi_hat)``, ``c_F`` of ``FF'(psi_hat)``,
``I_coils`` are coil currents (free-boundary stretch only), and ``I_p`` is the total
plasma current. ``psi_hat = (psi - psi_axis)/(psi_bdy - psi_axis) in [0, 1]``.

Units: ``c_p`` in Pa (per unit psi_hat, after the chosen basis); ``c_F`` in T^2 m^2;
``I_coils`` and ``I_p`` in amperes.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


@dataclass(frozen=True)
class ParamSpec:
    """Schema for the parameter vector. Defines layout and dimension of ``theta``.

    Attributes:
        n_p: number of ``p'`` basis coefficients.
        n_F: number of ``FF'`` basis coefficients.
        include_coils: whether coil currents are part of ``theta`` (free-boundary).
        n_c: number of coil currents (only meaningful if ``include_coils``).
        basis: name of the profile basis on ``psi_hat`` (e.g. ``"legendre"``).
    """

    n_p: int = 4
    n_F: int = 4
    include_coils: bool = False
    n_c: int = 0
    basis: str = "legendre"

    def __post_init__(self) -> None:
        if not self.include_coils and self.n_c != 0:
            raise ValueError("n_c must be 0 when include_coils is False")
        if self.include_coils and self.n_c <= 0:
            raise ValueError("include_coils=True requires n_c > 0")


@dataclass(frozen=True)
class GSParams:
    """Structured view of ``theta`` (all fields are JAX arrays)."""

    c_p: Float[Array, " n_p"]
    c_F: Float[Array, " n_F"]
    I_coils: Float[Array, " n_c"]
    I_p: Float[Array, ""]


def param_dim(spec: ParamSpec) -> int:
    """Total dimension ``d`` of the flat parameter vector."""
    return spec.n_p + spec.n_F + (spec.n_c if spec.include_coils else 0) + 1


def unpack(theta: Float[Array, " d"], spec: ParamSpec) -> GSParams:
    """Split a flat ``theta`` into its structured :class:`GSParams` view."""
    d = param_dim(spec)
    if theta.shape[-1] != d:
        raise ValueError(f"theta has dim {theta.shape[-1]}, expected {d} for {spec}")
    i = 0
    c_p = theta[i : i + spec.n_p]
    i += spec.n_p
    c_F = theta[i : i + spec.n_F]
    i += spec.n_F
    n_c = spec.n_c if spec.include_coils else 0
    I_coils = theta[i : i + n_c]
    i += n_c
    I_p = theta[i]
    return GSParams(c_p=c_p, c_F=c_F, I_coils=I_coils, I_p=I_p)


def pack(params: GSParams) -> Float[Array, " d"]:
    """Flatten a :class:`GSParams` back into a single vector (inverse of :func:`unpack`)."""
    return jnp.concatenate(
        [
            jnp.atleast_1d(params.c_p),
            jnp.atleast_1d(params.c_F),
            jnp.atleast_1d(params.I_coils),
            jnp.atleast_1d(params.I_p),
        ]
    )


# Register GSParams as a JAX pytree so it flows through jit/grad/vmap transparently.
jax.tree_util.register_pytree_node(
    GSParams,
    lambda p: ((p.c_p, p.c_F, p.I_coils, p.I_p), None),
    lambda _, children: GSParams(*children),
)
