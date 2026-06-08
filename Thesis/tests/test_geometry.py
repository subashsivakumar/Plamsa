"""Tests for geometry: profile basis and sensor placement."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from thesis_gs.geometry.basis import basis_design, eval_profile
from thesis_gs.geometry.machines import get_machine
from thesis_gs.geometry.sensors import SensorSet, default_sensor_set


def test_legendre_low_order_values():
    x = jnp.linspace(0.0, 1.0, 11)
    B = basis_design(x, 3, basis="legendre")
    assert B.shape == (11, 3)
    # Shifted Legendre: P0 = 1, P1 = 2x-1, P2 = 6x^2 - 6x + 1.
    assert jnp.allclose(B[:, 0], 1.0)
    assert jnp.allclose(B[:, 1], 2.0 * x - 1.0)
    assert jnp.allclose(B[:, 2], 6.0 * x**2 - 6.0 * x + 1.0, atol=1e-6)


def test_legendre_orthogonality_on_unit_interval():
    # <P_i, P_j> = 1/(2i+1) delta_ij on [0, 1] (shifted Legendre).
    x = jnp.linspace(0.0, 1.0, 4001)
    B = basis_design(x, 5)
    G = (B.T @ B) * (x[1] - x[0])  # Riemann approx of the Gram matrix
    expected = jnp.diag(1.0 / (2.0 * jnp.arange(5) + 1.0))
    assert jnp.allclose(G, expected, atol=2e-3)


def test_eval_profile_linear():
    x = jnp.linspace(0.0, 1.0, 7)
    coeffs = jnp.array([0.5, -0.5])  # 0.5 - 0.5*(2x-1) = 1 - x
    assert jnp.allclose(eval_profile(coeffs, x), 1.0 - x, atol=1e-6)


def test_unknown_basis_raises():
    with pytest.raises(ValueError):
        basis_design(jnp.array([0.5]), 2, basis="chebyshev")


def test_default_sensor_set_counts_and_roundtrip():
    tmpl = get_machine("mastu")
    s = default_sensor_set(tmpl, n_flux_loops=20, n_b_probes=15, rogowski=True)
    assert s.m == 20 + 15 + 1
    assert s.flux_loops_R.shape == (20,)
    s2 = SensorSet.from_dict(s.to_dict())
    assert np.allclose(s2.b_probes_angle, s.b_probes_angle)
    assert s2.rogowski is True


def test_get_machine_unknown_raises():
    with pytest.raises(ValueError):
        get_machine("not_a_machine")
