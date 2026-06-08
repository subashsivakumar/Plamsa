"""Tests for the GS operator and residual."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from thesis_gs.solver.fixed_boundary import solve_fixed_boundary
from thesis_gs.solver.residual import delta_star, gs_residual


def _grid(n_r=41, n_z=51, r0=1.0, r1=3.0, z0=-1.5, z1=1.5):
    R = jnp.linspace(r0, r1, n_r)
    Z = jnp.linspace(z0, z1, n_z)
    return R, Z


def _interior(a, t=2):
    return a[t:-t, t:-t]


def test_delta_star_annihilates_R_squared():
    # psi = R^2  =>  Delta* psi = d_RR - (1/R) d_R + d_ZZ = 2 - (1/R)(2R) + 0 = 0.
    R, Z = _grid()
    psi = (R[:, None] ** 2) * jnp.ones_like(Z)[None, :]
    ds = delta_star(psi, R, Z)
    assert jnp.max(jnp.abs(_interior(ds))) < 1e-6


def test_delta_star_z_squared():
    # psi = Z^2  =>  Delta* psi = 0 - 0 + 2 = 2 everywhere.
    R, Z = _grid()
    psi = jnp.ones_like(R)[:, None] * (Z[None, :] ** 2)
    ds = delta_star(psi, R, Z)
    assert jnp.allclose(_interior(ds), 2.0, atol=1e-6)


def test_gs_residual_zero_when_rhs_matches():
    R, Z = _grid()
    psi = (R[:, None] ** 2) * (Z[None, :] ** 2)
    rhs = delta_star(psi, R, Z)  # by construction the residual must vanish
    assert float(gs_residual(psi, rhs, R, Z)) < 1e-10


def test_fixed_boundary_is_stub():
    R, Z = _grid()
    with pytest.raises(NotImplementedError):
        solve_fixed_boundary(None, R, Z)
