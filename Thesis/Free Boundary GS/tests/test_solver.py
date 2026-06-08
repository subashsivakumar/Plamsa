"""Tests for solver.py — the free-boundary forward solver.

Parametrized over MAST-U, DIII-D, ITER device configs.  Skips if
FreeGS is not installed.

Cost: ~10-30 s total (one DeviceContext setup + one solve per device).
"""
from __future__ import annotations

import numpy as np
import pytest

freegs = pytest.importorskip("freegs")

from free_boundary_gs import (
    mastu_config, diiid_config, iter_lit_config,
    DeviceContext, Theta, solve_equilibrium,
)


DEVICE_FACTORIES = [
    pytest.param(mastu_config,    id="MAST-U"),
    pytest.param(diiid_config,    id="DIII-D"),
    pytest.param(iter_lit_config, id="ITER"),
]


# ── Theta ─────────────────────────────────────────────────────────────────

def test_theta_reference_pulls_from_device():
    dev = diiid_config()
    th = Theta.reference(dev)
    assert th.paxis == dev.shape_control_paxis
    assert th.Ip == dev.shape_control_Ip
    assert th.alpha_m == 1.0
    assert th.alpha_n == 2.0


def test_theta_as_array_roundtrip():
    th = Theta(3e4, 1.5e6, 1.0, 2.0)
    a = th.as_array()
    assert a.shape == (4,)
    assert tuple(a) == (3e4, 1.5e6, 1.0, 2.0)


# ── DeviceContext ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("factory", DEVICE_FACTORIES)
def test_device_context_runs_shape_control(factory):
    dev = factory()
    ctx = DeviceContext(dev)
    # Coil currents are now non-zero (shape control ran)
    currents = [c.current for _, c in ctx.tokamak.coils]
    assert all(np.isfinite(currents))
    assert any(abs(c) > 1e3 for c in currents), (
        "All coil currents are tiny — shape control may have failed."
    )
    # Warm-start ψ cached
    assert ctx._psi_warm is not None
    assert ctx._psi_warm.shape == (ctx.nx, ctx.ny)
    assert np.all(np.isfinite(ctx._psi_warm))


def test_device_context_rejects_bad_grid():
    """nx, ny must be 2^n+1 for FreeGS multigrid."""
    with pytest.raises(ValueError, match="2\\^n"):
        DeviceContext(mastu_config(), nx=64, ny=64)


# ── solve_equilibrium ─────────────────────────────────────────────────────

@pytest.mark.parametrize("factory", DEVICE_FACTORIES)
def test_solve_equilibrium_returns_eq_at_reference(factory):
    dev = factory()
    ctx = DeviceContext(dev)
    eq = solve_equilibrium(ctx, Theta.reference(dev))
    assert eq is not None, (
        f"{dev.name}: reference-θ solve returned None (None means solver failed)."
    )
    # psi finite, axis sensible, plasma current within an order of magnitude
    # of the device's shape-control target.
    psi = np.asarray(eq.psi())
    assert np.all(np.isfinite(psi))
    Ip = eq.plasmaCurrent()
    assert np.isfinite(Ip)
    assert abs(Ip) > 0.3 * dev.shape_control_Ip
    assert abs(Ip) < 3.0 * dev.shape_control_Ip


@pytest.mark.parametrize("factory", DEVICE_FACTORIES)
def test_solve_handles_small_perturbations(factory):
    """θ perturbed by ±20% should still converge for each device."""
    dev = factory()
    ctx = DeviceContext(dev)
    th_ref = Theta.reference(dev)
    th_pert = Theta(
        th_ref.paxis   * 1.10,
        th_ref.Ip      * 1.05,
        th_ref.alpha_m * 0.90,
        th_ref.alpha_n * 1.10,
    )
    eq = solve_equilibrium(ctx, th_pert)
    assert eq is not None
    assert np.all(np.isfinite(np.asarray(eq.psi())))


# ── Failure handling ─────────────────────────────────────────────────────

def test_solve_returns_none_on_diverging_theta():
    """Wildly out-of-range θ should make picard diverge and the solver
    return None (not raise)."""
    dev = diiid_config()
    ctx = DeviceContext(dev)
    bad = Theta(paxis=-1.0, Ip=-1e9, alpha_m=50.0, alpha_n=50.0)
    eq = solve_equilibrium(ctx, bad, maxits=5)
    assert eq is None
