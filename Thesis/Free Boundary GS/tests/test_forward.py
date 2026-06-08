"""Tests for sensors.py + forward.py — sensor layout and θ → y map.

Parametrized over MAST-U, DIII-D, ITER.  Validates:
  - wall sensors get placed without errors and inside the wall envelope
  - ForwardMap(theta_ref) returns a finite (m,) vector of expected shape
  - ForwardMap.jacobian(theta_ref) returns a finite (m, 4) matrix
  - Per-mode Jacobian columns differ qualitatively (not all the same)

Cost: ~30-60 s total (each Jacobian = 8 free-boundary solves).
"""
from __future__ import annotations

import numpy as np
import pytest

freegs = pytest.importorskip("freegs")

from free_boundary_gs import (
    mastu_config, diiid_config, iter_lit_config,
    DeviceContext, Theta, wall_sensors, ForwardMap, SensorLayout,
)


DEVICE_FACTORIES = [
    pytest.param(mastu_config,    id="MAST-U"),
    pytest.param(diiid_config,    id="DIII-D"),
    pytest.param(iter_lit_config, id="ITER"),
]


# ── sensor layout ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("factory", DEVICE_FACTORIES)
def test_wall_sensors_counts(factory):
    ctx = DeviceContext(factory())
    layout = wall_sensors(ctx, n_bprobes=10, n_flux_loops=8)
    # m = 2*n_bprobes + n_flux_loops
    assert layout.m == 28
    types = list(layout.types)
    assert types.count("BR")   == 10
    assert types.count("BZ")   == 10
    assert types.count("flux") == 8


@pytest.mark.parametrize("factory", DEVICE_FACTORIES)
def test_wall_sensors_inside_grid(factory):
    dev = factory()
    ctx = DeviceContext(dev)
    layout = wall_sensors(ctx, n_bprobes=12, n_flux_loops=8)
    assert (layout.R >= dev.R_min).all()
    assert (layout.R <= dev.R_max).all()
    assert (layout.Z >= dev.Z_min).all()
    assert (layout.Z <= dev.Z_max).all()


def test_sensor_layout_shape_checks():
    with pytest.raises(ValueError):
        SensorLayout(R=np.zeros(4), Z=np.zeros(3), types=["BR"]*4)
    with pytest.raises(ValueError):
        SensorLayout(R=np.zeros(4), Z=np.zeros(4), types=["BR", "BZ"])


# ── ForwardMap ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("factory", DEVICE_FACTORIES)
def test_forward_map_returns_finite_y(factory):
    dev = factory()
    ctx = DeviceContext(dev)
    layout = wall_sensors(ctx, n_bprobes=12, n_flux_loops=8)
    fm = ForwardMap(ctx, layout)
    y = fm(Theta.reference(dev))
    assert y.shape == (layout.m,)
    assert np.all(np.isfinite(y))
    assert fm.n_obs == layout.m
    assert fm.n_params == 4


@pytest.mark.parametrize("factory", DEVICE_FACTORIES)
def test_forward_map_jacobian_finite_and_distinct(factory):
    dev = factory()
    ctx = DeviceContext(dev)
    layout = wall_sensors(ctx, n_bprobes=12, n_flux_loops=8)
    fm = ForwardMap(ctx, layout)
    J = fm.jacobian(Theta.reference(dev), eps_rel=1e-3)
    assert J.shape == (layout.m, 4)
    assert np.all(np.isfinite(J)), (
        f"{dev.name}: FD Jacobian has NaN columns — some perturbed solves failed."
    )
    # Columns should be linearly independent.  Test via the smallest
    # singular value of J: must be non-zero (column rank 4).
    sv = np.linalg.svd(J, compute_uv=False)
    assert sv.shape == (4,)
    assert sv.min() > 0, (
        f"{dev.name}: smallest singular value of FD Jacobian is 0; columns "
        f"are linearly dependent — implies a numerically zero perturbation "
        f"response in some θ direction."
    )


def test_forward_map_nan_on_bad_theta():
    dev = diiid_config()
    ctx = DeviceContext(dev)
    layout = wall_sensors(ctx, n_bprobes=12, n_flux_loops=8)
    fm = ForwardMap(ctx, layout, maxits=5)
    bad = Theta(paxis=-1.0, Ip=-1e9, alpha_m=50.0, alpha_n=50.0)
    y = fm(bad)
    assert y.shape == (layout.m,)
    assert np.all(np.isnan(y))
