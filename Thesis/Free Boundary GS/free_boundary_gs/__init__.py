"""free_boundary_gs — Free-boundary Grad-Shafranov reconstruction methodology.

A standalone package for free-boundary GS identifiability studies on
multiple tokamak devices, wrapping FreeGS as the forward solver.

Forward problem
---------------
  θ = (paxis, Ip, alpha_m, alpha_n)        --- 4-dim physical parameters
  y = magnetic-sensor readings on the wall  --- ~50-100 scalar observations
  G(θ) = solve free-boundary equilibrium, observe sensors

Devices supported out of the box:
  mastu_config()    --- MAST-Upgrade (small spherical, ~1 MA)
  diiid_config()    --- DIII-D (mid-size conventional, ~1.5 MA)
  iter_lit_config() --- ITER (literature-coded, 15 MA)

Minimal usage
-------------
    from free_boundary_gs import (
        diiid_config, DeviceContext, wall_sensors, ForwardMap, Theta,
    )
    ctx    = DeviceContext(diiid_config())
    layout = wall_sensors(ctx, n_bprobes=24, n_flux_loops=16)
    fm     = ForwardMap(ctx, layout)
    y      = fm(Theta(paxis=3e4, Ip=1.5e6, alpha_m=1.0, alpha_n=2.0))
    J      = fm.jacobian(Theta(paxis=3e4, Ip=1.5e6, alpha_m=1.0, alpha_n=2.0))

Requires FreeGS >= 0.8 with the one-line ``critical.py`` patch
documented in ``solver.py``.
"""
from .device_configs import (
    DeviceConfig,
    mastu_config, diiid_config, iter_lit_config,
    get_device, DEVICE_REGISTRY,
)
from .solver  import Theta, DeviceContext, solve_equilibrium
from .sensors import SensorLayout, SensorType, wall_sensors
from .forward import ForwardMap, observe
from .identifiability import (
    relative_noise,
    fisher_information,
    FisherSpectrum,
    eigenanalysis,
    posterior_covariance,
    sloppy_direction, stiff_direction,
    signed_eigvec_alignment,
)

__all__ = [
    # Device configs
    "DeviceConfig",
    "mastu_config", "diiid_config", "iter_lit_config",
    "get_device", "DEVICE_REGISTRY",
    # Solver
    "Theta", "DeviceContext", "solve_equilibrium",
    # Sensors
    "SensorLayout", "SensorType", "wall_sensors",
    # Forward
    "ForwardMap", "observe",
    # Identifiability
    "relative_noise", "fisher_information",
    "FisherSpectrum", "eigenanalysis", "posterior_covariance",
    "sloppy_direction", "stiff_direction", "signed_eigvec_alignment",
]
