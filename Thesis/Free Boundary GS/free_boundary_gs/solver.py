"""solver.py — clean free-boundary GS solver around FreeGS.

Forward problem:
    θ = (paxis [Pa], Ip [A], alpha_m, alpha_n)
    G(θ) = solve_equilibrium(device, θ) → freegs.Equilibrium

Each device's coil currents are determined ONCE per device by shape
control on a reference θ_ref (typical operating point).  Currents are
frozen on the device's tokamak afterwards; subsequent solves at
different θ use those frozen currents — matches the realistic
operator-controlled scenario (coils are pre-programmed; plasma profile
responds based on physics we don't model exactly).

This module returns the bare ``freegs.Equilibrium`` object — no
custom result dataclass.  Callers can extract what they need
(``eq.psi()``, ``eq.psi_axis``, ``eq.plasmaCurrent()``, etc.) directly.
"""
from __future__ import annotations

import warnings
from typing import NamedTuple, Optional

import numpy as np
from freegs import boundary, control, equilibrium, jtor, picard
from freegs.machine import Machine
from freegs.equilibrium import Equilibrium

from .device_configs import DeviceConfig


# ── one-time bug-patch check (FreeGS 0.8.2 critical.py line 149) ──────────

def _assert_critical_patched() -> None:
    import inspect
    from freegs import critical
    src = inspect.getsource(critical.find_critical)
    if "J[1, 0] = -Bz / R1 + f(R1, Z1, dx=2) / R1" in src:
        raise RuntimeError(
            "freegs.critical.find_critical contains the unpatched indexing "
            "bug (line ~149).  Replace\n"
            "    J[1, 0] = -Bz / R1 + f(R1, Z1, dx=2) / R1\n"
            "with\n"
            "    J[1, 0] = -Bz / R1 + f(R1, Z1, dx=2)[0][0] / R1"
        )


_assert_critical_patched()


# ── theta vector ──────────────────────────────────────────────────────────

class Theta(NamedTuple):
    """The 4-parameter free-boundary plasma state."""
    paxis:   float    # pressure on axis [Pa]
    Ip:      float    # plasma current [A]
    alpha_m: float    # ConstrainPaxisIp shape exponent (typical 1.0)
    alpha_n: float    # ConstrainPaxisIp shape exponent (typical 2.0)

    @classmethod
    def reference(cls, device: DeviceConfig) -> "Theta":
        """Reference θ for shape control on this device."""
        return cls(
            paxis=device.shape_control_paxis,
            Ip=device.shape_control_Ip,
            alpha_m=1.0,
            alpha_n=2.0,
        )

    def as_array(self) -> np.ndarray:
        return np.array([self.paxis, self.Ip, self.alpha_m, self.alpha_n],
                        dtype=float)


# ── device context (built once per device) ────────────────────────────────

class DeviceContext:
    """Coils frozen at shape-controlled currents for the device.

    Built ONCE per device by solving a free-boundary equilibrium at
    ``Theta.reference(device)`` with shape control to find appropriate
    coil currents.  Subsequent ``solve()`` calls reuse the frozen
    currents and warm-start ψ.
    """

    def __init__(
        self,
        device:   DeviceConfig,
        nx:       int   = 65,
        ny:       int   = 65,
        rtol:     float = 5e-3,
        maxits:   int   = 200,
    ):
        if not (_is_pow2plus1(nx) and _is_pow2plus1(ny)):
            raise ValueError(
                f"FreeGS multigrid requires nx, ny = 2^n+1; got nx={nx}, ny={ny}."
            )
        self.device   = device
        self.nx, self.ny = int(nx), int(ny)
        self.rtol     = float(rtol)
        self.maxits   = int(maxits)

        # Build a fresh tokamak (coils zeroed) and run shape control
        self.tokamak = device.build_tokamak()
        self._psi_warm: Optional[np.ndarray] = None
        self._run_shape_control()

    def _run_shape_control(self) -> None:
        theta_ref = Theta.reference(self.device)
        eq = equilibrium.Equilibrium(
            tokamak=self.tokamak,
            Rmin=self.device.R_min, Rmax=self.device.R_max,
            Zmin=self.device.Z_min, Zmax=self.device.Z_max,
            nx=self.nx, ny=self.ny,
            boundary=boundary.freeBoundary,
        )
        profiles = jtor.ConstrainPaxisIp(
            eq, theta_ref.paxis, theta_ref.Ip, self.device.fvac,
            alpha_m=theta_ref.alpha_m, alpha_n=theta_ref.alpha_n,
        )
        constrain = control.constrain(
            isoflux=self.device.isoflux(), gamma=1e-12,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            picard.solve(eq, profiles, constrain=constrain,
                          maxits=self.maxits, rtol=self.rtol)
        # Freeze coil currents (no further shape control)
        for _, coil in self.tokamak.coils:
            try:
                coil.control = False
            except AttributeError:
                pass
        self._psi_warm = np.asarray(eq.psi()).copy()


def _is_pow2plus1(n: int) -> bool:
    return n >= 3 and ((n - 1) & (n - 2)) == 0


# ── forward solve ─────────────────────────────────────────────────────────

def solve_equilibrium(
    ctx:    DeviceContext,
    theta:  Theta,
    rtol:   Optional[float] = None,
    maxits: Optional[int]   = None,
) -> Optional[Equilibrium]:
    """Free-boundary solve at this θ with the device's frozen coils.

    Returns the converged ``freegs.Equilibrium``, or None if the solve
    fails (no O-point, divergent Picard, etc.).  Callers should check
    for None before extracting ψ or sensor observations.
    """
    rtol   = float(rtol)   if rtol   is not None else ctx.rtol
    maxits = int(maxits)   if maxits is not None else ctx.maxits

    eq = equilibrium.Equilibrium(
        tokamak=ctx.tokamak,
        Rmin=ctx.device.R_min, Rmax=ctx.device.R_max,
        Zmin=ctx.device.Z_min, Zmax=ctx.device.Z_max,
        nx=ctx.nx, ny=ctx.ny,
        psi=ctx._psi_warm.copy() if ctx._psi_warm is not None else None,
        boundary=boundary.freeBoundary,
    )
    profiles = jtor.ConstrainPaxisIp(
        eq, theta.paxis, theta.Ip, ctx.device.fvac,
        alpha_m=theta.alpha_m, alpha_n=theta.alpha_n,
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            picard.solve(eq, profiles, maxits=maxits, rtol=rtol)
    except (RuntimeError, Exception):
        return None
    if eq.psi_axis is None or not np.all(np.isfinite(eq.psi())):
        return None
    return eq


__all__ = ["Theta", "DeviceContext", "solve_equilibrium"]
