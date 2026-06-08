"""sensors.py — external magnetic sensor placement for a device.

For free-boundary reconstruction the sensors live OUTSIDE the plasma —
typically on or just inside the vacuum vessel wall.  Each sensor reads
a scalar B_R, B_Z, or ψ at a specific (R, Z) position.

This module provides one factory:
    ``wall_sensors(ctx, n_bprobes, n_flux_loops)``
sampling positions uniformly in arc length along the device's wall
(which FreeGS ships as ``ctx.tokamak.wall``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .solver import DeviceContext


SensorType = Literal["BR", "BZ", "flux"]


@dataclass
class SensorLayout:
    """List of scalar magnetic sensors at fixed (R, Z) positions."""
    R:     np.ndarray              # (m,) — major radius coordinates
    Z:     np.ndarray              # (m,) — height coordinates
    types: list[SensorType]        # (m,) — one of "BR", "BZ", "flux"

    def __post_init__(self):
        self.R = np.asarray(self.R, dtype=float).ravel()
        self.Z = np.asarray(self.Z, dtype=float).ravel()
        if self.R.shape != self.Z.shape:
            raise ValueError(
                f"R and Z must have equal length, got {self.R.shape} vs {self.Z.shape}"
            )
        if len(self.types) != self.R.size:
            raise ValueError(
                f"types must have length m={self.R.size}, got {len(self.types)}"
            )

    @property
    def m(self) -> int:
        return int(self.R.size)


def _arclen_resample(R: np.ndarray, Z: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample n points uniformly in arc length along a closed (R, Z) loop."""
    R = np.asarray(R, dtype=float).ravel()
    Z = np.asarray(Z, dtype=float).ravel()
    # Close the loop
    Rc = np.concatenate([R, R[:1]])
    Zc = np.concatenate([Z, Z[:1]])
    seg = np.sqrt(np.diff(Rc) ** 2 + np.diff(Zc) ** 2)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s_total = float(s[-1])
    if s_total <= 0:
        raise ValueError("Wall has zero perimeter.")
    s_target = np.linspace(0.0, s_total, int(n), endpoint=False)
    Ro = np.interp(s_target, s, Rc)
    Zo = np.interp(s_target, s, Zc)
    return Ro, Zo


def wall_sensors(
    ctx:           DeviceContext,
    n_bprobes:     int = 24,
    n_flux_loops:  int = 16,
    inward_shift:  float = 0.02,
    min_coil_dist: float = 0.0,
) -> SensorLayout:
    """Place sensors on (or just inside) the device's vacuum vessel wall.

    Returns a SensorLayout with ``2*n_bprobes + n_flux_loops`` entries:
    each B-probe position contributes both a B_R and a B_Z entry; flux
    loops are single ψ readings on a phase-shifted angular grid.

    Parameters
    ----------
    ctx : DeviceContext
        Source of the device wall.
    n_bprobes : int
        Number of physical B-probe positions (each yields 2 scalar
        observations: B_R + B_Z at that (R, Z)).
    n_flux_loops : int
        Number of flux-loop ψ readings.
    inward_shift : float
        Fraction of wall radius to nudge sensors inboard so they sit
        just inside the wall (avoids exact coincidence with wall
        vertices that could trip interpolation).  0.02 = 2% inward
        toward the geometric center of the wall.
    min_coil_dist : float
        Minimum distance (in metres) that each sensor position must be
        from every coil centre.  Sensors that violate this are
        dropped after arc-uniform placement.  Default 0.0 keeps all
        sensors.  Use a positive value to suppress the very large
        Fisher contributions from sensors that happen to land within
        a PF/CS coil's near field (an arc-uniform-placement artefact
        on devices like DIII-D where coils sit close to the wall).
    """
    wall = ctx.tokamak.wall
    if wall is None:
        raise ValueError(
            f"Device {ctx.device.name!r} has no wall; cannot place sensors."
        )
    Rw = np.asarray(wall.R, dtype=float)
    Zw = np.asarray(wall.Z, dtype=float)

    # Nudge inboard toward the centroid so sensors are strictly inside
    # the wall (no edge-coincidence issues in bilinear interpolation).
    Rc, Zc = float(np.mean(Rw)), float(np.mean(Zw))
    Rw = Rw + (Rc - Rw) * float(inward_shift)
    Zw = Zw + (Zc - Zw) * float(inward_shift)

    R_b, Z_b = _arclen_resample(Rw, Zw, n_bprobes)
    # Flux loops on a phase-shifted grid so they don't coincide with B-probes
    R_f_full, Z_f_full = _arclen_resample(Rw, Zw, max(n_flux_loops * 2, 4))
    R_f = R_f_full[1::2][:n_flux_loops]
    Z_f = Z_f_full[1::2][:n_flux_loops]

    R = np.concatenate([R_b, R_b, R_f])
    Z = np.concatenate([Z_b, Z_b, Z_f])
    types: list[SensorType] = (
        ["BR"]   * n_bprobes
        + ["BZ"] * n_bprobes
        + ["flux"] * n_flux_loops
    )

    if min_coil_dist > 0.0:
        coil_R: list[float] = []
        coil_Z: list[float] = []
        for _, coil in ctx.tokamak.coils:
            # Point coils have ``R``, ``Z``; Solenoids have ``Rs``, ``Zsmin``,
            # ``Zsmax``; ShapedCoils have ``R``, ``Z`` of centroid.  Sample
            # each Solenoid as a few points along its axis.
            R_attr = getattr(coil, "R", None)
            Z_attr = getattr(coil, "Z", None)
            if R_attr is not None and Z_attr is not None:
                coil_R.append(float(R_attr))
                coil_Z.append(float(Z_attr))
                continue
            Rs = getattr(coil, "Rs", None)
            zmin = getattr(coil, "Zsmin", None)
            zmax = getattr(coil, "Zsmax", None)
            if Rs is not None and zmin is not None and zmax is not None:
                n_samp = max(2, int(np.ceil(abs(zmax - zmin) / 0.1)))
                for zi in np.linspace(zmin, zmax, n_samp):
                    coil_R.append(float(Rs))
                    coil_Z.append(float(zi))
                continue
            # Unknown coil type — skip the distance check for this coil
        if coil_R:
            cR = np.asarray(coil_R, dtype=float)
            cZ = np.asarray(coil_Z, dtype=float)
            keep_mask = np.ones(R.size, dtype=bool)
            for i in range(R.size):
                d_min = float(np.min(np.hypot(cR - R[i], cZ - Z[i])))
                if d_min < min_coil_dist:
                    keep_mask[i] = False
            n_dropped = int((~keep_mask).sum())
            if n_dropped == R.size:
                raise ValueError(
                    f"min_coil_dist={min_coil_dist} on {ctx.device.name!r} "
                    f"dropped all {R.size} sensors; reduce the threshold."
                )
            if n_dropped > 0:
                R = R[keep_mask]
                Z = Z[keep_mask]
                types = [t for t, k in zip(types, keep_mask) if k]
    return SensorLayout(R=R, Z=Z, types=types)


__all__ = ["SensorLayout", "SensorType", "wall_sensors"]
