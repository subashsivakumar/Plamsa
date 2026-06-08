"""Magnetic diagnostic inventory: flux loops, B-probes, Rogowski (THESIS_SPEC.md §3.3, §8.4).

A :class:`SensorSet` is a serializable description of *where* signals are measured.
The actual ``psi -> y`` evaluation lives in :mod:`thesis_gs.forward.observables`.

Positions here are placed on an ellipse just outside the plasma as a reasonable
default. Matching the real MAST-U inventory exposed by FreeGS is a G0 refinement
(THESIS_SPEC.md §8.4); the API is stable, only the coordinates change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from thesis_gs.geometry.machines import MachineTemplate


@dataclass(frozen=True)
class SensorSet:
    """Sensor positions and orientations (static geometry; plain NumPy arrays).

    Attributes:
        flux_loops_R, flux_loops_Z: flux-loop coordinates (m).
        b_probes_R, b_probes_Z: B-probe coordinates (m).
        b_probes_angle: measured B-component orientation at each probe (rad),
            measured from the +R axis in the (R, Z) plane.
        rogowski: whether a Rogowski (total I_p) channel is present.
    """

    flux_loops_R: np.ndarray
    flux_loops_Z: np.ndarray
    b_probes_R: np.ndarray
    b_probes_Z: np.ndarray
    b_probes_angle: np.ndarray
    rogowski: bool = True

    @property
    def m(self) -> int:
        """Total number of scalar observables ``m``."""
        return len(self.flux_loops_R) + len(self.b_probes_R) + int(self.rogowski)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable representation."""
        return {
            "flux_loops_R": self.flux_loops_R.tolist(),
            "flux_loops_Z": self.flux_loops_Z.tolist(),
            "b_probes_R": self.b_probes_R.tolist(),
            "b_probes_Z": self.b_probes_Z.tolist(),
            "b_probes_angle": self.b_probes_angle.tolist(),
            "rogowski": self.rogowski,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SensorSet:
        """Inverse of :meth:`to_dict`."""
        return cls(
            flux_loops_R=np.asarray(d["flux_loops_R"], dtype=float),
            flux_loops_Z=np.asarray(d["flux_loops_Z"], dtype=float),
            b_probes_R=np.asarray(d["b_probes_R"], dtype=float),
            b_probes_Z=np.asarray(d["b_probes_Z"], dtype=float),
            b_probes_angle=np.asarray(d["b_probes_angle"], dtype=float),
            rogowski=bool(d["rogowski"]),
        )


def default_sensor_set(
    template: MachineTemplate,
    n_flux_loops: int = 20,
    n_b_probes: int = 15,
    rogowski: bool = True,
    gap: float = 1.2,
) -> SensorSet:
    """Place sensors on an ellipse just outside the plasma boundary.

    Flux loops are spread uniformly in poloidal angle; B-probes sit at offset
    angles and measure the locally tangential field component (a stand-in until
    the real per-probe orientations are wired in at G0).

    Args:
        template: machine template (provides R0, a, kappa).
        n_flux_loops: number of flux loops.
        n_b_probes: number of B-probes.
        rogowski: include the Rogowski channel.
        gap: ellipse scaling relative to the plasma minor radius (>1 = outside).

    Returns:
        A :class:`SensorSet`.
    """
    R0, a, kappa = template.R0, template.a, template.kappa
    aR, aZ = gap * a, gap * a * kappa

    th_fl = np.linspace(0.0, 2.0 * np.pi, n_flux_loops, endpoint=False)
    fl_R = R0 + aR * np.cos(th_fl)
    fl_Z = aZ * np.sin(th_fl)

    th_bp = np.linspace(0.0, 2.0 * np.pi, n_b_probes, endpoint=False) + np.pi / n_b_probes
    bp_R = R0 + aR * np.cos(th_bp)
    bp_Z = aZ * np.sin(th_bp)
    # Tangent direction on the ellipse: d/dtheta (aR cos, aZ sin) = (-aR sin, aZ cos).
    bp_angle = np.arctan2(aZ * np.cos(th_bp), -aR * np.sin(th_bp))

    return SensorSet(
        flux_loops_R=fl_R,
        flux_loops_Z=fl_Z,
        b_probes_R=bp_R,
        b_probes_Z=bp_Z,
        b_probes_angle=bp_angle,
        rogowski=rogowski,
    )
