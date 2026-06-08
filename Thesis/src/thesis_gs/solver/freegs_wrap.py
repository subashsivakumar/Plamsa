"""Thin, deterministic wrapper around FreeGS (THESIS_SPEC.md §6 solver/).

Produces equilibria for dataset generation and the PDE-correction gate. Kept thin:
parameterization lives in :mod:`thesis_gs.forward.params`, observation in
:mod:`thesis_gs.forward.observables`; this module only drives the solver.

Known caveat to verify at G0: some FreeGS releases (0.8.x) shipped a bug in
``critical.py`` affecting X-point/axis finding. Pin the version in ``pyproject.toml``
and check axis/boundary detection on the smoke equilibrium before trusting outputs.

STATUS: STUB. Wiring this to FreeGS and reproducing a smoke equilibrium is the
exp01 Gate-G0 deliverable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from thesis_gs.forward.params import GSParams
from thesis_gs.geometry.machines import MachineTemplate


@dataclass(frozen=True)
class EquilibriumResult:
    """Result of one GS solve.

    Attributes:
        R, Z: grid coordinates (m).
        psi: flux on the (R, Z) grid (axis order (R, Z)), Wb.
        psi_axis, psi_bdy: flux at the magnetic axis and plasma boundary, Wb.
        converged: whether the solver reported convergence.
    """

    R: np.ndarray
    Z: np.ndarray
    psi: np.ndarray
    psi_axis: float
    psi_bdy: float
    converged: bool


def solve_equilibrium(
    template: MachineTemplate,
    params: GSParams,
    *,
    n_r: int | None = None,
    n_z: int | None = None,
    seed: int = 0,
) -> EquilibriumResult:
    """Solve the GS equation for ``params`` on ``template`` and return the flux field.

    Determinism: fix all FreeGS solver options and initial guesses from ``seed`` so
    repeated calls reproduce bit-for-bit (Gate G0-i).

    STATUS: STUB (exp01, Gate G0).
    """
    raise NotImplementedError(
        "Gate-G0 (exp01): drive FreeGS to a converged equilibrium and return "
        "EquilibriumResult. Ensure deterministic options for reproducibility."
    )
