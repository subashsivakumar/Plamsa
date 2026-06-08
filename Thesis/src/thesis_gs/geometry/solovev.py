"""Solov'ev / Cerfon-Freidberg analytic Grad-Shafranov equilibrium.

This is the ground-truth used for Gate G0: the forward observables must match a
by-hand Solov'ev calculation to < 1e-6, and the GS residual of the analytic field
must be ~machine-epsilon (THESIS_SPEC.md §12, G0).

Cerfon & Freidberg (Phys. Plasmas 17, 032502, 2010) give a closed-form polynomial
``psi(x, y)`` (normalized ``x = R/R0``, ``y = Z/R0``) solving

    Delta* psi = (1 - A) x^2 + A          [the "one size fits all" choice]

as a linear combination ``psi = psi_particular + sum_i c_i psi_i`` of 7 (up-down
symmetric) or 12 (asymmetric) homogeneous polynomials. The coefficients ``c_i`` are
fixed by boundary/shaping constraints (point conditions at the inboard/outboard
midplane and high point, plus curvature conditions from kappa, delta).

STATUS: STUB. Implementing the coefficient solve and the (p', FF') back-out is the
core G0 task; it is pure linear algebra (a small dense solve), so it belongs in
exp03_solovev_validation.py + this module, not in the FreeGS path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from thesis_gs.geometry.machines import MachineTemplate


@dataclass(frozen=True)
class SolovevEquilibrium:
    """Analytic equilibrium sampled on a grid, with the profiles that generated it.

    Attributes:
        R, Z: grid coordinates (m).
        psi: poloidal flux on the (R, Z) grid (axis order (R, Z)).
        A: the Solov'ev shaping constant (sets the p' vs FF' split).
        coeffs: the fitted homogeneous-polynomial coefficients ``c_i``.
    """

    R: np.ndarray
    Z: np.ndarray
    psi: np.ndarray
    A: float
    coeffs: np.ndarray


def solovev_equilibrium(
    template: MachineTemplate,
    A: float = -0.155,
    n_r: int | None = None,
    n_z: int | None = None,
) -> SolovevEquilibrium:
    """Construct the Cerfon-Freidberg analytic equilibrium for ``template``.

    Args:
        template: machine template (provides R0, a/R0 -> epsilon, kappa, delta).
        A: Solov'ev constant; ``A < 0`` gives finite-beta-like, ``A = 0`` force-free
            ``FF'`` only. Default matches the Cerfon-Freidberg ITER example.
        n_r, n_z: grid sizes; default to the template's.

    Returns:
        A :class:`SolovevEquilibrium`.
    """
    raise NotImplementedError(
        "Gate-G0 deliverable: solve the Cerfon-Freidberg coefficient system and "
        "evaluate psi on the grid. See module docstring for the construction."
    )


def solovev_profiles(eq: SolovevEquilibrium):  # noqa: ANN201
    """Return ``(p_prime, FF_prime)`` callables of ``psi_hat`` implied by ``eq``.

    Used to cross-check that the basis-coefficient parameterization can represent
    the analytic profiles, and to drive the GS-residual sanity check.

    STATUS: STUB (Gate G0).
    """
    raise NotImplementedError("Gate-G0 deliverable: back out (p', FF') from the Solov'ev A-split.")
