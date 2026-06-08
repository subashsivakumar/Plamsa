"""Grad-Shafranov operator and residual (THESIS_SPEC.md §3.1, §11.2).

    Delta* psi = R d_R(R^-1 d_R psi) + d_ZZ psi
               = d_RR psi - (1/R) d_R psi + d_ZZ psi

The GS equation is ``Delta* psi = RHS`` with ``RHS = -mu0 R^2 p'(psi) - FF'(psi)``.
The relative residual ``||Delta* psi - RHS||_2 / ||Delta* psi||_2`` is the universal
physics sanity check (CLAUDE.md).

``delta_star`` is a pure finite-difference operator and is FD-testable on its own
(see tests/). Mapping parameters to ``RHS`` requires the psi-normalization and the
profile bases and is wired up at Gate G0 (``gs_residual_from_params``).
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float

MU0 = 4.0e-7 * jnp.pi


def _grad(f: Float[Array, "n_r n_z"], h: float, axis: int) -> Float[Array, "n_r n_z"]:
    """Centered first derivative along ``axis`` with spacing ``h`` (1st order at edges)."""
    return jnp.gradient(f, h, axis=axis)


def delta_star(
    psi: Float[Array, "n_r n_z"],
    R: Float[Array, " n_r"],
    Z: Float[Array, " n_z"],
) -> Float[Array, "n_r n_z"]:
    """Apply the Grad-Shafranov operator ``Delta*`` to ``psi`` on a uniform grid.

    Args:
        psi: flux on the (R, Z) grid, axis order (R, Z).
        R: grid R coordinates (m), length ``n_r``, uniformly spaced.
        Z: grid Z coordinates (m), length ``n_z``, uniformly spaced.

    Returns:
        ``Delta* psi`` on the full grid (edges via second-order one-sided stencils).
    """
    dR = float(R[1] - R[0])
    dZ = float(Z[1] - Z[0])
    dpsi_dR = _grad(psi, dR, axis=0)
    d2psi_dR2 = _grad(dpsi_dR, dR, axis=0)
    d2psi_dZ2 = _grad(_grad(psi, dZ, axis=1), dZ, axis=1)
    inv_R = (1.0 / R)[:, None]
    return d2psi_dR2 - inv_R * dpsi_dR + d2psi_dZ2


def gs_residual(
    psi: Float[Array, "n_r n_z"],
    rhs: Float[Array, "n_r n_z"],
    R: Float[Array, " n_r"],
    Z: Float[Array, " n_z"],
    boundary_trim: int = 1,
) -> Float[Array, ""]:
    """Relative L2 GS residual ``||Delta* psi - rhs|| / ||Delta* psi||``.

    Args:
        psi: flux field.
        rhs: the GS right-hand side ``-mu0 R^2 p'(psi) - FF'(psi)`` on the same grid.
        R, Z: grid coordinates.
        boundary_trim: number of boundary rings to drop before taking norms (the
            FD operator is least accurate at the grid edge).

    Returns:
        Scalar relative residual.
    """
    lhs = delta_star(psi, R, Z)
    t = boundary_trim
    if t > 0:
        sl = (slice(t, -t), slice(t, -t))
        lhs, rhs = lhs[sl], rhs[sl]
    num = jnp.linalg.norm(lhs - rhs)
    den = jnp.linalg.norm(lhs) + 1e-30
    return num / den


def gs_residual_from_params(*args, **kwargs):  # noqa: ANN001, ANN201
    """Compute the GS residual directly from ``theta`` (builds RHS from profiles).

    STATUS: STUB (Gate G0). Needs the psi-axis/psi-boundary normalization and the
    (p', FF') basis evaluation to assemble ``RHS`` before calling :func:`gs_residual`.
    """
    raise NotImplementedError(
        "Gate-G0: assemble RHS = -mu0 R^2 p'(psi) - FF'(psi) from theta, then call "
        "gs_residual. Requires psi normalization from the solver."
    )
