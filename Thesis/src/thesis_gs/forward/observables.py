"""Observation operators: psi(R, Z) -> y (THESIS_SPEC.md §3.3).

Observables concatenate:
  - y_FL  flux-loop signals       : psi evaluated (interpolated) at loop positions.
  - y_BP  poloidal-field probes   : B_pol = (-d_Z psi / R, d_R psi / R) projected
                                     onto each probe's orientation.
  - y_Rog Rogowski coil           : total enclosed plasma current I_p.
  - y_MSE (optional)              : motional-Stark-effect pitch angles.

STATUS: STUB. Implementing and validating these operators to < 1e-6 against the
Solov'ev analytic equilibrium is a Gate-G0 deliverable (THESIS_SPEC.md §12, G0-ii).
Implement with care: the FD-test in tests/test_forward.py must exercise the
gradients of this map (it feeds the DINO Jacobian).
"""

from __future__ import annotations

from jaxtyping import Array, Float

from thesis_gs.geometry.sensors import SensorSet


def observe(
    psi: Float[Array, "n_r n_z"],
    R: Float[Array, " n_r"],
    Z: Float[Array, " n_z"],
    sensors: SensorSet,
    I_p: Float[Array, ""],
) -> Float[Array, " m"]:
    """Map a flux field to the stacked observable vector ``y``.

    Args:
        psi: poloidal flux on the (R, Z) grid, axis order (R, Z). Units: Wb.
        R: grid R coordinates (m), length ``n_r``.
        Z: grid Z coordinates (m), length ``n_z``.
        sensors: sensor inventory (flux loops, B-probes, Rogowski).
        I_p: total plasma current (A), used for the Rogowski channel.

    Returns:
        Stacked observables ``y`` of length ``m = m_FL + m_BP + (1 if rogowski)``,
        in the order [flux loops, B-probes, Rogowski].
    """
    raise NotImplementedError(
        "Gate-G0 deliverable: implement psi->y operators and validate to < 1e-6 "
        "against Solov'ev (THESIS_SPEC.md §12). See module docstring."
    )
