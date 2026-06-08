"""Machine templates (THESIS_SPEC.md §8.1).

Core thesis uses ONE template (default MAST-U) so the multiplicity chapter can
reuse the geometry. A :class:`MachineTemplate` carries the coarse shape and grid
metadata; constructing the actual FreeGS ``Machine`` (coils + walls) is deferred
to :func:`build_freegs_machine`, which lives in the FreeGS-dependent solver path.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MachineTemplate:
    """Coarse machine descriptor.

    Attributes:
        name: registry key.
        R0: major radius (m).
        a: minor radius (m).
        kappa: elongation.
        delta: triangularity.
        r_bounds: (R_min, R_max) grid extent (m).
        z_bounds: (Z_min, Z_max) grid extent (m).
        n_r: default grid points in R (odd for FreeGS).
        n_z: default grid points in Z (odd for FreeGS).
    """

    name: str
    R0: float
    a: float
    kappa: float
    delta: float
    r_bounds: tuple[float, float]
    z_bounds: tuple[float, float]
    n_r: int = 65
    n_z: int = 65


# Literature-level shape parameters; refine against FreeGS built-ins at G0.
_REGISTRY: dict[str, MachineTemplate] = {
    "mastu": MachineTemplate(
        name="mastu",
        R0=0.85,
        a=0.65,
        kappa=2.0,
        delta=0.4,
        r_bounds=(0.1, 2.0),
        z_bounds=(-2.2, 2.2),
    ),
    "iter": MachineTemplate(
        name="iter",
        R0=6.2,
        a=2.0,
        kappa=1.7,
        delta=0.33,
        r_bounds=(3.0, 9.5),
        z_bounds=(-5.0, 5.0),
    ),
}


def get_machine(name: str) -> MachineTemplate:
    """Look up a machine template by name."""
    try:
        return _REGISTRY[name]
    except KeyError as e:
        raise ValueError(f"unknown machine {name!r}; available: {sorted(_REGISTRY)}") from e


def build_freegs_machine(template: MachineTemplate):  # noqa: ANN201 (freegs type)
    """Construct a FreeGS ``Machine`` (coils + wall) from a template.

    STATUS: STUB. Implemented in the FreeGS-dependent path at Gate G0. Prefer
    FreeGS's built-in ``machine.MASTU()`` / ``machine.ITER()`` where available and
    only fall back to a hand-built coil set if a template has no built-in.
    """
    raise NotImplementedError(
        "Gate-G0: build/select the FreeGS Machine for this template "
        "(prefer freegs.machine built-ins). See thesis_gs.solver.freegs_wrap."
    )
