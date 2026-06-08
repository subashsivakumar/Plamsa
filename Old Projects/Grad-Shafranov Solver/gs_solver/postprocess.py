"""
postprocess.py — Derived physical quantities from a converged GS equilibrium.

Maps an EquilibriumResult into magnetic-field components and flux-surface
geometry.  Pipeline-critical: the diagnostics module (Phase 6) consumes
``compute_magnetic_field`` to evaluate B_R / B_Z at sensor locations.

Conventions
-----------
- Arrays are shape ``(nr, nz)`` with ``indexing='ij'`` — R varies along axis 0,
  Z along axis 1.  Matches ``RectangularGrid`` and ``operator.py``.
- All quantities are returned on the FULL computational grid.  Values at points
  outside the plasma mask (``result.grid.mask == False``) are set to 0,
  consistent with the fixed-boundary formulation where ψ is undefined outside
  the LCFS.
- Magnetic field in SI [T].  No B_φ in v1: that requires F(ψ) from a
  p'(ψ) + FF'(ψ) split, which is deferred to v2.

Physics
-------
Poloidal field from the flux function ψ(R, Z):

    B_R = -(1/R) ∂ψ/∂Z
    B_Z =  (1/R) ∂ψ/∂R
    B_pol = √(B_R² + B_Z²)

Finite differences
------------------
``np.gradient`` provides second-order central differences on the interior with
second-order one-sided stencils at the boundaries, matching the FD order of
the GS operator in ``operator.py`` (Δ*).  Truncation error scales as O(h²).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .solver import EquilibriumResult


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class MagneticField:
    """Poloidal magnetic-field components on the GS grid.

    Attributes
    ----------
    BR    : ndarray (nr, nz) — radial field component [T]
    BZ    : ndarray (nr, nz) — vertical field component [T]
    Bpol  : ndarray (nr, nz) — poloidal magnitude √(BR² + BZ²) [T]

    Notes
    -----
    Exterior points (where the plasma mask is False) are exactly 0.
    No B_φ in v1 — it requires F(ψ) from the p'/FF' split (v2).
    """
    BR:   np.ndarray
    BZ:   np.ndarray
    Bpol: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.BR.shape


# ── Magnetic field from ψ ────────────────────────────────────────────────────

def compute_magnetic_field(result: "EquilibriumResult") -> MagneticField:
    """Compute (B_R, B_Z, B_pol) from a converged GS equilibrium.

    Uses second-order central finite differences via ``np.gradient`` on the
    full computational grid, then zeros out points outside the plasma mask.

        B_R = -(1/R) ∂ψ/∂Z
        B_Z =  (1/R) ∂ψ/∂R

    Parameters
    ----------
    result : EquilibriumResult
        Converged solver output. Must carry ``psi`` and ``grid`` with mask
        attached.

    Returns
    -------
    MagneticField with BR, BZ, Bpol of shape (nr, nz). Exterior set to 0.
    """
    grid = result.grid
    if grid.mask is None:
        raise RuntimeError(
            "EquilibriumResult.grid has no mask attached. "
            "Call grid.attach_boundary(boundary) before computing B."
        )

    psi  = np.asarray(result.psi, dtype=float)
    R_1d = grid.R_1d
    Z_1d = grid.Z_1d
    RR   = grid.RR
    mask = grid.mask

    # Second-order central FD on interior, second-order one-sided at edges
    dpsi_dR = np.gradient(psi, R_1d, axis=0)   # ∂ψ/∂R, shape (nr, nz)
    dpsi_dZ = np.gradient(psi, Z_1d, axis=1)   # ∂ψ/∂Z, shape (nr, nz)

    inv_R = 1.0 / RR
    BR_full = -inv_R * dpsi_dZ
    BZ_full =  inv_R * dpsi_dR

    # Zero out exterior — ψ is undefined outside the LCFS in fixed-boundary v1
    BR = np.where(mask, BR_full, 0.0)
    BZ = np.where(mask, BZ_full, 0.0)
    Bpol = np.sqrt(BR * BR + BZ * BZ)

    return MagneticField(BR=BR, BZ=BZ, Bpol=Bpol)


# ── Flux-surface contours (thesis plots only) ────────────────────────────────

def compute_flux_surfaces(
    result: "EquilibriumResult",
    levels: np.ndarray,
) -> list[np.ndarray]:
    """Extract ψ̄ = const contours from an equilibrium.

    For each requested level, returns the (R, Z) vertices of the contour that
    encloses the magnetic axis.  Disconnected secondary contours at the same
    level (e.g. islands) are discarded — only the longest is kept.

    Intended for thesis plots; not used in the inversion pipeline.

    Parameters
    ----------
    result : EquilibriumResult
    levels : array-like of floats in (0, 1)
        Normalised flux levels at which to extract contours.

    Returns
    -------
    list of ndarray, length = len(levels). Each element has shape (N_k, 2)
    holding (R, Z) coordinates of the contour. Empty (0, 2) array if no
    contour exists at that level.
    """
    # Lazy import — matplotlib is only needed for plotting helpers
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    grid = result.grid
    psinorm = np.asarray(result.psinorm, dtype=float)
    levels  = np.atleast_1d(np.asarray(levels, dtype=float))

    fig = Figure()
    _   = FigureCanvasAgg(fig)
    ax  = fig.add_subplot(111)

    contours: list[np.ndarray] = []
    for level in levels:
        cs = ax.contour(grid.RR, grid.ZZ, psinorm, levels=[float(level)])

        # matplotlib < 3.8 vs >= 3.8 API
        try:
            paths = cs.collections[0].get_paths()
        except AttributeError:
            paths = list(cs.get_paths())

        if not paths:
            contours.append(np.zeros((0, 2)))
            continue

        # Keep the longest contour at this level (axis-enclosing for ψ̄ < 1)
        longest = max(paths, key=lambda p: len(p.vertices))
        contours.append(np.asarray(longest.vertices, dtype=float).copy())

    return contours


# ── Safety factor (deferred to v2) ────────────────────────────────────────────

def compute_safety_factor(*args, **kwargs):
    """Safety factor q(ψ̄). Deferred to v2 (needs F(ψ)).

    The line integral q(ψ) = (1/2π) ∮ (B_φ / R B_pol) dl requires the toroidal
    field B_φ = F(ψ)/R, which is unavailable until the p'(ψ) + FF'(ψ) profile
    split is implemented (CLAUDE.md v1 limitation).
    """
    raise NotImplementedError(
        "Safety factor requires F(ψ) from the p'/FF' split, deferred to v2."
    )
