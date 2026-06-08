"""
grids.py — Rectangular (R, Z) computational grid for the GS finite-difference solver.

Indexing convention
-------------------
All 2D arrays use shape (nr, nz) with indexing='ij':
    grid[i, j]  ↔  R = R_1d[i],  Z = Z_1d[j]

This means:
    RR[i, :] = R_1d[i]   for all j   (R varies along axis 0)
    ZZ[:, j] = Z_1d[j]   for all i   (Z varies along axis 1)

The FD discretisation in operator.py follows the same convention.

Mask convention
---------------
    mask[i, j] = True   → interior plasma point  (gets the GS finite-difference equation)
    mask[i, j] = False  → exterior / boundary point  (gets Dirichlet ψ = ψ_b)
"""
from __future__ import annotations

from typing import Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .geometry import PlasmaBoundary
    from .config import GSConfig, GridConfig


class RectangularGrid:
    """Uniform rectangular grid in (R, Z) with an optional plasma interior mask.

    Parameters
    ----------
    nr, nz         : grid point counts in R and Z
    R_min, R_max   : computational domain bounds in R [m]
    Z_min, Z_max   : computational domain bounds in Z [m]

    Attributes (available after attach_boundary)
    ---------------------------------------------
    mask     : bool array (nr, nz) — True inside plasma
    boundary : the PlasmaBoundary object used to create the mask
    """

    def __init__(
        self,
        nr: int,
        nz: int,
        R_min: float,
        R_max: float,
        Z_min: float,
        Z_max: float,
    ) -> None:
        self.nr    = int(nr)
        self.nz    = int(nz)
        self.R_min = float(R_min)
        self.R_max = float(R_max)
        self.Z_min = float(Z_min)
        self.Z_max = float(Z_max)

        self.R_1d = np.linspace(R_min, R_max, nr)
        self.Z_1d = np.linspace(Z_min, Z_max, nz)
        self.dR   = float(self.R_1d[1] - self.R_1d[0])
        self.dZ   = float(self.Z_1d[1] - self.Z_1d[0])

        # 2D meshgrid — shape (nr, nz), indexing='ij'
        self.RR, self.ZZ = np.meshgrid(self.R_1d, self.Z_1d, indexing="ij")

        # Set by attach_boundary()
        self.mask:     Optional[np.ndarray]  = None
        self.boundary: Optional[PlasmaBoundary] = None

    # ── boundary attachment ───────────────────────────────────────────────────

    def attach_boundary(self, boundary: "PlasmaBoundary") -> "RectangularGrid":
        """Compute the interior mask and attach the boundary object.

        Returns self so calls can be chained:
            grid = RectangularGrid(...).attach_boundary(bdy)
        """
        self.boundary = boundary
        self.mask     = boundary.is_inside(self.RR, self.ZZ)
        return self

    # ── derived properties ────────────────────────────────────────────────────

    @property
    def shape(self) -> tuple[int, int]:
        """Grid shape (nr, nz)."""
        return (self.nr, self.nz)

    @property
    def n_interior(self) -> int:
        """Number of interior (plasma) grid points."""
        self._require_mask()
        return int(self.mask.sum())  # type: ignore[union-attr]

    @property
    def fill_fraction(self) -> float:
        """Fraction of all grid points that lie inside the plasma."""
        return self.n_interior / (self.nr * self.nz)

    @property
    def interior_indices(self) -> np.ndarray:
        """(N_interior, 2) array of (i, j) index pairs for plasma points."""
        self._require_mask()
        return np.argwhere(self.mask)

    # ── coordinate helpers ────────────────────────────────────────────────────

    def R_at(self, i: int) -> float:
        """R coordinate [m] at grid index i."""
        return float(self.R_1d[i])

    def Z_at(self, j: int) -> float:
        """Z coordinate [m] at grid index j."""
        return float(self.Z_1d[j])

    def nearest_index(self, R: float, Z: float) -> tuple[int, int]:
        """Return (i, j) grid indices closest to physical point (R, Z)."""
        i = int(np.argmin(np.abs(self.R_1d - R)))
        j = int(np.argmin(np.abs(self.Z_1d - Z)))
        return i, j

    # ── internal ──────────────────────────────────────────────────────────────

    def _require_mask(self) -> None:
        if self.mask is None:
            raise RuntimeError(
                "No mask available. Call attach_boundary(boundary) first."
            )

    # ── string repr ───────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        mask_info = (
            f", {self.n_interior} interior pts ({self.fill_fraction*100:.1f}%)"
            if self.mask is not None
            else " [no boundary attached]"
        )
        return (
            f"RectangularGrid({self.nr}×{self.nz}, "
            f"R=[{self.R_min:.2f}, {self.R_max:.2f}], "
            f"Z=[{self.Z_min:.2f}, {self.Z_max:.2f}]{mask_info})"
        )


# ── Factory function ──────────────────────────────────────────────────────────

def make_grid(
    config: "GSConfig | GridConfig",
    boundary: Optional["PlasmaBoundary"] = None,
) -> RectangularGrid:
    """Build a RectangularGrid from a GSConfig or GridConfig.

    Parameters
    ----------
    config   : GSConfig or GridConfig
    boundary : optional PlasmaBoundary — if provided, attach_boundary is called.

    Returns
    -------
    RectangularGrid (with mask if boundary was given)
    """
    from .config import GridConfig, GSConfig  # local import avoids circularity

    if isinstance(config, GSConfig):
        gc = config.grid
    elif isinstance(config, GridConfig):
        gc = config
    else:
        raise TypeError(f"Expected GSConfig or GridConfig, got {type(config).__name__}.")

    grid = RectangularGrid(gc.nr, gc.nz, gc.R_min, gc.R_max, gc.Z_min, gc.Z_max)
    if boundary is not None:
        grid.attach_boundary(boundary)
    return grid
