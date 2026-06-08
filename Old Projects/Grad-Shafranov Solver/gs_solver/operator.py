"""
operator.py — Discrete Grad-Shafranov operator Δ* for the fixed-boundary solver.

The Grad-Shafranov equation in the fixed-boundary form is:

    Δ*ψ(R, Z) = -μ₀ R j_φ(ψ̄)

where the elliptic operator is:

    Δ*ψ = ∂²ψ/∂R² - (1/R) ∂ψ/∂R + ∂²ψ/∂Z²

Finite-difference stencil (uniform grid, spacing dR, dZ)
---------------------------------------------------------
At interior point (i, j) with R_i = R_1d[i]:

    Δ*ψ ≈  c_L · ψ[i-1,j]  +  c_R · ψ[i+1,j]
          +  c_D · ψ[i,j-1]  +  c_U · ψ[i,j+1]
          +  c_C · ψ[i,j]

where:
    c_L = 1/dR² + 1/(2 R_i dR)      (left  in R — note: larger coeff due to -1/R ψ_R term)
    c_R = 1/dR² - 1/(2 R_i dR)      (right in R)
    c_D = c_U = 1/dZ²                (down / up in Z)
    c_C = -2/dR² - 2/dZ²            (center — diagonal)

Boundary conditions
-------------------
Fixed boundary: ψ = ψ_b = 0 on all exterior / boundary points.
When a neighbour of an interior point is exterior, its known ψ_b value
is moved to the RHS:

    RHS_k  +=  -c_neighbour * ψ_b

Public API
----------
build_laplacian_star(grid)
    Returns (L, idx_map) where:
        L       : scipy sparse CSR matrix, shape (N_int, N_int)
        idx_map : int array (nr, nz), maps (i,j) → row index in L
                  -1 for exterior points

build_boundary_rhs(grid, idx_map, psi_boundary=0.0)
    Returns b_bc : 1D array (N_int,) — boundary contribution to the RHS.
    All entries are 0.0 when psi_boundary=0 (default), but the function
    is retained for generality (non-zero Dirichlet, e.g. debug checks).

find_magnetic_axis(psi_2d, grid)
    Returns (R_axis, Z_axis) — location of ψ maximum inside the plasma.

compute_psinorm(psi_2d, grid)
    Returns psi_norm (nr, nz) — normalised flux ψ̄ ∈ [0, 1]:
        ψ̄ = (ψ - ψ_axis) / (ψ_b - ψ_axis)
    where ψ_b = 0 (Dirichlet value at LCFS) and ψ_axis = max(ψ) inside plasma.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .grids import RectangularGrid


# ── Operator assembly ─────────────────────────────────────────────────────────

def build_laplacian_star(
    grid: RectangularGrid,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Assemble the sparse Δ* operator matrix for all interior grid points.

    Parameters
    ----------
    grid : RectangularGrid
        Must have a boundary mask attached (grid.mask must not be None).

    Returns
    -------
    L : scipy.sparse.csr_matrix, shape (N_int, N_int)
        The discrete Δ* operator acting on the interior DOF vector.
    idx_map : ndarray, shape (nr, nz), dtype int
        Maps grid index (i, j) → row index k in L.
        idx_map[i, j] = -1 for exterior / boundary points.
    """
    grid._require_mask()

    dR = grid.dR
    dZ = grid.dZ
    dR2 = dR * dR
    dZ2 = dZ * dZ

    # Number interior DOFs and build (i,j) → k map
    interior_ij = grid.interior_indices          # shape (N_int, 2)
    N = len(interior_ij)

    idx_map = np.full((grid.nr, grid.nz), -1, dtype=int)
    for k, (i, j) in enumerate(interior_ij):
        idx_map[i, j] = k

    # COO data for sparse assembly
    rows, cols, data = [], [], []

    def _add(r, c, val):
        rows.append(r)
        cols.append(c)
        data.append(val)

    for k, (i, j) in enumerate(interior_ij):
        R_i = grid.R_1d[i]

        c_L = 1.0 / dR2 + 1.0 / (2.0 * R_i * dR)   # (i-1, j)
        c_R = 1.0 / dR2 - 1.0 / (2.0 * R_i * dR)   # (i+1, j)
        c_D = 1.0 / dZ2                               # (i, j-1)
        c_U = 1.0 / dZ2                               # (i, j+1)
        c_C = -2.0 / dR2 - 2.0 / dZ2                 # (i,   j)

        # Center (diagonal)
        _add(k, k, c_C)

        # Left neighbour in R
        if i > 0 and idx_map[i - 1, j] >= 0:
            _add(k, idx_map[i - 1, j], c_L)
        # Right neighbour in R
        if i < grid.nr - 1 and idx_map[i + 1, j] >= 0:
            _add(k, idx_map[i + 1, j], c_R)
        # Down neighbour in Z
        if j > 0 and idx_map[i, j - 1] >= 0:
            _add(k, idx_map[i, j - 1], c_D)
        # Up neighbour in Z
        if j < grid.nz - 1 and idx_map[i, j + 1] >= 0:
            _add(k, idx_map[i, j + 1], c_U)

    L = sp.csr_matrix(
        (np.array(data), (np.array(rows), np.array(cols))),
        shape=(N, N),
    )
    return L, idx_map


def build_boundary_rhs(
    grid: RectangularGrid,
    idx_map: np.ndarray,
    psi_boundary: "float | np.ndarray" = 0.0,
) -> np.ndarray:
    """Boundary correction to the RHS arising from Dirichlet neighbours.

    For each interior point k = (i, j), if a FD-stencil neighbour (i', j')
    is exterior (idx_map[i', j'] == -1), the known ψ_b value is moved to
    the RHS as  b_k -= c_neighbour * psi_b(i', j').

    Parameters
    ----------
    grid         : RectangularGrid (mask attached)
    idx_map      : (nr, nz) int array from build_laplacian_star
    psi_boundary : Dirichlet BC — either:
                     float       : uniform value on all exterior points (default 0.0)
                     ndarray (nr, nz) : spatially varying BC, e.g. an analytic solution.
                       Used by SolovevBenchmark.run_exact to eliminate the LS-fit
                       residual and expose pure O(h²) FD truncation error.

    Returns
    -------
    b_bc : 1D float array, shape (N_int,)
    """
    grid._require_mask()

    scalar_bc = np.isscalar(psi_boundary)

    # Fast-path for the common zero-BC case
    if scalar_bc and psi_boundary == 0.0:
        return np.zeros(len(grid.interior_indices))

    if not scalar_bc:
        psi_bc_arr = np.asarray(psi_boundary, dtype=float)
        assert psi_bc_arr.shape == (grid.nr, grid.nz), (
            f"psi_boundary array shape {psi_bc_arr.shape} != grid shape "
            f"({grid.nr}, {grid.nz})"
        )

    dR = grid.dR
    dZ = grid.dZ
    dR2 = dR * dR
    dZ2 = dZ * dZ

    interior_ij = grid.interior_indices
    N    = len(interior_ij)
    b_bc = np.zeros(N)

    def _bc(ii: int, jj: int) -> float:
        """Return Dirichlet value at exterior grid point (ii, jj)."""
        if scalar_bc:
            return float(psi_boundary)
        # Clamp to valid grid index (i==0 edge case: left ghost cell)
        ii_c = max(0, min(ii, grid.nr - 1))
        jj_c = max(0, min(jj, grid.nz - 1))
        return float(psi_bc_arr[ii_c, jj_c])

    for k, (i, j) in enumerate(interior_ij):
        R_i = grid.R_1d[i]

        c_L = 1.0 / dR2 + 1.0 / (2.0 * R_i * dR)
        c_R = 1.0 / dR2 - 1.0 / (2.0 * R_i * dR)
        c_D = 1.0 / dZ2
        c_U = 1.0 / dZ2

        if i == 0 or idx_map[i - 1, j] < 0:
            b_bc[k] -= c_L * _bc(i - 1, j)
        if i == grid.nr - 1 or idx_map[i + 1, j] < 0:
            b_bc[k] -= c_R * _bc(i + 1, j)
        if j == 0 or idx_map[i, j - 1] < 0:
            b_bc[k] -= c_D * _bc(i, j - 1)
        if j == grid.nz - 1 or idx_map[i, j + 1] < 0:
            b_bc[k] -= c_U * _bc(i, j + 1)

    return b_bc


# ── Post-processing helpers ───────────────────────────────────────────────────

def find_magnetic_axis(
    psi_2d: np.ndarray,
    grid: RectangularGrid,
) -> tuple[float, float]:
    """Locate the magnetic axis as the point of maximum ψ inside the plasma.

    In the fixed-boundary formulation with ψ_b = 0, the magnetic axis has
    ψ > 0 (maximum), so argmax gives the axis location.

    Parameters
    ----------
    psi_2d : ndarray, shape (nr, nz)
    grid   : RectangularGrid with mask attached

    Returns
    -------
    R_axis, Z_axis : float [m]
    """
    grid._require_mask()
    # Mask exterior points so argmax finds maximum inside plasma
    psi_masked = np.where(grid.mask, psi_2d, -np.inf)
    idx = np.unravel_index(np.argmax(psi_masked), psi_masked.shape)
    return float(grid.R_1d[idx[0]]), float(grid.Z_1d[idx[1]])


def compute_psinorm(
    psi_2d: np.ndarray,
    grid: RectangularGrid,
) -> np.ndarray:
    """Compute normalised poloidal flux ψ̄ ∈ [0, 1].

        ψ̄ = (ψ - ψ_axis) / (ψ_b - ψ_axis)

    where:
        ψ_b    = 0.0  (Dirichlet value at the LCFS, fixed boundary)
        ψ_axis = max(ψ) inside the plasma

    ψ̄ = 0 at the magnetic axis, ψ̄ = 1 at the LCFS.
    Values outside the plasma are set to 1.0 (boundary value).

    Parameters
    ----------
    psi_2d : ndarray, shape (nr, nz)
    grid   : RectangularGrid with mask attached

    Returns
    -------
    psinorm : ndarray, shape (nr, nz)
    """
    grid._require_mask()

    psi_axis = float(np.max(psi_2d[grid.mask]))  # type: ignore[index]
    psi_b    = 0.0                                # Dirichlet BC

    denom = psi_b - psi_axis   # negative (ψ_axis > 0 > ψ_b conceptually)

    if abs(denom) < 1e-30:
        # Degenerate: return zeros (flat ψ field)
        return np.zeros_like(psi_2d)

    psinorm = (psi_2d - psi_axis) / denom
    # Outside plasma: set to boundary value 1.0
    psinorm = np.where(grid.mask, psinorm, 1.0)
    # Clip to [0, 1] — tiny overshoots from FD near axis
    return np.clip(psinorm, 0.0, 1.0)
