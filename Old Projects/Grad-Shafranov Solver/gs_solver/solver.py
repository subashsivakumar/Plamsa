"""
solver.py — Fixed-boundary Grad-Shafranov Picard solver.

Algorithm
---------
The GS equation is:

    Δ*ψ = -μ₀ R j_φ(ψ̄)

where ψ̄ = ψ̄(ψ) is the normalised flux (nonlinear dependence on ψ).

Picard iteration (Richardson-type fixed-point loop):

    Given ψ^(n), compute ψ̄^(n) via compute_psinorm.
    Evaluate source  f^(n)[k] = -μ₀ R_k j_φ(ψ̄^(n)[k])  for each interior k.
    Solve linear system  L ψ^(n+1)_vec = f^(n) + b_bc.
    Apply under-relaxation:  ψ^(n+1) ← α ψ^(n+1) + (1-α) ψ^(n).
    Check convergence:  ||ψ^(n+1) - ψ^(n)||_∞ / max(||ψ^(n+1)||_∞, 1) < tol.

The linear system is factorised once (LU via scipy.sparse.linalg.splu) and
reused each iteration — cost O(N) per Picard step after O(N^{1.5}) factorisation.

Public API
----------
EquilibriumResult     — dataclass holding the converged solution
FixedBoundaryGSSolver — main solver class
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .config import GSConfig, SolverConfig
from .grids import RectangularGrid
from .profiles import ProfileModel
from .operator import (
    build_laplacian_star,
    build_boundary_rhs,
    find_magnetic_axis,
    compute_psinorm,
)

MU0 = 4.0e-7 * np.pi   # permeability of free space [H/m]


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class EquilibriumResult:
    """Converged GS equilibrium solution.

    Attributes
    ----------
    psi        : ndarray (nr, nz) — poloidal flux [Wb/rad]
    psinorm    : ndarray (nr, nz) — normalised flux ψ̄ ∈ [0, 1]
    R_axis     : float — R coordinate of magnetic axis [m]
    Z_axis     : float — Z coordinate of magnetic axis [m]
    psi_axis   : float — ψ value at magnetic axis [Wb/rad]
    I_p        : float — total plasma current [A] (derived)
    n_iter     : int   — Picard iterations taken
    residuals  : list[float] — ||Δψ||_rel per iteration
    converged  : bool  — True if tol was met within max_iter
    wall_time  : float — solver wall time [s]
    grid       : RectangularGrid — the grid used
    profile    : ProfileModel — the profile used
    """
    psi:       np.ndarray
    psinorm:   np.ndarray
    R_axis:    float
    Z_axis:    float
    psi_axis:  float
    I_p:       float
    n_iter:    int
    residuals: list[float]
    converged: bool
    wall_time: float
    grid:      RectangularGrid
    profile:   ProfileModel

    def __repr__(self) -> str:
        status = "converged" if self.converged else "NOT converged"
        return (
            f"EquilibriumResult({status}, "
            f"n_iter={self.n_iter}, "
            f"I_p={self.I_p:.3e} A, "
            f"axis=({self.R_axis:.3f}, {self.Z_axis:.3f}) m, "
            f"wall={self.wall_time:.2f}s)"
        )


# ── Solver class ──────────────────────────────────────────────────────────────

class FixedBoundaryGSSolver:
    """Picard iteration solver for the fixed-boundary Grad-Shafranov equation.

    Parameters
    ----------
    grid    : RectangularGrid with boundary mask attached
    profile : ProfileModel (e.g. PolynomialProfile)
    config  : GSConfig or SolverConfig (uses solver sub-config)

    Usage
    -----
    solver = FixedBoundaryGSSolver(grid, profile, config)
    result = solver.solve()
    """

    def __init__(
        self,
        grid:    RectangularGrid,
        profile: ProfileModel,
        config:  GSConfig | SolverConfig,
    ) -> None:
        grid._require_mask()

        self.grid    = grid
        self.profile = profile

        # Unpack solver config
        if isinstance(config, GSConfig):
            sc = config.solver
        elif isinstance(config, SolverConfig):
            sc = config
        else:
            raise TypeError(f"Expected GSConfig or SolverConfig, got {type(config).__name__}.")

        self.max_iter  = sc.max_iter
        self.tol       = sc.tol
        self.alpha     = sc.relaxation    # under-relaxation factor
        self.verbose   = (sc.mode != "production")

        # Assemble and factorise the operator once
        self._L, self._idx_map = build_laplacian_star(grid)
        self._b_bc             = build_boundary_rhs(grid, self._idx_map, psi_boundary=0.0)
        self._lu               = spla.splu(self._L.tocsc())

        # Interior indices for fast scatter/gather
        self._int_ij = grid.interior_indices   # (N, 2)

    # ── public interface ──────────────────────────────────────────────────────

    def solve(
        self,
        psi_init: np.ndarray | None = None,
    ) -> EquilibriumResult:
        """Run the Picard iteration.

        Parameters
        ----------
        psi_init : ndarray (nr, nz), optional
            Initial guess for ψ.  Defaults to zeros (valid start: L is
            negative-definite for realistic positive j_φ sources so the
            solution ψ > 0 inside).

        Returns
        -------
        EquilibriumResult
        """
        t0   = time.perf_counter()
        grid = self.grid

        if psi_init is None:
            psi = np.zeros((grid.nr, grid.nz))
        else:
            psi = np.array(psi_init, dtype=float)

        residuals: list[float] = []
        converged = False

        for iteration in range(1, self.max_iter + 1):
            psi_old = psi.copy()

            # 1. Normalise flux
            psinorm = compute_psinorm(psi, grid)

            # 2. Evaluate j_φ at interior points
            R_int = grid.R_1d[self._int_ij[:, 0]]    # (N,)
            psinorm_int = psinorm[self._int_ij[:, 0], self._int_ij[:, 1]]
            jphi_int    = self.profile.jphi(psinorm_int)

            # 3. Build RHS: f[k] = -μ₀ R_k j_φ^(n)[k]
            rhs = -MU0 * R_int * jphi_int + self._b_bc

            # 4. Solve L ψ_new = rhs
            psi_vec_new = self._lu.solve(rhs)

            # 5. Scatter back to 2D grid
            psi_new = psi_old.copy()
            psi_new[self._int_ij[:, 0], self._int_ij[:, 1]] = psi_vec_new

            # 6. Under-relaxation
            psi = self.alpha * psi_new + (1.0 - self.alpha) * psi_old

            # 7. Convergence check
            delta       = psi - psi_old
            norm_new    = np.max(np.abs(psi[grid.mask]))
            rel_res     = float(np.max(np.abs(delta[grid.mask])) / max(norm_new, 1.0))
            residuals.append(rel_res)

            if self.verbose:
                print(f"  iter {iteration:3d}  rel_res = {rel_res:.3e}")

            if rel_res < self.tol:
                converged = True
                break

        # Final post-processing
        psinorm_final          = compute_psinorm(psi, grid)
        R_axis, Z_axis         = find_magnetic_axis(psi, grid)
        psi_axis               = float(psi[grid.nearest_index(R_axis, Z_axis)])
        I_p                    = self._compute_Ip(psi, grid)
        wall_time              = time.perf_counter() - t0

        return EquilibriumResult(
            psi       = psi,
            psinorm   = psinorm_final,
            R_axis    = R_axis,
            Z_axis    = Z_axis,
            psi_axis  = psi_axis,
            I_p       = I_p,
            n_iter    = iteration,
            residuals = residuals,
            converged = converged,
            wall_time = wall_time,
            grid      = self.grid,
            profile   = self.profile,
        )

    # ── private helpers ───────────────────────────────────────────────────────

    def _compute_Ip(
        self,
        psi: np.ndarray,
        grid: RectangularGrid,
    ) -> float:
        """Compute total plasma current by integrating j_φ over the plasma cross-section.

            I_p = ∫∫ j_φ(ψ̄) dR dZ    [A]

        Evaluates j_φ only at interior points (1-D gather) to stay compatible
        with profiles whose jphi() ignores psinorm and returns a 1-D interior vector
        (e.g. SolovevProfile).
        """
        psinorm = compute_psinorm(psi, grid)
        int_ij  = self._int_ij
        psinorm_int = psinorm[int_ij[:, 0], int_ij[:, 1]]
        jphi_int    = self.profile.jphi(psinorm_int)
        # Integrate: sum(j_φ * dA), dA = dR * dZ
        I_p = float(np.sum(jphi_int) * grid.dR * grid.dZ)
        return I_p
