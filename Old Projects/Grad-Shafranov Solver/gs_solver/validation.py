"""
validation.py — Solov'ev analytic benchmark for the GS solver.

Solov'ev equilibrium
--------------------
The simplest non-trivial analytic family satisfies:

    Δ*ψ = A + B R²

where A, B are constants (the source is *linear in ψ* — meaning j_φ is
prescribed as A + BR², independent of ψ).

The general solution is the sum of a particular solution and the null-space:

    ψ_particular:
        Δ*(R² / 2) = 2           →  contributes  (A/2) R² · (correction)
        Δ*(R⁴)     = 8R²         →  contributes  (B/8) R⁴

    Full particular solution:
        ψ_p = (A/2) R² log R + (B/8) R⁴

    Null-space basis of Δ*:
        φ₁ = 1
        φ₂ = R²
        φ₃ = Z² − R² log R
        φ₄ = R⁴ − 4 R² Z²

    So:  ψ_analytic = ψ_p + c₁φ₁ + c₂φ₂ + c₃φ₃ + c₄φ₄

The constants c₁…c₄ are chosen to make ψ = 0 on the boundary Ω.

For a unit-circle test (R₀=2, r_minor=1, A=1, B=0) the 4 constraints
(outer midplane, inner midplane, top, bottom) over-determine the 4 free
parameters; one consistent choice is used here.

This module provides:
    solovev_rhs(R_grid, Z_grid, A, B)  →  source term  A + B R²
    solovev_psi(R_grid, Z_grid, A, B, coeffs)  →  analytic ψ
    SolovevBenchmark  — run comparison between numeric solver and analytic ψ

Reference
---------
Freidberg, "Ideal MHD", Ch. 6; Shafranov, JETP 1958.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grids import RectangularGrid
from .profiles import ProfileModel
from .geometry import PolygonBoundary


# ── Solov'ev analytic functions ───────────────────────────────────────────────

def solovev_rhs(R: np.ndarray, Z: np.ndarray, A: float, B: float) -> np.ndarray:
    """Source term of the Solov'ev equation: f(R, Z) = A + B R².

    This equals  -μ₀ R j_φ  when  j_φ = -(A + B R²) / (μ₀ R).

    Parameters
    ----------
    R, Z : array-like (same shape)
    A, B : Solov'ev constants

    Returns
    -------
    ndarray, same shape as R.
    """
    R = np.asarray(R, dtype=float)
    return A + B * R * R


def solovev_psi(
    R: np.ndarray,
    Z: np.ndarray,
    A: float,
    B: float,
    coeffs: np.ndarray,
) -> np.ndarray:
    """Analytic Solov'ev solution.

        ψ(R, Z) = ψ_p(R) + c₁ + c₂ R² + c₃ (Z² − R² log R) + c₄ (R⁴ − 4 R² Z²)

    where  ψ_p = (A/8) R² (2 log R − 1) + (B/8) R⁴.

    Parameters
    ----------
    R, Z   : array-like, same shape
    A, B   : Solov'ev source constants
    coeffs : array-like, shape (4,) → [c₁, c₂, c₃, c₄]

    Returns
    -------
    ndarray, same shape as R.
    """
    R = np.asarray(R, dtype=float)
    Z = np.asarray(Z, dtype=float)
    c1, c2, c3, c4 = np.asarray(coeffs, dtype=float)

    logR = np.log(R)

    psi_p = (A / 2.0) * R**2 * logR + (B / 8.0) * R**4

    phi1 = np.ones_like(R)
    phi2 = R**2
    phi3 = Z**2 - R**2 * logR
    phi4 = R**4 - 4.0 * R**2 * Z**2

    return psi_p + c1 * phi1 + c2 * phi2 + c3 * phi3 + c4 * phi4


def fit_solovev_coeffs(
    boundary_points: tuple[np.ndarray, np.ndarray],
    A: float,
    B: float,
) -> np.ndarray:
    """Fit Solov'ev null-space coefficients so ψ = 0 at boundary sample points.

    Uses least-squares fit:  Φ c = -ψ_p,  where Φ[k,:] = [φ₁, φ₂, φ₃, φ₄] at point k.

    Parameters
    ----------
    boundary_points : (R_bdy, Z_bdy) — sample points on ∂Ω
    A, B            : Solov'ev constants

    Returns
    -------
    coeffs : ndarray, shape (4,)
    """
    R_b, Z_b = np.asarray(boundary_points[0]), np.asarray(boundary_points[1])
    logR = np.log(R_b)

    psi_p = (A / 2.0) * R_b**2 * logR + (B / 8.0) * R_b**4

    Phi = np.column_stack([
        np.ones_like(R_b),          # φ₁
        R_b**2,                     # φ₂
        Z_b**2 - R_b**2 * logR,     # φ₃
        R_b**4 - 4.0 * R_b**2 * Z_b**2,  # φ₄
    ])

    # Least-squares: Phi @ c = -psi_p
    coeffs, _, _, _ = np.linalg.lstsq(Phi, -psi_p, rcond=None)
    return coeffs


def make_solovev_boundary(
    A: float,
    B: float,
    coeffs: np.ndarray,
    R_min: float,
    R_max: float,
    Z_min: float,
    Z_max: float,
    n_search: int = 600,
    n_pts: int = 512,
) -> PolygonBoundary:
    """Extract the exact LCFS of a Solov'ev solution as a PolygonBoundary.

    Instead of fitting null-space coefficients to a pre-chosen boundary
    (which leaves a least-squares residual), this function traces the ψ=0
    level set of the analytic solution for the given coefficients.  The
    returned boundary is the *exact* zero-contour, so the solver's Dirichlet
    BC (ψ=0 on ∂Ω) matches the analytic solution to machine precision.
    The benchmark error then reflects only FD truncation error (~O(h²)).

    Parameters
    ----------
    A, B     : Solov'ev source constants
    coeffs   : (4,) null-space coefficients [c₁, c₂, c₃, c₄]
    R_min/max, Z_min/max : search domain (should contain the whole LCFS)
    n_search : resolution of the search grid for contour extraction
    n_pts    : number of boundary vertices in the returned PolygonBoundary

    Returns
    -------
    PolygonBoundary  — the exact ψ=0 level set
    """
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.path import Path as MplPath
    from scipy.interpolate import interp1d

    # ── Evaluate analytic ψ on dense grid ────────────────────────────────────
    R_g = np.linspace(R_min, R_max, n_search)
    Z_g = np.linspace(Z_min, Z_max, n_search)
    RR, ZZ   = np.meshgrid(R_g, Z_g, indexing="ij")
    psi_ana  = solovev_psi(RR, ZZ, A, B, coeffs)

    # Magnetic axis = argmax(ψ) — used to identify the enclosing contour
    idx_max  = np.unravel_index(np.argmax(psi_ana), psi_ana.shape)
    R_axis   = float(R_g[idx_max[0]])
    Z_axis   = float(Z_g[idx_max[1]])

    # ── Extract ψ=0 contour (non-interactive Agg backend) ────────────────────
    fig    = Figure()
    _      = FigureCanvasAgg(fig)
    ax     = fig.add_subplot(111)
    cs     = ax.contour(RR, ZZ, psi_ana, levels=[0.0])

    # Collect all contour segments at the 0.0 level
    try:
        paths = cs.collections[0].get_paths()           # matplotlib < 3.8
    except AttributeError:
        paths = [p for p in cs.get_paths()]             # matplotlib >= 3.8

    if not paths:
        raise RuntimeError(
            "No ψ=0 contour found in the search domain. "
            "Check that the coefficients produce a closed LCFS within "
            f"R∈[{R_min}, {R_max}], Z∈[{Z_min}, {Z_max}]."
        )

    # ── Select the contour that encloses the magnetic axis ───────────────────
    enclosing_verts = None
    for path in sorted(paths, key=lambda p: -len(p.vertices)):
        verts = path.vertices
        if len(verts) < 10:
            continue
        mpl_path = MplPath(verts)
        if mpl_path.contains_point((R_axis, Z_axis)):
            enclosing_verts = verts
            break

    if enclosing_verts is None:
        # Fallback: take the longest contour segment
        enclosing_verts = max(paths, key=lambda p: len(p.vertices)).vertices

    R_raw = enclosing_verts[:, 0]
    Z_raw = enclosing_verts[:, 1]

    # ── Resample to n_pts evenly spaced points ────────────────────────────────
    arc = np.concatenate([
        [0.0],
        np.cumsum(np.hypot(np.diff(R_raw), np.diff(Z_raw))),
    ])
    arc /= arc[-1]
    # Remove any duplicate arc-length values to keep interp1d happy
    _, uniq = np.unique(arc, return_index=True)
    arc   = arc[uniq]
    R_raw = R_raw[uniq]
    Z_raw = Z_raw[uniq]

    s_new = np.linspace(0.0, 1.0, n_pts, endpoint=False)
    R_bdy = interp1d(arc, R_raw, kind="linear")(s_new)
    Z_bdy = interp1d(arc, Z_raw, kind="linear")(s_new)

    return PolygonBoundary(R_bdy, Z_bdy)


# ── Profile wrapper for Solov'ev source ──────────────────────────────────────

class SolovevProfile(ProfileModel):
    """Solov'ev source profile: j_φ = -(A + B R²) / (μ₀ R).

    This profile is NOT a function of ψ̄ — it depends directly on R.
    We abuse the ProfileModel interface: jphi(psinorm) is NOT used.
    Instead, the solver calls jphi_at_RZ(R, Z) for validation purposes.

    For use with FixedBoundaryGSSolver, we need to return j_φ from psinorm.
    That requires knowing R at each interior point; SolovevProfile stores
    a reference to the grid and ignores psinorm entirely.

    Parameters
    ----------
    grid : RectangularGrid (used to recover R from interior DOF order)
    A, B : Solov'ev source constants
    """

    MU0 = 4.0e-7 * np.pi

    def __init__(self, A: float, B: float) -> None:
        self.A = float(A)
        self.B = float(B)
        self._grid: RectangularGrid | None = None

    def attach_grid(self, grid: RectangularGrid) -> "SolovevProfile":
        """Register the grid so jphi(psinorm) can look up R values."""
        self._grid = grid
        return self

    def jphi_at_R(self, R: np.ndarray) -> np.ndarray:
        """j_φ(R) = -(A + B R²) / (μ₀ R)."""
        R = np.asarray(R, dtype=float)
        return -(self.A + self.B * R**2) / (self.MU0 * R)

    def jphi(self, psinorm: np.ndarray) -> np.ndarray:
        """Return j_φ evaluated at grid interior points (psinorm ignored).

        Requires attach_grid() to have been called first.
        """
        if self._grid is None:
            raise RuntimeError("Call attach_grid(grid) before jphi().")
        psinorm = np.asarray(psinorm, dtype=float)
        int_ij  = self._grid.interior_indices
        R_int   = self._grid.R_1d[int_ij[:, 0]]
        return self.jphi_at_R(R_int)

    @property
    def parameter_vector(self) -> np.ndarray:
        return np.array([self.A, self.B])

    def set_parameter_vector(self, theta: np.ndarray) -> None:
        self.A, self.B = float(theta[0]), float(theta[1])

    def __repr__(self) -> str:
        return f"SolovevProfile(A={self.A}, B={self.B})"


# ── Benchmark dataclass ───────────────────────────────────────────────────────

@dataclass
class SolovevBenchmark:
    """Comparison between numeric GS solve and Solov'ev analytic solution.

    Attributes
    ----------
    psi_numeric  : ndarray (nr, nz)
    psi_analytic : ndarray (nr, nz)
    error_abs    : ndarray (nr, nz)  — |ψ_num − ψ_ana| inside plasma
    max_error    : float — max |ψ_num − ψ_ana| inside plasma
    rms_error    : float — RMS error inside plasma
    rel_rms      : float — RMS / max(|ψ_ana|) inside plasma
    grid         : RectangularGrid
    A            : float
    B            : float
    coeffs       : ndarray (4,) — null-space coefficients

    Methods
    -------
    run(solver, grid, A, B, n_bdy=128)  — class method to build + run benchmark
    """

    psi_numeric:  np.ndarray
    psi_analytic: np.ndarray
    error_abs:    np.ndarray
    max_error:    float
    rms_error:    float
    rel_rms:      float
    grid:         RectangularGrid
    A:            float
    B:            float
    coeffs:       np.ndarray

    @classmethod
    def run(
        cls,
        solver,          # FixedBoundaryGSSolver
        A: float = 1.0,
        B: float = 0.0,
        n_bdy: int = 512,
    ) -> "SolovevBenchmark":
        """Run Solov'ev validation benchmark.

        Parameters
        ----------
        solver : FixedBoundaryGSSolver — already built with SolovevProfile
        A, B   : Solov'ev constants
        n_bdy  : boundary sample points for coefficient fitting

        Returns
        -------
        SolovevBenchmark
        """
        grid = solver.grid

        # Fit analytic coefficients to enforce ψ = 0 on boundary
        R_b, Z_b = grid.boundary.boundary_points(n_bdy)
        coeffs   = fit_solovev_coeffs((R_b, Z_b), A, B)

        # Analytic solution on full grid
        psi_analytic = solovev_psi(grid.RR, grid.ZZ, A, B, coeffs)

        # Numeric solution
        result      = solver.solve()
        psi_numeric = result.psi

        # Errors inside plasma only
        mask         = grid.mask
        err          = np.abs(psi_numeric - psi_analytic)
        err_interior = err[mask]
        ana_interior = np.abs(psi_analytic[mask])

        max_error = float(err_interior.max())
        rms_error = float(np.sqrt(np.mean(err_interior**2)))
        rel_rms   = rms_error / max(float(ana_interior.max()), 1e-30)

        error_abs = np.where(mask, err, 0.0)

        return cls(
            psi_numeric  = psi_numeric,
            psi_analytic = psi_analytic,
            error_abs    = error_abs,
            max_error    = max_error,
            rms_error    = rms_error,
            rel_rms      = rel_rms,
            grid         = grid,
            A            = A,
            B            = B,
            coeffs       = coeffs,
        )

    @classmethod
    def run_exact(
        cls,
        solver,
        A: float = 1.0,
        B: float = 0.0,
        n_bdy: int = 512,
    ) -> "SolovevBenchmark":
        """Benchmark using the analytic solution as the Dirichlet BC.

        The standard ``run()`` method sets ψ=0 on the LCFS and fits the 4
        Solov'ev null-space coefficients by least-squares to the boundary
        sample points.  Because the 4-parameter family cannot exactly zero
        the particular solution on an arbitrary circle, the LS fit leaves a
        residual that is **grid-independent** — halving h does not reduce it.

        ``run_exact()`` eliminates this residual by using the analytic
        solution *values* (not zero) as the Dirichlet BC at every exterior
        grid point.  The solver then solves the same Δ*ψ = A + BR² PDE
        with BCs that exactly match the analytic solution, so the remaining
        error is purely O(h²) FD truncation and halves correctly each time
        the grid is doubled.

        Parameters
        ----------
        solver  : FixedBoundaryGSSolver  (already built, boundary attached)
        A, B    : Solov'ev source constants
        n_bdy   : boundary sample points for coefficient fitting

        Returns
        -------
        SolovevBenchmark — error scales as O(h²) with grid refinement
        """
        import scipy.sparse.linalg as spla
        from .operator import build_laplacian_star, build_boundary_rhs

        grid = solver.grid
        MU0  = 4.0e-7 * np.pi

        # ── Fit analytic coefficients (same as run()) ─────────────────────────
        R_b, Z_b = grid.boundary.boundary_points(n_bdy)
        coeffs   = fit_solovev_coeffs((R_b, Z_b), A, B)

        # ── Analytic solution on full grid ────────────────────────────────────
        psi_analytic = solovev_psi(grid.RR, grid.ZZ, A, B, coeffs)

        # ── Build operator and analytic-BC RHS (single linear solve) ─────────
        L, idx_map = build_laplacian_star(grid)
        b_bc       = build_boundary_rhs(grid, idx_map,
                                        psi_boundary=psi_analytic)  # ← key change

        int_ij   = grid.interior_indices
        R_int    = grid.R_1d[int_ij[:, 0]]
        jphi_int = solver.profile.jphi(np.zeros(len(int_ij)))
        rhs      = -MU0 * R_int * jphi_int + b_bc

        lu      = spla.splu(L.tocsc())
        psi_vec = lu.solve(rhs)

        # Reconstruct 2D field (exterior points = analytic value)
        psi_numeric = psi_analytic.copy()
        psi_numeric[int_ij[:, 0], int_ij[:, 1]] = psi_vec

        # ── Error metrics (interior only) ─────────────────────────────────────
        mask         = grid.mask
        err          = np.abs(psi_numeric - psi_analytic)
        err_interior = err[mask]
        ana_interior = np.abs(psi_analytic[mask])

        max_error = float(err_interior.max())
        rms_error = float(np.sqrt(np.mean(err_interior**2)))
        rel_rms   = rms_error / max(float(ana_interior.max()), 1e-30)
        error_abs = np.where(mask, err, 0.0)

        return cls(
            psi_numeric  = psi_numeric,
            psi_analytic = psi_analytic,
            error_abs    = error_abs,
            max_error    = max_error,
            rms_error    = rms_error,
            rel_rms      = rel_rms,
            grid         = grid,
            A            = A,
            B            = B,
            coeffs       = coeffs,
        )

    def summary(self) -> str:
        return (
            f"Solov'ev benchmark  (A={self.A}, B={self.B})\n"
            f"  max |error|   = {self.max_error:.3e}\n"
            f"  RMS error     = {self.rms_error:.3e}\n"
            f"  rel RMS       = {self.rel_rms:.3e}  (RMS / max|ψ_ana|)\n"
            f"  null-space c  = {self.coeffs}"
        )
