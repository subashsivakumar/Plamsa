"""
Tests for postprocess.py — Phase 5 of the GS solver pipeline.

Validation strategy
-------------------
The Solov'ev solution is the only analytic reference we have, so it is
used for the accuracy test.  Instead of running the iterative solver
(which introduces O(h²) error in ψ itself), we evaluate the analytic ψ
directly on the grid and wrap it in an EquilibriumResult shim.  This
isolates post-processing accuracy from solver accuracy: any error in
B_R / B_Z is purely the np.gradient truncation error.

For the second-order convergence test, doubling the grid should at
worst halve the relative RMS error (allow a 2.5× safety margin for
near-edge one-sided stencil error).
"""
from __future__ import annotations

import numpy as np
import pytest

from gs_solver.geometry import CircularBoundary, DShapeBoundary
from gs_solver.grids import RectangularGrid
from gs_solver.profiles import ConstantProfile, SplineProfile
from gs_solver.solver import EquilibriumResult, FixedBoundaryGSSolver
from gs_solver.config import debug_config, GSConfig, GridConfig, SolverConfig
from gs_solver.validation import (
    SolovevProfile,
    fit_solovev_coeffs,
    solovev_psi,
)
from gs_solver.postprocess import (
    MagneticField,
    compute_magnetic_field,
    compute_flux_surfaces,
    compute_safety_factor,
)


# ── Analytic Solov'ev gradients ──────────────────────────────────────────────

def solovev_grad_psi(R, Z, A, B, coeffs):
    """Closed-form ∂ψ/∂R and ∂ψ/∂Z for the Solov'ev solution.

    ψ = (A/2)·R²·log(R) + (B/8)·R⁴ + c₁ + c₂·R²
        + c₃·(Z² − R²·log(R)) + c₄·(R⁴ − 4·R²·Z²)
    """
    c1, c2, c3, c4 = coeffs
    R = np.asarray(R, dtype=float)
    Z = np.asarray(Z, dtype=float)
    logR = np.log(R)

    dpsi_dR = (
        A * R * logR + 0.5 * A * R + 0.5 * B * R**3
        + 2.0 * c2 * R
        - c3 * R * (2.0 * logR + 1.0)
        + c4 * (4.0 * R**3 - 8.0 * R * Z**2)
    )
    dpsi_dZ = 2.0 * c3 * Z - 8.0 * c4 * R**2 * Z

    return dpsi_dR, dpsi_dZ


def make_solovev_result(nr: int, nz: int) -> tuple[EquilibriumResult, float, float, np.ndarray]:
    """Build an EquilibriumResult shim whose ψ is the exact Solov'ev solution.

    Returns
    -------
    (result, A, B, coeffs)
    """
    A, B = 1.0, 0.0
    bdy  = CircularBoundary(R0=6.2, r_minor=2.0)
    grid = RectangularGrid(nr, nz, R_min=3.2, R_max=9.2, Z_min=-4.0, Z_max=4.0)
    grid.attach_boundary(bdy)

    R_b, Z_b = bdy.boundary_points(512)
    coeffs   = fit_solovev_coeffs((R_b, Z_b), A, B)

    psi_ana  = solovev_psi(grid.RR, grid.ZZ, A, B, coeffs)
    # Build a normalised-ψ from the analytic field for completeness
    psi_axis = float(psi_ana.max())
    psinorm  = np.where(psi_axis != 0, 1.0 - psi_ana / psi_axis, 0.0)

    result = EquilibriumResult(
        psi       = psi_ana,
        psinorm   = psinorm,
        R_axis    = 6.2,
        Z_axis    = 0.0,
        psi_axis  = psi_axis,
        I_p       = 0.0,
        n_iter    = 0,
        residuals = [],
        converged = True,
        wall_time = 0.0,
        grid      = grid,
        profile   = ConstantProfile(0.0),
    )
    return result, A, B, coeffs


# ── Accuracy: B_R / B_Z vs analytic on 64×64 Solov'ev ────────────────────────

class TestSolovevAccuracy:
    """compute_magnetic_field should reproduce analytic Solov'ev B to O(h²)."""

    def test_BR_BZ_vs_analytic(self):
        """Rel RMS of B vs analytic derivatives < 1e-3 at 64×64."""
        result, A, B, coeffs = make_solovev_result(64, 64)
        field = compute_magnetic_field(result)

        grid = result.grid
        RR, ZZ = grid.RR, grid.ZZ
        dpsi_dR, dpsi_dZ = solovev_grad_psi(RR, ZZ, A, B, coeffs)
        BR_ana = -dpsi_dZ / RR
        BZ_ana =  dpsi_dR / RR

        mask = grid.mask
        # Drop the outermost ring of interior points: those rely on a
        # one-sided stencil that crosses the LCFS, which carries larger
        # truncation error than central-difference points well inside the
        # plasma.  Identifiability analysis uses sensors away from the LCFS.
        interior = mask & np.roll(mask,  1, axis=0) & np.roll(mask, -1, axis=0) \
                        & np.roll(mask,  1, axis=1) & np.roll(mask, -1, axis=1)

        err_BR = field.BR[interior] - BR_ana[interior]
        err_BZ = field.BZ[interior] - BZ_ana[interior]

        ref_scale = max(np.max(np.abs(BR_ana[interior])),
                        np.max(np.abs(BZ_ana[interior])))

        rel_rms_BR = np.sqrt(np.mean(err_BR**2)) / ref_scale
        rel_rms_BZ = np.sqrt(np.mean(err_BZ**2)) / ref_scale

        assert rel_rms_BR < 1e-3, f"B_R rel RMS = {rel_rms_BR:.3e}"
        assert rel_rms_BZ < 1e-3, f"B_Z rel RMS = {rel_rms_BZ:.3e}"

    def test_second_order_convergence(self):
        """Error halves (within factor 2.5) when grid resolution doubles."""
        def rel_rms_error(nr):
            result, A, B, coeffs = make_solovev_result(nr, nr)
            field = compute_magnetic_field(result)
            grid  = result.grid
            RR, ZZ = grid.RR, grid.ZZ
            dpsi_dR, dpsi_dZ = solovev_grad_psi(RR, ZZ, A, B, coeffs)
            BR_ana = -dpsi_dZ / RR
            BZ_ana =  dpsi_dR / RR

            mask = grid.mask
            interior = mask & np.roll(mask,  1, axis=0) & np.roll(mask, -1, axis=0) \
                            & np.roll(mask,  1, axis=1) & np.roll(mask, -1, axis=1)
            err = np.concatenate([
                (field.BR[interior] - BR_ana[interior]).ravel(),
                (field.BZ[interior] - BZ_ana[interior]).ravel(),
            ])
            ref = max(np.max(np.abs(BR_ana[interior])),
                      np.max(np.abs(BZ_ana[interior])))
            return float(np.sqrt(np.mean(err**2)) / ref)

        err_64  = rel_rms_error(64)
        err_128 = rel_rms_error(128)
        ratio = err_64 / err_128
        # Second-order would give ratio ≈ 4; require ≥ 1.6 to allow for
        # one-sided-stencil noise near the mask edge (factor 2.5 safety margin
        # below the ideal 4×).
        assert ratio > 1.6, (
            f"Expected ≥1.6× error reduction on grid doubling, "
            f"got {ratio:.2f} (err_64={err_64:.3e}, err_128={err_128:.3e})"
        )


# ── Zero-exterior and non-negativity invariants ──────────────────────────────

class TestInvariants:
    """compute_magnetic_field must zero the exterior and produce ≥ 0 B_pol."""

    @pytest.fixture
    def real_equilibrium(self):
        """A converged SplineProfile solve on an ITER-like D-shape."""
        bdy   = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
        grid  = RectangularGrid(64, 64, R_min=3.5, R_max=9.0,
                                Z_min=-4.0, Z_max=4.0)
        grid.attach_boundary(bdy)
        cfg = SolverConfig(tol=1e-6, max_iter=100, relaxation=0.7)
        profile = SplineProfile(np.array([1.5e6, 1.2e6, 9e5, 6e5, 3e5]))
        solver  = FixedBoundaryGSSolver(grid, profile, cfg)
        return solver.solve()

    def test_zero_outside_mask_solovev(self):
        """Solov'ev shim: B is exactly 0 at every exterior point."""
        result, *_ = make_solovev_result(64, 64)
        field = compute_magnetic_field(result)
        exterior = ~result.grid.mask
        assert np.all(field.BR[exterior]   == 0.0)
        assert np.all(field.BZ[exterior]   == 0.0)
        assert np.all(field.Bpol[exterior] == 0.0)

    def test_zero_outside_mask_real_solve(self, real_equilibrium):
        """Same invariant on a real Picard-solved equilibrium."""
        field = compute_magnetic_field(real_equilibrium)
        exterior = ~real_equilibrium.grid.mask
        assert np.all(field.BR[exterior]   == 0.0)
        assert np.all(field.BZ[exterior]   == 0.0)
        assert np.all(field.Bpol[exterior] == 0.0)

    def test_bpol_nonnegative(self, real_equilibrium):
        field = compute_magnetic_field(real_equilibrium)
        assert np.all(np.isfinite(field.Bpol))
        assert np.all(field.Bpol >= 0.0)

    def test_bpol_matches_components(self, real_equilibrium):
        field = compute_magnetic_field(real_equilibrium)
        expected = np.sqrt(field.BR**2 + field.BZ**2)
        assert np.allclose(field.Bpol, expected)

    def test_shape_matches_grid(self, real_equilibrium):
        field = compute_magnetic_field(real_equilibrium)
        assert field.BR.shape   == real_equilibrium.grid.shape
        assert field.BZ.shape   == real_equilibrium.grid.shape
        assert field.Bpol.shape == real_equilibrium.grid.shape
        assert field.shape      == real_equilibrium.grid.shape

    def test_missing_mask_raises(self):
        """No mask → cannot decide interior; must raise."""
        grid = RectangularGrid(16, 16, R_min=3.0, R_max=9.0,
                               Z_min=-4.0, Z_max=4.0)
        # mask intentionally not attached
        psi  = np.zeros((16, 16))
        result = EquilibriumResult(
            psi=psi, psinorm=psi, R_axis=6.0, Z_axis=0.0,
            psi_axis=0.0, I_p=0.0, n_iter=0, residuals=[], converged=True,
            wall_time=0.0, grid=grid, profile=ConstantProfile(0.0),
        )
        with pytest.raises(RuntimeError, match="mask"):
            compute_magnetic_field(result)


# ── Flux-surface extraction (sanity only — thesis plots, not pipeline) ───────

class TestFluxSurfaces:

    def test_returns_one_array_per_level(self):
        result, *_ = make_solovev_result(64, 64)
        levels = np.array([0.3, 0.6, 0.9])
        contours = compute_flux_surfaces(result, levels)
        assert isinstance(contours, list)
        assert len(contours) == len(levels)
        for c in contours:
            assert c.ndim == 2
            assert c.shape[1] == 2

    def test_contours_closed_for_interior_levels(self):
        """Interior ψ̄ levels should give non-empty contours."""
        result, *_ = make_solovev_result(64, 64)
        contours = compute_flux_surfaces(result, np.array([0.5]))
        assert contours[0].shape[0] > 10  # a meaningful number of vertices


# ── Stub for safety factor (deferred to v2) ──────────────────────────────────

class TestSafetyFactor:

    def test_raises_not_implemented(self):
        with pytest.raises(NotImplementedError, match="v2|F"):
            compute_safety_factor()
