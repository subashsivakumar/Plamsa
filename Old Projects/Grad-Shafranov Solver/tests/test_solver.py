"""
Tests for solver.py and profiles.py.

Covers:
- ConstantProfile / PolynomialProfile evaluation
- FixedBoundaryGSSolver convergence and output structure
- EquilibriumResult fields
- Solov'ev benchmark (validation.py) accuracy
"""
import numpy as np
import pytest

from gs_solver.geometry import CircularBoundary, DShapeBoundary
from gs_solver.grids import RectangularGrid, make_grid
from gs_solver.config import debug_config
from gs_solver.profiles import ConstantProfile, PolynomialProfile
from gs_solver.solver import FixedBoundaryGSSolver, EquilibriumResult
from gs_solver.validation import (
    SolovevProfile,
    SolovevBenchmark,
    solovev_psi,
    solovev_rhs,
    fit_solovev_coeffs,
    make_solovev_boundary,
)


# ── Shared fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def small_grid():
    """33x33 circular grid for fast tests."""
    bdy  = CircularBoundary(R0=6.2, r_minor=2.0)
    grid = RectangularGrid(33, 33, R_min=3.2, R_max=9.2, Z_min=-4.0, Z_max=4.0)
    grid.attach_boundary(bdy)
    return grid


@pytest.fixture
def debug_grid():
    """debug_config() grid with D-shape boundary."""
    cfg  = debug_config()
    bdy  = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
    grid = make_grid(cfg, boundary=bdy)
    return grid, cfg


@pytest.fixture
def converge_cfg():
    """debug_config() with enough iterations for nonlinear Picard convergence."""
    cfg = debug_config()
    cfg.solver.max_iter = 60   # nonlinear loop needs ~25-30 at α=0.5
    cfg.solver.mode = "debug"
    return cfg


# ── ConstantProfile ────────────────────────────────────────────────────────────

class TestConstantProfile:

    def test_uniform_output(self):
        p    = ConstantProfile(j0=1e6)
        psn  = np.linspace(0, 1, 20)
        jphi = p.jphi(psn)
        assert np.all(jphi == 1e6)

    def test_parameter_vector(self):
        p = ConstantProfile(j0=2.5e5)
        assert p.parameter_vector == pytest.approx([2.5e5])

    def test_set_parameter_vector(self):
        p = ConstantProfile()
        p.set_parameter_vector(np.array([3.0e6]))
        assert p.j0 == pytest.approx(3.0e6)

    def test_shape_preserved(self):
        p    = ConstantProfile()
        psn  = np.ones((5, 7)) * 0.5
        jphi = p.jphi(psn)
        assert jphi.shape == (5, 7)


# ── PolynomialProfile ──────────────────────────────────────────────────────────

class TestPolynomialProfile:

    def test_zero_at_boundary(self):
        p    = PolynomialProfile(coeffs=[1.0, 0.5, 0.25])
        jphi = p.jphi(np.array([1.0]))
        assert jphi[0] == pytest.approx(0.0, abs=1e-14)

    def test_nonzero_at_axis(self):
        p    = PolynomialProfile(coeffs=[1.0e6])
        jphi = p.jphi(np.array([0.0]))
        assert jphi[0] == pytest.approx(1.0e6, rel=1e-12)

    def test_nonnegative_everywhere(self):
        p    = PolynomialProfile(coeffs=[1.0, 0.5, -0.1])
        psn  = np.linspace(0, 1, 200)
        assert np.all(p.jphi(psn) >= 0.0)

    def test_parameter_vector_roundtrip(self):
        coeffs = np.array([1.0, 2.0, 3.0])
        p = PolynomialProfile(coeffs)
        assert np.allclose(p.parameter_vector, coeffs)
        p.set_parameter_vector(np.array([4.0, 5.0]))
        assert np.allclose(p.parameter_vector, [4.0, 5.0])

    def test_n_params(self):
        p = PolynomialProfile(coeffs=np.ones(5))
        assert p.n_params == 5

    def test_monotone_decreasing_profile(self):
        """(1-ψ̄) * c₀ is monotone decreasing for c₀ > 0."""
        p   = PolynomialProfile(coeffs=[1.0e6])
        psn = np.linspace(0, 1, 100)
        j   = p.jphi(psn)
        assert np.all(np.diff(j) <= 1e-6)


# ── FixedBoundaryGSSolver — ConstantProfile ───────────────────────────────────

class TestSolverConstantProfile:

    def test_solve_returns_result(self, small_grid):
        profile = ConstantProfile(j0=1.0e6)
        cfg     = debug_config()
        solver  = FixedBoundaryGSSolver(small_grid, profile, cfg)
        result  = solver.solve()
        assert isinstance(result, EquilibriumResult)

    def test_psi_shape(self, small_grid):
        profile = ConstantProfile(j0=1.0e6)
        cfg     = debug_config()
        result  = FixedBoundaryGSSolver(small_grid, profile, cfg).solve()
        assert result.psi.shape == small_grid.shape

    def test_psi_positive_inside(self, small_grid):
        """With positive j_φ, ψ > 0 inside plasma (source drives positive field)."""
        profile = ConstantProfile(j0=1.0e6)
        cfg     = debug_config()
        result  = FixedBoundaryGSSolver(small_grid, profile, cfg).solve()
        assert np.all(result.psi[small_grid.mask] > 0)

    def test_psi_zero_at_exterior(self, small_grid):
        """Exterior points keep Dirichlet ψ = 0."""
        profile = ConstantProfile(j0=1.0e6)
        cfg     = debug_config()
        result  = FixedBoundaryGSSolver(small_grid, profile, cfg).solve()
        assert np.allclose(result.psi[~small_grid.mask], 0.0)

    def test_converged(self, small_grid):
        profile = ConstantProfile(j0=1.0e6)
        cfg     = debug_config()
        result  = FixedBoundaryGSSolver(small_grid, profile, cfg).solve()
        assert result.converged

    def test_residuals_decreasing(self, small_grid):
        profile = ConstantProfile(j0=1.0e6)
        cfg     = debug_config()
        result  = FixedBoundaryGSSolver(small_grid, profile, cfg).solve()
        res = result.residuals
        # Allow occasional plateaus but overall trend downward
        assert res[-1] < res[0]

    def test_Ip_positive(self, small_grid):
        profile = ConstantProfile(j0=1.0e6)
        cfg     = debug_config()
        result  = FixedBoundaryGSSolver(small_grid, profile, cfg).solve()
        assert result.I_p > 0

    def test_axis_inside_plasma(self, small_grid):
        profile = ConstantProfile(j0=1.0e6)
        cfg     = debug_config()
        result  = FixedBoundaryGSSolver(small_grid, profile, cfg).solve()
        assert small_grid.boundary.is_inside(result.R_axis, result.Z_axis)

    def test_psinorm_range(self, small_grid):
        profile = ConstantProfile(j0=1.0e6)
        cfg     = debug_config()
        result  = FixedBoundaryGSSolver(small_grid, profile, cfg).solve()
        psn = result.psinorm[small_grid.mask]
        assert np.all(psn >= 0.0 - 1e-10)
        assert np.all(psn <= 1.0 + 1e-10)

    def test_wall_time_positive(self, small_grid):
        profile = ConstantProfile(j0=1.0e6)
        cfg     = debug_config()
        result  = FixedBoundaryGSSolver(small_grid, profile, cfg).solve()
        assert result.wall_time > 0


# ── FixedBoundaryGSSolver — PolynomialProfile ─────────────────────────────────

class TestSolverPolynomialProfile:

    def test_solve_converges(self, small_grid, converge_cfg):
        profile = PolynomialProfile(coeffs=[1.0e6, 0.5e6])
        result  = FixedBoundaryGSSolver(small_grid, profile, converge_cfg).solve()
        assert result.converged

    def test_psi_positive_inside(self, small_grid, converge_cfg):
        profile = PolynomialProfile(coeffs=[1.0e6, 0.5e6])
        result  = FixedBoundaryGSSolver(small_grid, profile, converge_cfg).solve()
        assert np.all(result.psi[small_grid.mask] > 0)

    def test_dshape_solve(self, converge_cfg):
        bdy  = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
        grid = make_grid(converge_cfg, boundary=bdy)
        profile = PolynomialProfile(coeffs=[1.0e6, 0.5e6])
        result  = FixedBoundaryGSSolver(grid, profile, converge_cfg).solve()
        assert result.converged
        assert result.I_p > 0


# ── Solov'ev validation ────────────────────────────────────────────────────────

class TestSolovevFunctions:

    def test_rhs_shape(self):
        R = np.linspace(4.0, 8.0, 10)
        Z = np.zeros(10)
        rhs = solovev_rhs(R, Z, A=1.0, B=0.0)
        assert rhs.shape == R.shape
        assert np.allclose(rhs, 1.0)

    def test_rhs_includes_B_term(self):
        R = np.array([2.0, 3.0])
        rhs = solovev_rhs(R, R * 0, A=0.0, B=1.0)
        assert np.allclose(rhs, R**2)

    def test_solovev_psi_shape(self):
        R = np.linspace(4.0, 8.0, 10)
        Z = np.linspace(-2.0, 2.0, 10)
        psi = solovev_psi(R, Z, A=1.0, B=0.0, coeffs=[0, 0, 0, 0])
        assert psi.shape == R.shape

    def test_fit_coeffs_boundary_zeros(self):
        """Fitted ψ should be near zero at the boundary sample points."""
        from gs_solver.geometry import CircularBoundary
        bdy = CircularBoundary(R0=6.2, r_minor=2.0)
        R_b, Z_b = bdy.boundary_points(128)
        A, B = 1.0, 0.0
        coeffs = fit_solovev_coeffs((R_b, Z_b), A, B)
        psi_bdy = solovev_psi(R_b, Z_b, A, B, coeffs)
        assert np.max(np.abs(psi_bdy)) < 0.1  # LS fit residual small


class TestSolovevBenchmark:

    def test_benchmark_runs(self, small_grid, converge_cfg):
        A, B    = 1.0, 0.0
        profile = SolovevProfile(A=A, B=B).attach_grid(small_grid)
        solver  = FixedBoundaryGSSolver(small_grid, profile, converge_cfg)
        bench   = SolovevBenchmark.run(solver, A=A, B=B)
        assert isinstance(bench, SolovevBenchmark)

    def test_rel_rms_small(self):
        """Numeric vs analytic RMS error < 5% for 65x65 grid.

        33x33 gives ~9% error (O(h²) with coarse grid is insufficient).
        65x65 drops to ~2% with h halved.
        """
        bdy  = CircularBoundary(R0=6.2, r_minor=2.0)
        grid = RectangularGrid(65, 65, R_min=3.2, R_max=9.2, Z_min=-4.0, Z_max=4.0)
        grid.attach_boundary(bdy)

        cfg = debug_config()
        cfg.grid.nr = cfg.grid.nz = 65
        cfg.solver.max_iter = 60

        A, B    = 1.0, 0.0
        profile = SolovevProfile(A=A, B=B).attach_grid(grid)
        solver  = FixedBoundaryGSSolver(grid, profile, cfg)
        bench   = SolovevBenchmark.run(solver, A=A, B=B)
        print(bench.summary())
        assert bench.rel_rms < 0.05

    def test_rel_rms_exact_bc(self):
        """Analytic-BC benchmark: pure O(h²) error, < 0.5% at 128×128.

        run() sets ψ=0 on the LCFS and LS-fits 4 coefficients to the circle.
        Because the 4-parameter Solov'ev family cannot exactly zero the
        particular solution on an arbitrary circle, the LS residual is
        grid-independent — the error floor is ~4% regardless of resolution.

        run_exact() uses the analytic solution VALUES as the Dirichlet BC
        on every exterior grid point.  The solver then sees BCs that exactly
        match the analytic solution, so the only remaining error is O(h²) FD
        truncation, which halves every time the grid doubles.

        Expected:
          65 ×  65  → ~1–2%
          128× 128  → ~0.25–0.5%
        """
        A, B = 1.0, 0.0

        bdy  = CircularBoundary(R0=6.2, r_minor=2.0)
        grid = RectangularGrid(128, 128, R_min=3.2, R_max=9.2,
                               Z_min=-4.0, Z_max=4.0)
        grid.attach_boundary(bdy)

        cfg = debug_config()
        cfg.grid.nr = cfg.grid.nz = 128
        cfg.solver.max_iter = 60

        profile = SolovevProfile(A=A, B=B).attach_grid(grid)
        from gs_solver.solver import FixedBoundaryGSSolver
        solver  = FixedBoundaryGSSolver(grid, profile, cfg)

        # Old benchmark for comparison
        bench_old = SolovevBenchmark.run(solver, A=A, B=B)
        print(f"\n  run()       rel_rms = {bench_old.rel_rms:.3e}  "
              f"(LS fit residual is grid-independent)")

        # Exact benchmark
        bench_exact = SolovevBenchmark.run_exact(solver, A=A, B=B)
        print(f"  run_exact() rel_rms = {bench_exact.rel_rms:.3e}  "
              f"(pure O(h²) FD truncation)")
        print(bench_exact.summary())

        assert bench_exact.rel_rms < 0.005, (
            f"Expected rel_rms < 0.5% at 128×128, got {bench_exact.rel_rms:.3e}"
        )

    def test_benchmark_fields_exist(self, small_grid, converge_cfg):
        A, B    = 1.0, 0.0
        profile = SolovevProfile(A=A, B=B).attach_grid(small_grid)
        solver  = FixedBoundaryGSSolver(small_grid, profile, converge_cfg)
        bench   = SolovevBenchmark.run(solver, A=A, B=B)
        assert bench.psi_numeric.shape  == small_grid.shape
        assert bench.psi_analytic.shape == small_grid.shape
        assert bench.max_error >= 0
        assert bench.rms_error >= 0
        assert len(bench.coeffs) == 4
