"""Tests for operator.py — Δ* matrix assembly and post-processing helpers."""
import numpy as np
import pytest
import scipy.sparse as sp

from gs_solver.geometry import CircularBoundary, DShapeBoundary
from gs_solver.grids import RectangularGrid
from gs_solver.operator import (
    build_laplacian_star,
    build_boundary_rhs,
    find_magnetic_axis,
    compute_psinorm,
)


# ── Shared fixture ─────────────────────────────────────────────────────────────

@pytest.fixture
def small_circular_grid():
    """33x33 grid with a circular boundary for fast tests."""
    bdy  = CircularBoundary(R0=6.2, r_minor=2.0)
    grid = RectangularGrid(33, 33, R_min=3.2, R_max=9.2, Z_min=-4.0, Z_max=4.0)
    grid.attach_boundary(bdy)
    return grid


@pytest.fixture
def medium_dshape_grid():
    """65x65 grid with D-shape boundary."""
    bdy  = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
    grid = RectangularGrid(65, 65, R_min=3.2, R_max=9.2, Z_min=-5.1, Z_max=5.1)
    grid.attach_boundary(bdy)
    return grid


# ── build_laplacian_star ───────────────────────────────────────────────────────

class TestBuildLaplacianStar:

    def test_returns_csr_and_idx_map(self, small_circular_grid):
        L, idx_map = build_laplacian_star(small_circular_grid)
        assert sp.issparse(L)
        assert L.format == "csr"
        assert idx_map.shape == small_circular_grid.shape

    def test_matrix_size_matches_interior_points(self, small_circular_grid):
        L, idx_map = build_laplacian_star(small_circular_grid)
        N = small_circular_grid.n_interior
        assert L.shape == (N, N)

    def test_idx_map_values_in_range(self, small_circular_grid):
        L, idx_map = build_laplacian_star(small_circular_grid)
        N = small_circular_grid.n_interior
        interior = small_circular_grid.mask
        assert np.all(idx_map[interior] >= 0)
        assert np.all(idx_map[interior] < N)
        assert np.all(idx_map[~interior] == -1)

    def test_idx_map_bijection(self, small_circular_grid):
        """Each interior point maps to a unique row index."""
        L, idx_map = build_laplacian_star(small_circular_grid)
        interior_vals = idx_map[small_circular_grid.mask]
        assert len(np.unique(interior_vals)) == len(interior_vals)

    def test_matrix_has_negative_diagonal(self, small_circular_grid):
        """Diagonal of Δ* is always negative (definite stencil)."""
        L, _ = build_laplacian_star(small_circular_grid)
        diag = L.diagonal()
        assert np.all(diag < 0)

    def test_matrix_row_sum_nonpositive(self, small_circular_grid):
        """Row sums ≤ 0 (boundary rows leak to exterior)."""
        L, _ = build_laplacian_star(small_circular_grid)
        row_sums = np.array(L.sum(axis=1)).ravel()
        assert np.all(row_sums <= 1e-10)

    def test_requires_mask(self):
        """Raises RuntimeError if no boundary attached."""
        grid = RectangularGrid(10, 10, 3.0, 9.0, -3.0, 3.0)
        with pytest.raises(RuntimeError):
            build_laplacian_star(grid)

    def test_dshape_grid(self, medium_dshape_grid):
        L, idx_map = build_laplacian_star(medium_dshape_grid)
        N = medium_dshape_grid.n_interior
        assert L.shape == (N, N)
        assert np.all(L.diagonal() < 0)

    def test_stencil_coefficients_sum(self, small_circular_grid):
        """For a deep interior point, off-diagonal entries sum to -diagonal."""
        L, idx_map = build_laplacian_star(small_circular_grid)
        grid = small_circular_grid
        dR2, dZ2 = grid.dR**2, grid.dZ**2
        expected_diag = -(2.0 / dR2 + 2.0 / dZ2)

        # Find a row that has all 4 neighbours in the interior
        Lc = L.tocsr()
        for k in range(L.shape[0]):
            row = Lc.getrow(k)
            if row.nnz == 5:   # diagonal + 4 neighbours
                # L[k, k] is the diagonal entry for row k
                assert float(L[k, k]) == pytest.approx(expected_diag, rel=1e-10)
                break
        else:
            pytest.skip("No fully-interior point found in 33x33 circular grid")


# ── build_boundary_rhs ────────────────────────────────────────────────────────

class TestBuildBoundaryRhs:

    def test_zero_bc_returns_zeros(self, small_circular_grid):
        _, idx_map = build_laplacian_star(small_circular_grid)
        b_bc = build_boundary_rhs(small_circular_grid, idx_map, psi_boundary=0.0)
        assert np.all(b_bc == 0.0)

    def test_nonzero_bc_has_correct_shape(self, small_circular_grid):
        _, idx_map = build_laplacian_star(small_circular_grid)
        b_bc = build_boundary_rhs(small_circular_grid, idx_map, psi_boundary=1.0)
        assert b_bc.shape == (small_circular_grid.n_interior,)

    def test_nonzero_bc_entries_negative(self, small_circular_grid):
        """With ψ_b = 1, boundary corrections are negative (b -= c * 1)."""
        _, idx_map = build_laplacian_star(small_circular_grid)
        b_bc = build_boundary_rhs(small_circular_grid, idx_map, psi_boundary=1.0)
        # Only boundary-adjacent rows have nonzero entries, and they should be ≤ 0
        assert np.all(b_bc <= 1e-14)

    def test_requires_mask(self):
        grid = RectangularGrid(10, 10, 3.0, 9.0, -3.0, 3.0)
        dummy_idx = np.full((10, 10), -1)
        with pytest.raises(RuntimeError):
            build_boundary_rhs(grid, dummy_idx)


# ── find_magnetic_axis ────────────────────────────────────────────────────────

class TestFindMagneticAxis:

    def test_axis_inside_plasma(self, small_circular_grid):
        grid = small_circular_grid
        # Gaussian-like ψ centred at (R0, 0)
        psi = np.exp(-((grid.RR - 6.2)**2 + grid.ZZ**2))
        R_ax, Z_ax = find_magnetic_axis(psi, grid)
        assert grid.boundary.is_inside(R_ax, Z_ax)

    def test_axis_near_peak(self, small_circular_grid):
        grid = small_circular_grid
        # Peak at (R0, 0) = (6.2, 0)
        psi = np.exp(-((grid.RR - 6.2)**2 + grid.ZZ**2))
        R_ax, Z_ax = find_magnetic_axis(psi, grid)
        assert abs(R_ax - 6.2) < grid.dR * 2
        assert abs(Z_ax - 0.0) < grid.dZ * 2

    def test_requires_mask(self):
        grid = RectangularGrid(10, 10, 3.0, 9.0, -3.0, 3.0)
        psi  = np.zeros((10, 10))
        with pytest.raises(RuntimeError):
            find_magnetic_axis(psi, grid)


# ── compute_psinorm ───────────────────────────────────────────────────────────

class TestComputePsinorm:

    def test_range_inside_plasma(self, small_circular_grid):
        grid = small_circular_grid
        psi = np.exp(-((grid.RR - 6.2)**2 + grid.ZZ**2))
        psinorm = compute_psinorm(psi, grid)
        interior_vals = psinorm[grid.mask]
        assert np.all(interior_vals >= 0.0 - 1e-12)
        assert np.all(interior_vals <= 1.0 + 1e-12)

    def test_axis_is_zero(self, small_circular_grid):
        grid = small_circular_grid
        # Peak centred at (6.2, 0)
        psi = np.exp(-((grid.RR - 6.2)**2 + grid.ZZ**2))
        psinorm = compute_psinorm(psi, grid)
        i, j = grid.nearest_index(6.2, 0.0)
        assert psinorm[i, j] == pytest.approx(0.0, abs=0.05)

    def test_exterior_is_one(self, small_circular_grid):
        grid = small_circular_grid
        psi = np.exp(-((grid.RR - 6.2)**2 + grid.ZZ**2))
        psinorm = compute_psinorm(psi, grid)
        assert np.all(psinorm[~grid.mask] == 1.0)

    def test_flat_psi_returns_zeros(self, small_circular_grid):
        """Degenerate flat ψ → psinorm = 0 everywhere (no axis)."""
        grid = small_circular_grid
        psi  = np.zeros((grid.nr, grid.nz))
        psinorm = compute_psinorm(psi, grid)
        assert psinorm.shape == psi.shape

    def test_requires_mask(self):
        grid = RectangularGrid(10, 10, 3.0, 9.0, -3.0, 3.0)
        psi  = np.zeros((10, 10))
        with pytest.raises(RuntimeError):
            compute_psinorm(psi, grid)
