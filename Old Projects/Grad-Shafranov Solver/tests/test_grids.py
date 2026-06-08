"""Tests for grids.py — RectangularGrid construction, masking, and helpers."""
import numpy as np
import pytest

from gs_solver.config import GSConfig, debug_config
from gs_solver.geometry import CircularBoundary, DShapeBoundary
from gs_solver.grids import RectangularGrid, make_grid


class TestRectangularGrid:

    def setup_method(self):
        self.grid = RectangularGrid(65, 65, 3.2, 9.2, -5.1, 5.1)

    # ── construction ──────────────────────────────────────────────────────────

    def test_shape(self):
        assert self.grid.shape == (65, 65)

    def test_R_range(self):
        assert self.grid.R_1d[0]  == pytest.approx(3.2)
        assert self.grid.R_1d[-1] == pytest.approx(9.2)

    def test_Z_range(self):
        assert self.grid.Z_1d[0]  == pytest.approx(-5.1)
        assert self.grid.Z_1d[-1] == pytest.approx( 5.1)

    def test_spacing(self):
        expected_dR = (9.2 - 3.2) / 64
        expected_dZ = (5.1 - (-5.1)) / 64
        assert self.grid.dR == pytest.approx(expected_dR)
        assert self.grid.dZ == pytest.approx(expected_dZ)

    # ── meshgrid indexing convention ──────────────────────────────────────────

    def test_RR_varies_along_axis0(self):
        # RR[i, :] == R_1d[i] for all j  (indexing='ij')
        for i in [0, 10, 32, 64]:
            assert np.allclose(self.grid.RR[i, :], self.grid.R_1d[i])

    def test_ZZ_varies_along_axis1(self):
        # ZZ[:, j] == Z_1d[j] for all i
        for j in [0, 10, 32, 64]:
            assert np.allclose(self.grid.ZZ[:, j], self.grid.Z_1d[j])

    def test_meshgrid_shape(self):
        assert self.grid.RR.shape == (65, 65)
        assert self.grid.ZZ.shape == (65, 65)

    # ── mask not available before attach_boundary ─────────────────────────────

    def test_n_interior_requires_mask(self):
        with pytest.raises(RuntimeError):
            _ = self.grid.n_interior

    def test_fill_fraction_requires_mask(self):
        with pytest.raises(RuntimeError):
            _ = self.grid.fill_fraction

    def test_interior_indices_requires_mask(self):
        with pytest.raises(RuntimeError):
            _ = self.grid.interior_indices

    # ── circular boundary mask ────────────────────────────────────────────────

    def test_attach_circular_sets_mask(self):
        bdy = CircularBoundary(R0=6.2, r_minor=2.0)
        self.grid.attach_boundary(bdy)
        assert self.grid.mask is not None
        assert self.grid.mask.shape == (65, 65)
        assert self.grid.mask.dtype == bool

    def test_mask_center_inside_circular(self):
        bdy = CircularBoundary(R0=6.2, r_minor=2.0)
        self.grid.attach_boundary(bdy)
        i, j = self.grid.nearest_index(6.2, 0.0)
        assert self.grid.mask[i, j]

    def test_mask_corner_outside_circular(self):
        bdy = CircularBoundary(R0=6.2, r_minor=2.0)
        self.grid.attach_boundary(bdy)
        assert not self.grid.mask[0, 0]
        assert not self.grid.mask[-1, -1]
        assert not self.grid.mask[0, -1]
        assert not self.grid.mask[-1, 0]

    def test_fill_fraction_circular_reasonable(self):
        bdy = CircularBoundary(R0=6.2, r_minor=2.0)
        self.grid.attach_boundary(bdy)
        # Circle area / grid area ≈ π·2²/(6·10.2) ≈ 0.205
        ff = self.grid.fill_fraction
        assert 0.10 < ff < 0.35

    # ── D-shape boundary mask ─────────────────────────────────────────────────

    def test_attach_dshape_sets_mask(self):
        bdy = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
        self.grid.attach_boundary(bdy)
        assert self.grid.mask is not None

    def test_mask_center_inside_dshape(self):
        bdy = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
        self.grid.attach_boundary(bdy)
        i, j = self.grid.nearest_index(6.2, 0.0)
        assert self.grid.mask[i, j]

    def test_fill_fraction_dshape_reasonable(self):
        bdy = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
        self.grid.attach_boundary(bdy)
        # D-shape area ≈ π·κ·a² ≈ 21.4 m²; grid area ≈ 61.2 m² → ~35%
        ff = self.grid.fill_fraction
        assert 0.15 < ff < 0.55

    # ── interior_indices ──────────────────────────────────────────────────────

    def test_interior_indices_shape(self):
        bdy = CircularBoundary(R0=6.2, r_minor=2.0)
        self.grid.attach_boundary(bdy)
        idx = self.grid.interior_indices
        assert idx.shape[1] == 2
        assert idx.shape[0] == self.grid.n_interior

    def test_interior_indices_within_bounds(self):
        bdy = CircularBoundary(R0=6.2, r_minor=2.0)
        self.grid.attach_boundary(bdy)
        idx = self.grid.interior_indices
        assert (idx[:, 0] >= 0).all() and (idx[:, 0] < 65).all()
        assert (idx[:, 1] >= 0).all() and (idx[:, 1] < 65).all()

    # ── attach_boundary returns self (chaining) ───────────────────────────────

    def test_chaining(self):
        bdy = CircularBoundary(R0=6.2, r_minor=2.0)
        grid = RectangularGrid(33, 33, 3.2, 9.2, -5.1, 5.1).attach_boundary(bdy)
        assert grid.mask is not None

    # ── nearest_index ─────────────────────────────────────────────────────────

    def test_nearest_index_corners(self):
        i, j = self.grid.nearest_index(3.2, -5.1)
        assert i == 0
        assert j == 0
        i, j = self.grid.nearest_index(9.2, 5.1)
        assert i == 64
        assert j == 64

    # ── repr ──────────────────────────────────────────────────────────────────

    def test_repr_no_mask(self):
        r = repr(self.grid)
        assert "65×65" in r
        assert "no boundary" in r

    def test_repr_with_mask(self):
        bdy = CircularBoundary(R0=6.2, r_minor=2.0)
        self.grid.attach_boundary(bdy)
        r = repr(self.grid)
        assert "interior pts" in r


class TestMakeGrid:

    def test_from_gsconfig(self):
        cfg = GSConfig()
        grid = make_grid(cfg)
        assert grid.nr == cfg.grid.nr
        assert grid.nz == cfg.grid.nz
        assert grid.R_min == pytest.approx(cfg.grid.R_min)

    def test_from_gridconfig(self):
        cfg = GSConfig()
        grid = make_grid(cfg.grid)
        assert grid.nr == cfg.grid.nr

    def test_with_boundary(self):
        cfg = debug_config()
        bdy = CircularBoundary(R0=6.2, r_minor=2.0)
        grid = make_grid(cfg, boundary=bdy)
        assert grid.mask is not None

    def test_invalid_config_type(self):
        with pytest.raises(TypeError):
            make_grid("not a config")  # type: ignore
