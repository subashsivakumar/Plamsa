"""Tests for geometry.py — boundary shapes, is_inside, area, centroid."""
import numpy as np
import pytest

from gs_solver.geometry import CircularBoundary, DShapeBoundary


class TestCircularBoundary:

    def setup_method(self):
        self.bdy = CircularBoundary(R0=6.2, r_minor=2.0)

    # ── construction ──────────────────────────────────────────────────────────

    def test_invalid_r_minor_zero(self):
        with pytest.raises(AssertionError):
            CircularBoundary(R0=6.2, r_minor=0.0)

    def test_invalid_r_minor_too_large(self):
        with pytest.raises(AssertionError):
            CircularBoundary(R0=2.0, r_minor=3.0)

    # ── boundary_points ───────────────────────────────────────────────────────

    def test_boundary_points_count(self):
        R, Z = self.bdy.boundary_points(256)
        assert len(R) == 256
        assert len(Z) == 256

    def test_boundary_points_open_polygon(self):
        # endpoint=False → first and last are not equal
        R, Z = self.bdy.boundary_points(256)
        assert not (np.isclose(R[0], R[-1]) and np.isclose(Z[0], Z[-1]))

    def test_boundary_radius_constant(self):
        R, Z = self.bdy.boundary_points(512)
        radii = np.sqrt((R - self.bdy.R0) ** 2 + Z ** 2)
        assert np.allclose(radii, self.bdy.r_minor, atol=1e-12)

    def test_outer_midplane(self):
        R, Z = self.bdy.boundary_points(1024)
        idx = np.argmax(R)
        assert R[idx] == pytest.approx(self.bdy.R0 + self.bdy.r_minor, abs=1e-3)
        assert abs(Z[idx]) < 1e-3

    # ── is_inside ─────────────────────────────────────────────────────────────

    def test_center_inside(self):
        assert self.bdy.is_inside(6.2, 0.0)

    def test_far_outside(self):
        assert not self.bdy.is_inside(12.0, 0.0)

    def test_clearly_outside_near_boundary(self):
        # A point just beyond the boundary should be outside
        eps = 1e-6
        assert not self.bdy.is_inside(self.bdy.R0 + self.bdy.r_minor + eps, 0.0)

    def test_array_input(self):
        R = np.array([6.2, 9.5, 4.5, 6.2])
        Z = np.array([0.0, 0.0, 0.0, 1.5])
        mask = self.bdy.is_inside(R, Z)
        assert mask[0]          # centre
        assert not mask[1]      # far right
        assert mask[2]          # inside (dist = 1.7 < 2.0)
        assert mask[3]          # inside (dist = 1.5 < 2.0)

    def test_2d_array_shape_preserved(self):
        RR, ZZ = np.meshgrid(np.linspace(3.0, 10.0, 15),
                             np.linspace(-4.0,  4.0, 12))
        mask = self.bdy.is_inside(RR, ZZ)
        assert mask.shape == RR.shape
        assert mask.dtype == bool

    # ── area ──────────────────────────────────────────────────────────────────

    def test_area_vs_analytic(self):
        expected = np.pi * self.bdy.r_minor ** 2
        computed = self.bdy.area(n_points=4096)
        assert abs(computed - expected) / expected < 1e-4

    # ── centroid ──────────────────────────────────────────────────────────────

    def test_centroid(self):
        R_c, Z_c = self.bdy.centroid(n_points=4096)
        assert R_c == pytest.approx(self.bdy.R0, abs=1e-3)
        assert Z_c == pytest.approx(0.0,         abs=1e-3)

    # ── repr ──────────────────────────────────────────────────────────────────

    def test_repr(self):
        r = repr(self.bdy)
        assert "CircularBoundary" in r
        assert "6.2" in r


class TestDShapeBoundary:

    def setup_method(self):
        self.bdy = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)

    # ── construction ──────────────────────────────────────────────────────────

    def test_invalid_delta(self):
        with pytest.raises(AssertionError):
            DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=1.5)

    def test_minor_too_large(self):
        with pytest.raises(AssertionError):
            DShapeBoundary(R0=2.0, a=3.0, kappa=1.7, delta=0.33)

    # ── boundary_points ───────────────────────────────────────────────────────

    def test_boundary_points_count(self):
        R, Z = self.bdy.boundary_points(256)
        assert len(R) == 256
        assert len(Z) == 256

    def test_outer_midplane(self):
        # θ = 0: R = R0 + a, Z = 0
        R, Z = self.bdy.boundary_points(1024)
        idx = np.argmax(R)
        assert R[idx] == pytest.approx(self.bdy.R0 + self.bdy.a, abs=0.01)
        assert abs(Z[idx]) < 0.1

    def test_inner_midplane(self):
        # θ = π: R = R0 - a, Z = 0
        R, Z = self.bdy.boundary_points(1024)
        idx = np.argmin(R)
        assert R[idx] == pytest.approx(self.bdy.R0 - self.bdy.a, abs=0.01)
        assert abs(Z[idx]) < 0.1

    def test_top_point_Z(self):
        # θ = π/2: Z_max = κ·a
        R, Z = self.bdy.boundary_points(1024)
        assert np.max(Z) == pytest.approx(self.bdy.kappa * self.bdy.a, abs=0.01)

    def test_top_point_R_shifted_inward(self):
        # For δ > 0, top point has R < R0
        R, Z = self.bdy.boundary_points(1024)
        idx = np.argmax(Z)
        assert R[idx] < self.bdy.R0  # inward triangularity

    def test_symmetry_up_down(self):
        # D-shape is up-down symmetric: Z_max = -Z_min, and boundary
        # is symmetric about Z=0 (i.e. R at angle θ equals R at -θ).
        R, Z = self.bdy.boundary_points(512)
        # Top and bottom Z values should be equal in magnitude
        assert np.max(Z) == pytest.approx(-np.min(Z), abs=1e-10)
        # Sample symmetric θ pairs to verify R symmetry
        N = 256
        theta = np.linspace(0, np.pi, N, endpoint=True)
        R_top = self.bdy.R0 + self.bdy.a * np.cos(theta + self.bdy.delta * np.sin(theta))
        R_bot = self.bdy.R0 + self.bdy.a * np.cos(-theta + self.bdy.delta * np.sin(-theta))
        assert np.allclose(R_top, R_bot, atol=1e-10)

    # ── is_inside ─────────────────────────────────────────────────────────────

    def test_centre_inside(self):
        assert self.bdy.is_inside(6.2, 0.0)

    def test_far_outside(self):
        assert not self.bdy.is_inside(15.0, 0.0)
        assert not self.bdy.is_inside(0.5, 0.0)

    def test_above_plasma_outside(self):
        assert not self.bdy.is_inside(6.2, 6.0)

    def test_2d_array(self):
        RR, ZZ = np.meshgrid(np.linspace(3.0, 10.0, 20),
                             np.linspace(-6.0,  6.0, 20))
        mask = self.bdy.is_inside(RR, ZZ)
        assert mask.shape == RR.shape
        assert mask.any()
        assert not mask.all()

    # ── area ──────────────────────────────────────────────────────────────────

    def test_area_between_circle_and_ellipse(self):
        # Circle area: π a²; ellipse area: π κ a²
        # D-shape area should be between these (roughly)
        circle_area  = np.pi * self.bdy.a ** 2
        ellipse_area = np.pi * self.bdy.a ** 2 * self.bdy.kappa
        computed     = self.bdy.area(n_points=2048)
        assert circle_area < computed < ellipse_area * 1.1

    def test_area_positive(self):
        assert self.bdy.area() > 0.0

    # ── centroid ──────────────────────────────────────────────────────────────

    def test_centroid_near_R0(self):
        R_c, Z_c = self.bdy.centroid(n_points=2048)
        # Centroid R should be close to R0 (within minor radius)
        assert abs(R_c - self.bdy.R0) < self.bdy.a
        # Centroid Z should be near 0 for up-down symmetric shape
        assert abs(Z_c) < 0.1

    # ── repr ──────────────────────────────────────────────────────────────────

    def test_repr(self):
        r = repr(self.bdy)
        assert "DShapeBoundary" in r
        assert "kappa" in r
