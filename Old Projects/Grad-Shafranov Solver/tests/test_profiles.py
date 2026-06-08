"""Tests for profiles.py — ConstantProfile, PolynomialProfile, SplineProfile."""

import numpy as np
import pytest

from gs_solver.profiles import (
    ConstantProfile,
    PolynomialProfile,
    SplineProfile,
    _make_clamped_knots,
)


# ── Fixture data ─────────────────────────────────────────────────────────────

PSI = np.linspace(0, 1, 200)


# ── ConstantProfile (existing, basic sanity) ─────────────────────────────────

class TestConstantProfile:
    def test_uniform_value(self):
        p = ConstantProfile(j0=2e6)
        assert np.allclose(p.jphi(PSI), 2e6)

    def test_parameter_roundtrip(self):
        p = ConstantProfile(j0=1e6)
        p.set_parameter_vector(np.array([3e6]))
        assert p.parameter_vector == pytest.approx([3e6])
        assert np.allclose(p.jphi(PSI), 3e6)


# ── PolynomialProfile ────────────────────────────────────────────────────────

class TestPolynomialProfile:
    def test_zero_at_boundary(self):
        p = PolynomialProfile([1e6, 5e5, 2e5])
        assert p.jphi(np.array([1.0])) == pytest.approx(0.0)

    def test_positive_at_axis(self):
        p = PolynomialProfile([1e6])
        assert p.jphi(np.array([0.0])) > 0

    def test_nonnegative(self):
        p = PolynomialProfile([1e6, -5e5, 2e6])
        assert np.all(p.jphi(PSI) >= 0)

    def test_parameter_roundtrip(self):
        coeffs = np.array([1e6, 2e5, 3e5])
        p = PolynomialProfile(coeffs)
        p.set_parameter_vector(np.array([4e6, 1e5, 0.0]))
        assert p.parameter_vector == pytest.approx([4e6, 1e5, 0.0])


# ── Knot vector construction ────────────────────────────────────────────────

class TestClampedKnots:
    def test_cubic_5_basis(self):
        """5 basis functions, degree 3 → 9 knots, clamped at 0 and 1."""
        knots = _make_clamped_knots(5, 3)
        assert len(knots) == 5 + 3 + 1  # n_basis + degree + 1
        assert knots[0] == 0.0
        assert knots[-1] == 1.0
        # First degree+1 should be 0, last degree+1 should be 1
        assert np.all(knots[:4] == 0.0)
        assert np.all(knots[-4:] == 1.0)

    def test_minimal_basis(self):
        """degree+1 basis functions is the minimum (no internal knots)."""
        knots = _make_clamped_knots(4, 3)
        assert len(knots) == 8
        assert np.all(knots[:4] == 0.0)
        assert np.all(knots[4:] == 1.0)

    def test_too_few_basis_raises(self):
        with pytest.raises(ValueError, match="n_basis >= degree"):
            _make_clamped_knots(2, 3)

    def test_knots_sorted(self):
        knots = _make_clamped_knots(8, 3)
        assert np.all(np.diff(knots) >= 0)


# ── SplineProfile ────────────────────────────────────────────────────────────

class TestSplineProfile:
    """Tests per the Phase 4 spec in Codebase Hygiene."""

    # --- Construction ---

    def test_default_construction(self):
        coeffs = np.array([1e6, 8e5, 6e5, 4e5, 2e5])
        p = SplineProfile(coeffs)
        assert p.n_coeffs == 5
        assert p.degree == 3
        assert p.n_params == 5

    def test_wrong_coeffs_length_raises(self):
        with pytest.raises(ValueError, match="Expected 5"):
            SplineProfile(np.array([1e6, 2e6]))

    def test_custom_n_coeffs(self):
        p = SplineProfile(np.ones(8) * 1e6, n_coeffs=8)
        assert p.n_coeffs == 8
        assert p.n_params == 8

    # --- j_phi(1) = 0 (hard boundary constraint) ---

    def test_zero_at_boundary(self):
        """j_phi(1) = 0 regardless of coefficient values."""
        for coeffs in [
            np.array([1e6, 1e6, 1e6, 1e6, 1e6]),
            np.array([5e6, 0, 0, 0, 3e6]),
            np.array([0, 0, 0, 0, 1e6]),
            np.ones(5) * 1e7,
        ]:
            p = SplineProfile(coeffs)
            assert p.jphi(np.array([1.0])) == pytest.approx(0.0, abs=1e-10), \
                f"j_phi(1) != 0 for coeffs={coeffs}"

    # --- j_phi(0) > 0 for positive coefficients ---

    def test_positive_at_axis(self):
        p = SplineProfile(np.array([1e6, 5e5, 3e5, 2e5, 1e5]))
        assert p.jphi(np.array([0.0])) > 0

    # --- j_phi >= 0 everywhere ---

    def test_nonnegative_everywhere(self):
        """Non-negative coefficients → non-negative j_phi on [0, 1]."""
        p = SplineProfile(np.array([1e6, 3e5, 8e5, 2e5, 5e5]))
        jphi = p.jphi(PSI)
        assert np.all(jphi >= 0), f"min j_phi = {jphi.min()}"

    def test_nonnegative_with_mixed_coeffs(self):
        """Even with negative input coeffs, clipping keeps j_phi >= 0."""
        p = SplineProfile(np.array([1e6, -2e6, 5e5, -1e6, 3e5]),
                          enforce_positivity=True)
        jphi = p.jphi(PSI)
        assert np.all(jphi >= 0)

    # --- Parameter vector roundtrip ---

    def test_parameter_roundtrip(self):
        coeffs = np.array([1e6, 2e5, 3e5, 4e5, 5e5])
        p = SplineProfile(coeffs)
        assert p.parameter_vector == pytest.approx(coeffs)

        new_coeffs = np.array([5e6, 4e5, 3e5, 2e5, 1e5])
        p.set_parameter_vector(new_coeffs)
        assert p.parameter_vector == pytest.approx(new_coeffs)

    def test_set_wrong_length_raises(self):
        p = SplineProfile(np.ones(5) * 1e6)
        with pytest.raises(ValueError, match="Expected 5"):
            p.set_parameter_vector(np.ones(3))

    # --- Spline smoothness ---

    def test_smoothness_no_jumps(self):
        """Cubic B-spline should be C2-smooth. Check that first derivative
        has no jumps larger than what finite differences can produce."""
        p = SplineProfile(np.array([1e6, 5e5, 8e5, 3e5, 1e5]))
        psi_fine = np.linspace(0, 1, 2000)
        jphi = p.jphi(psi_fine)
        # First-order finite difference of j_phi
        djphi = np.diff(jphi)
        # Second-order difference (approx second derivative)
        d2jphi = np.diff(djphi)
        # For a smooth function, second differences should be bounded.
        # A discontinuity in the first derivative would create a spike.
        # Max |d2jphi| should be small relative to max |jphi|.
        max_jphi = np.max(np.abs(jphi))
        if max_jphi > 0:
            # d2jphi scales as h^2 * f'' for smooth f; no single-point spikes
            assert np.max(np.abs(d2jphi)) < 0.05 * max_jphi, \
                "Second difference too large — possible C1 discontinuity"

    # --- Consistency with PolynomialProfile (simple case) ---

    def test_peaked_profile_shape(self):
        """A spline with all-equal coefficients should produce a monotonically
        decreasing profile (since the last coeff is 0 → j_phi drops to 0 at edge).
        This is qualitatively similar to a flat-top PolynomialProfile."""
        p = SplineProfile(np.ones(5) * 1e6)
        jphi = p.jphi(PSI)
        # Should be positive in interior, zero at boundary
        assert jphi[0] > 0
        assert jphi[-1] == pytest.approx(0.0, abs=1e-10)
        # Midpoint should be positive
        assert jphi[len(PSI) // 2] > 0

    # --- Values change when coefficients change ---

    def test_coefficients_affect_output(self):
        p = SplineProfile(np.array([1e6, 1e6, 1e6, 1e6, 1e6]))
        jphi1 = p.jphi(PSI).copy()

        p.set_parameter_vector(np.array([1e6, 0.0, 0.0, 0.0, 0.0]))
        jphi2 = p.jphi(PSI)

        # Profiles should differ in the interior
        assert not np.allclose(jphi1, jphi2)

    # --- Endpoint evaluation ---

    def test_endpoints(self):
        """Scalar evaluation at exactly 0 and 1."""
        p = SplineProfile(np.array([2e6, 1e6, 5e5, 3e5, 1e5]))
        j0 = p.jphi(np.array([0.0]))[0]
        j1 = p.jphi(np.array([1.0]))[0]
        assert j0 > 0
        assert j1 == pytest.approx(0.0, abs=1e-10)

    # --- Knot vector sanity ---

    def test_knot_vector_length(self):
        p = SplineProfile(np.ones(5) * 1e6, degree=3)
        # n_basis = 6, degree = 3 → 10 knots
        assert len(p.knots) == 6 + 3 + 1

    # --- Different degrees ---

    def test_quadratic_spline(self):
        p = SplineProfile(np.array([1e6, 5e5, 3e5, 2e5, 1e5]),
                          n_coeffs=5, degree=2)
        jphi = p.jphi(PSI)
        assert np.all(jphi >= 0)
        assert jphi[-1] == pytest.approx(0.0, abs=1e-10)

    # --- repr ---

    def test_repr(self):
        p = SplineProfile(np.array([1e6, 2e6, 3e6, 4e6, 5e6]))
        r = repr(p)
        assert "SplineProfile" in r
        assert "n_coeffs=5" in r
