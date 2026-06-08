"""
Tests for diagnostics.py — Phase 6 of the GS solver pipeline.

This module is the observation operator: ANY indexing or interpolation
error here silently corrupts every downstream Fisher / Sobol / NUTS
result.  The two tests that catch indexing bugs hardest are:

  TestBilinearExact.test_linear_psi_recovered_exactly
      bilinear interp of ψ = aR + bZ at off-grid sensors should be
      machine-precision exact.  If R ↔ Z indexing is swapped this fails.

  TestSolovevAccuracy.test_BR_BZ_vs_analytic
      end-to-end accuracy on a Solov'ev shim.  If the (1/R) factor or the
      B_R/B_Z sign convention is wrong, the relative RMS error blows up.
"""
from __future__ import annotations

import numpy as np
import pytest

from gs_solver.geometry import CircularBoundary
from gs_solver.grids import RectangularGrid
from gs_solver.config import DiagnosticConfig
from gs_solver.profiles import ConstantProfile
from gs_solver.solver import EquilibriumResult
from gs_solver.validation import fit_solovev_coeffs, solovev_psi
from gs_solver.diagnostics import (
    SensorLayout,
    NoiseModel,
    DiagnosticOperator,
)


# ── Local Solov'ev helpers (duplicated from test_postprocess.py per spec) ────

def _solovev_grad_psi(R, Z, A, B, coeffs):
    """Analytic ∂ψ/∂R and ∂ψ/∂Z of the Solov'ev solution."""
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


def _make_solovev_result(nr: int = 96, nz: int = 96):
    """Build an EquilibriumResult shim whose ψ is the exact Solov'ev field.

    Note on sign convention: solovev_psi(A=1, B=0) gives ψ < 0 inside the
    plasma (Δ*ψ = A > 0 with ψ=0 BC ⇒ ψ ≤ 0 by max principle), opposite to
    the standard GS convention assumed by ``operator.compute_psinorm``
    (which uses ``max(ψ)`` as the axis value).  We therefore build psinorm
    directly with the axis = min(ψ) convention so ψ̄ = 0 at axis and
    ψ̄ = 1 at the LCFS.
    """
    A, B = 1.0, 0.0
    bdy  = CircularBoundary(R0=6.2, r_minor=2.0)
    grid = RectangularGrid(nr, nz, R_min=3.2, R_max=9.2,
                           Z_min=-4.0, Z_max=4.0)
    grid.attach_boundary(bdy)

    R_b, Z_b = bdy.boundary_points(512)
    coeffs   = fit_solovev_coeffs((R_b, Z_b), A, B)

    psi_ana  = solovev_psi(grid.RR, grid.ZZ, A, B, coeffs)
    psi_axis = float(psi_ana[grid.mask].min())     # axis is the extremum (here min)
    denom    = 0.0 - psi_axis                       # ψ_b - ψ_axis  (positive here)
    psinorm  = np.where(grid.mask,
                        (psi_ana - psi_axis) / denom,
                        1.0)
    psinorm  = np.clip(psinorm, 0.0, 1.0)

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
    return result, bdy, A, B, coeffs


def _make_default_config(n_bprobes: int = 8, n_flux_loops: int = 8,
                         probe_psinorm: float = 0.90) -> DiagnosticConfig:
    """Smaller config than the defaults for fast tests; probe_psinorm kept
    away from 1.0 so bilinear cells stay well inside the mask on 96×96."""
    return DiagnosticConfig(
        n_bprobes=n_bprobes,
        n_flux_loops=n_flux_loops,
        probe_psinorm=probe_psinorm,
        noise_level=0.01,
        noise_floor_B=1e-5,
        noise_floor_psi=1e-6,
    )


# ── 1. Observation vector shape ──────────────────────────────────────────────

class TestObservationVectorShape:

    def test_shape_matches_canonical_layout(self):
        result, bdy, *_ = _make_solovev_result()
        cfg = _make_default_config(n_bprobes=5, n_flux_loops=7)
        layout = SensorLayout.default_layout(cfg, bdy, result)
        op = DiagnosticOperator(layout, result.grid)
        y = op.observe(result)
        assert y.shape == (2 * cfg.n_bprobes + cfg.n_flux_loops,)
        assert op.n_obs == y.shape[0]


# ── 2. Solov'ev BR / BZ accuracy (primary correctness check) ─────────────────

class TestSolovevAccuracy:

    def test_BR_BZ_vs_analytic(self):
        """End-to-end observe() reproduces analytic B at sensors to < 2%."""
        result, bdy, A, B, coeffs = _make_solovev_result(96, 96)
        cfg = _make_default_config(n_bprobes=8, n_flux_loops=8,
                                   probe_psinorm=0.90)
        layout = SensorLayout.default_layout(cfg, bdy, result)
        op = DiagnosticOperator(layout, result.grid)
        y = op.observe(result)

        # Canonical layout: y[:n_b] = BR, y[n_b:2 n_b] = BZ
        n_b = cfg.n_bprobes
        R_s = layout.R[:n_b]      # B-probe locations (same for BR and BZ)
        Z_s = layout.Z[:n_b]

        dpsi_dR, dpsi_dZ = _solovev_grad_psi(R_s, Z_s, A, B, coeffs)
        BR_ana =  -dpsi_dZ / R_s
        BZ_ana =   dpsi_dR / R_s

        BR_obs = y[:n_b]
        BZ_obs = y[n_b:2 * n_b]

        ref = max(float(np.max(np.abs(BR_ana))),
                  float(np.max(np.abs(BZ_ana))))
        err_BR = np.sqrt(np.mean((BR_obs - BR_ana) ** 2)) / ref
        err_BZ = np.sqrt(np.mean((BZ_obs - BZ_ana) ** 2)) / ref

        assert err_BR < 2e-2, f"BR rel RMS = {err_BR:.3e}"
        assert err_BZ < 2e-2, f"BZ rel RMS = {err_BZ:.3e}"


# ── 3. Every sensor inside the plasma mask ───────────────────────────────────

class TestSensorPlacement:

    def test_all_sensors_inside_mask(self):
        result, bdy, *_ = _make_solovev_result(96, 96)
        cfg = _make_default_config()
        layout = SensorLayout.default_layout(cfg, bdy, result)
        inside = bdy.is_inside(layout.R, layout.Z)
        assert np.all(inside), (
            f"{np.sum(~inside)}/{layout.n_sensors} sensors fell outside the mask"
        )

    def test_missing_contour_raises(self):
        """A flat psinorm field has no ψ̄ = 0.9 contour → must raise."""
        result, bdy, *_ = _make_solovev_result(96, 96)
        # Overwrite psinorm to a flat field — no ψ̄ = 0.9 contour exists
        result.psinorm[:] = 0.0
        cfg = _make_default_config()
        with pytest.raises(RuntimeError, match="contour"):
            SensorLayout.default_layout(cfg, bdy, result)


# ── 4. Noise model: sample statistics ────────────────────────────────────────

class TestNoiseStatistics:

    def test_sample_mean_and_std(self):
        sigma = np.array([1.0, 0.5, 2.0, 0.1, 3.0])
        noise = NoiseModel(sigma=sigma)
        rng   = np.random.default_rng(12345)
        n     = 10_000
        samples = np.stack([noise.sample(rng) for _ in range(n)])
        mean    = samples.mean(axis=0)
        std     = samples.std(axis=0, ddof=0)
        # mean should be within ~3 standard errors (σ / √n) of zero
        se      = sigma / np.sqrt(n)
        assert np.all(np.abs(mean) < 5.0 * se), f"mean={mean}, se={se}"
        # std within 5% of true σ
        assert np.allclose(std, sigma, rtol=0.05), f"std={std} vs sigma={sigma}"


# ── 5. log_likelihood matches the explicit formula ───────────────────────────

class TestLogLikelihood:

    def test_matches_manual(self):
        sigma = np.array([0.5, 1.0, 2.0])
        noise = NoiseModel(sigma=sigma)
        y_obs  = np.array([1.0, -0.5, 0.3])
        y_pred = np.array([0.8,  0.0, 0.0])
        manual = -0.5 * np.sum((y_obs - y_pred) ** 2 / sigma ** 2)
        assert noise.log_likelihood(y_obs, y_pred) == pytest.approx(manual)

    def test_zero_residual_gives_zero(self):
        noise = NoiseModel(sigma=np.array([0.1, 0.2]))
        y = np.array([1.0, 2.0])
        assert noise.log_likelihood(y, y) == pytest.approx(0.0)

    def test_covariance_diagonal(self):
        sigma = np.array([0.5, 1.5])
        noise = NoiseModel(sigma=sigma)
        assert np.allclose(noise.covariance_diagonal, sigma ** 2)


# ── 6. observe_with_noise: shape + perturbation ──────────────────────────────

class TestObserveWithNoise:

    def test_shape_and_differs_from_clean(self):
        result, bdy, *_ = _make_solovev_result(96, 96)
        cfg = _make_default_config(n_bprobes=6, n_flux_loops=4)
        layout = SensorLayout.default_layout(cfg, bdy, result)
        op = DiagnosticOperator(layout, result.grid)

        y_clean = op.observe(result)
        noise   = NoiseModel.from_config(cfg, y_clean)
        rng     = np.random.default_rng(7)
        y_noisy = op.observe_with_noise(result, noise, rng)

        assert y_noisy.shape == y_clean.shape
        assert not np.allclose(y_noisy, y_clean), (
            "observe_with_noise returned the clean vector — RNG not applied"
        )


# ── 7. Bilinear interp: exact for linear field (catches R↔Z swaps) ───────────

class TestBilinearExact:

    def test_linear_psi_recovered_exactly(self):
        """ψ(R, Z) = aR + bZ is exactly bilinear, so bilinear interp at
        off-grid sensors must agree to machine precision."""
        nr, nz = 32, 32
        grid = RectangularGrid(nr, nz, R_min=3.0, R_max=9.0,
                               Z_min=-4.0, Z_max=4.0)
        # Manually attach an all-True mask so compute_magnetic_field will run
        grid.mask = np.ones((nr, nz), dtype=bool)

        a, b = 0.317, -0.594
        psi  = a * grid.RR + b * grid.ZZ

        result = EquilibriumResult(
            psi       = psi,
            psinorm   = np.zeros_like(psi),
            R_axis    = 6.0,
            Z_axis    = 0.0,
            psi_axis  = 0.0,
            I_p       = 0.0,
            n_iter    = 0,
            residuals = [],
            converged = True,
            wall_time = 0.0,
            grid      = grid,
            profile   = ConstantProfile(0.0),
        )

        R_s = np.array([4.123,  5.7,   6.456, 7.89,  3.7])
        Z_s = np.array([-1.234, 0.567, 1.89, -2.34, 3.21])
        layout = SensorLayout(R=R_s, Z=Z_s, types=["flux"] * len(R_s))
        op = DiagnosticOperator(layout, grid)

        y = op.observe(result)
        expected = a * R_s + b * Z_s
        assert np.allclose(y, expected, atol=1e-12), (
            f"max diff = {np.max(np.abs(y - expected)):.3e} — "
            "likely R↔Z indexing swap or bilinear weight error"
        )

    def test_grid_aligned_sensor_returns_psi_at_node(self):
        """If a sensor lands exactly on a grid node, interp == psi[i, j]."""
        nr, nz = 16, 16
        grid = RectangularGrid(nr, nz, R_min=3.0, R_max=9.0,
                               Z_min=-4.0, Z_max=4.0)
        grid.mask = np.ones((nr, nz), dtype=bool)

        # Arbitrary non-linear ψ so we'd catch any wrong-index access
        psi = np.cos(grid.RR) * np.sin(grid.ZZ)
        result = EquilibriumResult(
            psi=psi, psinorm=np.zeros_like(psi),
            R_axis=6.0, Z_axis=0.0, psi_axis=0.0, I_p=0.0,
            n_iter=0, residuals=[], converged=True, wall_time=0.0,
            grid=grid, profile=ConstantProfile(0.0),
        )

        # Sensor at grid node (i, j) = (5, 11)
        i, j = 5, 11
        R_s = np.array([grid.R_1d[i]])
        Z_s = np.array([grid.Z_1d[j]])
        layout = SensorLayout(R=R_s, Z=Z_s, types=["flux"])
        op = DiagnosticOperator(layout, grid)

        y = op.observe(result)
        assert y[0] == pytest.approx(psi[i, j], abs=1e-12)


# ── 8. Noise floors clip near-zero signals ──────────────────────────────────

class TestNoiseFloors:

    def test_zero_signal_clipped_to_floor(self):
        cfg = _make_default_config(n_bprobes=2, n_flux_loops=3)
        n_B = 2 * cfg.n_bprobes
        y_clean = np.zeros(n_B + cfg.n_flux_loops)
        noise = NoiseModel.from_config(cfg, y_clean)
        assert np.all(noise.sigma[:n_B]  == cfg.noise_floor_B)
        assert np.all(noise.sigma[n_B:]  == cfg.noise_floor_psi)

    def test_large_signal_above_floor(self):
        cfg = _make_default_config(n_bprobes=2, n_flux_loops=2)
        # B entries scaled large (relative noise dominates)
        y_clean = np.array([1.0, 1.0, 2.0, 2.0,    # BR, BZ
                            5.0, 5.0])              # flux
        noise = NoiseModel.from_config(cfg, y_clean)
        expected_B   = np.maximum(cfg.noise_level * np.abs(y_clean[:4]),
                                  cfg.noise_floor_B)
        expected_psi = np.maximum(cfg.noise_level * np.abs(y_clean[4:]),
                                  cfg.noise_floor_psi)
        assert np.allclose(noise.sigma[:4], expected_B)
        assert np.allclose(noise.sigma[4:], expected_psi)

    def test_floor_differs_by_sensor_type(self):
        """noise_floor_B and noise_floor_psi must not be conflated."""
        cfg = DiagnosticConfig(
            n_bprobes=2, n_flux_loops=2,
            probe_psinorm=0.9,
            noise_level=0.01,
            noise_floor_B=1e-4,
            noise_floor_psi=1e-7,
        )
        y_clean = np.zeros(4 + 2)
        noise = NoiseModel.from_config(cfg, y_clean)
        assert np.all(noise.sigma[:4] == 1e-4)
        assert np.all(noise.sigma[4:] == 1e-7)


# ── 9. Misc safety nets ──────────────────────────────────────────────────────

class TestSafety:

    def test_sensor_outside_domain_raises(self):
        nr, nz = 16, 16
        grid = RectangularGrid(nr, nz, R_min=3.0, R_max=9.0,
                               Z_min=-4.0, Z_max=4.0)
        grid.mask = np.ones((nr, nz), dtype=bool)
        layout = SensorLayout(R=np.array([10.0]),  # outside R_max
                              Z=np.array([0.0]),
                              types=["flux"])
        with pytest.raises(ValueError, match="grid R domain"):
            DiagnosticOperator(layout, grid)

    def test_bad_type_raises(self):
        with pytest.raises(ValueError, match="Unknown sensor type"):
            SensorLayout(R=np.array([5.0]), Z=np.array([0.0]), types=["BX"])

    def test_mismatched_R_Z_raises(self):
        with pytest.raises(ValueError, match="same length"):
            SensorLayout(R=np.array([5.0, 6.0]),
                         Z=np.array([0.0]),
                         types=["flux"])

    def test_negative_sigma_raises(self):
        with pytest.raises(ValueError, match="> 0"):
            NoiseModel(sigma=np.array([1.0, -0.1]))
