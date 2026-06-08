"""
Tests for dataset.py — Phase 7 of the GS solver pipeline.

These tests exercise the FULL forward operator G(θ) → y end-to-end:
prior draw → solve → diagnostics → store.  They are slower than the
unit tests in test_diagnostics.py because each sample is a real GS solve.
"""
from __future__ import annotations

import numpy as np
import pytest

from gs_solver.geometry import DShapeBoundary
from gs_solver.grids import RectangularGrid
from gs_solver.config import (
    DatasetConfig,
    DiagnosticConfig,
    SolverConfig,
)
from gs_solver.profiles import SplineProfile
from gs_solver.diagnostics import SensorLayout, DiagnosticOperator
from gs_solver.dataset import PriorSpec, SyntheticDatasetGenerator
from gs_solver.solver import FixedBoundaryGSSolver


# ── Shared fixtures ─────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def small_pipeline():
    """A 48×48 D-shape pipeline kept small so 50 solves run in seconds.

    All Phase 7 tests reuse this fixture so we pay the layout + bilinear
    weight setup cost exactly once per test module.
    """
    bdy  = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
    grid = RectangularGrid(48, 48, R_min=3.5, R_max=9.0,
                           Z_min=-4.0, Z_max=4.0)
    grid.attach_boundary(bdy)

    profile_seed = SplineProfile(np.full(5, 1.0e6))   # placeholder θ
    solver_cfg   = SolverConfig(tol=1e-5, max_iter=80, relaxation=0.5)

    # Build a layout once from a representative converged equilibrium
    seed_solver = FixedBoundaryGSSolver(grid, profile_seed, solver_cfg)
    seed_result = seed_solver.solve()
    assert seed_result.converged, "Seed solve did not converge — bad fixture."

    diag_cfg = DiagnosticConfig(
        n_bprobes=6, n_flux_loops=4,
        probe_psinorm=0.85,
        noise_level=0.01,
        noise_floor_B=1e-4, noise_floor_psi=1e-3,
    )
    layout = SensorLayout.default_layout(diag_cfg, bdy, seed_result)
    op     = DiagnosticOperator(layout, grid)

    prior  = PriorSpec.default_prior(n_coeffs=5)
    dscfg  = DatasetConfig(n_samples_pilot=20, n_samples_main=50, seed=0)

    profile = SplineProfile(np.full(5, 1.0e6))
    gen = SyntheticDatasetGenerator(
        grid=grid, boundary=bdy, profile=profile,
        solver_cfg=solver_cfg, diagnostic_op=op,
        prior=prior, dataset_cfg=dscfg,
    )
    return gen


# ── 1. Shapes ────────────────────────────────────────────────────────────────

def test_generate_shapes(small_pipeline):
    out = small_pipeline.generate(n_samples=20, seed=0, verbose=False)
    n_valid = out["metadata"]["n_valid"]
    assert out["theta"].shape  == (n_valid, 5)
    assert out["y_pred"].shape == (n_valid, small_pipeline.diagnostic_op.n_obs)
    assert out["converged_mask"].shape == (20,)
    assert int(out["converged_mask"].sum()) == n_valid


# ── 2. Convergence rate ─────────────────────────────────────────────────────

def test_convergence_rate(small_pipeline):
    out = small_pipeline.generate(n_samples=50, seed=1, verbose=False)
    rate = out["metadata"]["convergence_rate"]
    assert rate > 0.85, (
        f"Convergence rate {rate:.2f} < 0.85 — solver/prior mismatch?"
    )


# ── 3. y_pred is finite ─────────────────────────────────────────────────────

def test_y_pred_finite(small_pipeline):
    out = small_pipeline.generate(n_samples=20, seed=2, verbose=False)
    assert np.all(np.isfinite(out["y_pred"]))


# ── 4. theta within prior bounds ────────────────────────────────────────────

def test_theta_within_prior_bounds(small_pipeline):
    out = small_pipeline.generate(n_samples=30, seed=3, verbose=False)
    low, high = small_pipeline.prior.bounds
    theta = out["theta"]
    assert np.all(theta >= low),  "Some θ entries below prior low bound."
    assert np.all(theta <= high), "Some θ entries above prior high bound."


# ── 5. Determinism (same seed → same arrays) ────────────────────────────────

def test_deterministic(small_pipeline):
    out1 = small_pipeline.generate(n_samples=15, seed=42, verbose=False)
    out2 = small_pipeline.generate(n_samples=15, seed=42, verbose=False)
    assert np.array_equal(out1["theta"],  out2["theta"])
    assert np.array_equal(out1["y_pred"], out2["y_pred"])
    assert np.array_equal(out1["converged_mask"], out2["converged_mask"])


# ── 6. .npz save/load round-trip ────────────────────────────────────────────

def test_npz_save_load(small_pipeline, tmp_path):
    path = tmp_path / "pilot.npz"
    out  = small_pipeline.generate(
        n_samples=10, seed=4, output_path=str(path), verbose=False,
    )
    assert path.exists()
    npz = np.load(path)
    for key in ("theta", "y_pred", "converged_mask"):
        assert key in npz.files, f"{key} missing from .npz"
        assert npz[key].shape == out[key].shape


# ── 7. log_prior is maximised at the mean ───────────────────────────────────

def test_prior_spec_log_prior_peak():
    prior = PriorSpec.default_prior(n_coeffs=5)
    lp_mean = prior.log_prior(prior.mean)
    rng = np.random.default_rng(7)
    for _ in range(20):
        delta = rng.standard_normal(prior.n_params) * 0.1 * prior.mean
        if np.allclose(delta, 0):
            continue
        lp_off = prior.log_prior(prior.mean + delta)
        assert lp_off < lp_mean, "log_prior(μ + δ) ≥ log_prior(μ) — not a peak"


# ── 8. sample_batch shape ───────────────────────────────────────────────────

def test_prior_spec_sample_batch_shape():
    prior = PriorSpec.default_prior(n_coeffs=5)
    rng   = np.random.default_rng(0)
    batch = prior.sample_batch(100, rng)
    assert batch.shape == (100, 5)
    low, high = prior.bounds
    assert np.all(batch >= low)
    assert np.all(batch <= high)


# ── 9. store_psi_grid ───────────────────────────────────────────────────────

def test_store_psi_grid(small_pipeline):
    out = small_pipeline.generate(
        n_samples=5, seed=5, store_psi_grid=True, verbose=False,
    )
    n_valid = out["metadata"]["n_valid"]
    nr, nz  = small_pipeline.grid.shape
    assert out["psi_grid"] is not None
    assert out["psi_grid"].shape == (n_valid, nr, nz)
    # Without store_psi_grid, the entry is None
    out2 = small_pipeline.generate(n_samples=3, seed=5, verbose=False)
    assert out2["psi_grid"] is None


# ── Additional safety tests ──────────────────────────────────────────────────

def test_dim_mismatch_raises(small_pipeline):
    """Constructing the generator with mismatched prior/profile dims raises."""
    prior4 = PriorSpec.default_prior(n_coeffs=4)
    with pytest.raises(ValueError, match="dimension"):
        SyntheticDatasetGenerator(
            grid          = small_pipeline.grid,
            boundary      = small_pipeline.boundary,
            profile       = SplineProfile(np.full(5, 1e6)),  # 5-dim
            solver_cfg    = small_pipeline.solver_cfg,
            diagnostic_op = small_pipeline.diagnostic_op,
            prior         = prior4,                          # 4-dim
            dataset_cfg   = small_pipeline.dataset_cfg,
        )


def test_default_prior_diagonal_cov_and_inv_consistent():
    prior = PriorSpec.default_prior(n_coeffs=5)
    # cov @ cov_inv ≈ I  (diagonal case → exact)
    eye = prior.cov @ prior.cov_inv
    assert np.allclose(eye, np.eye(prior.n_params), atol=1e-12)


def test_default_prior_rejects_bad_n_coeffs():
    with pytest.raises(ValueError, match="≥ 2|>= 2"):
        PriorSpec.default_prior(n_coeffs=1)
