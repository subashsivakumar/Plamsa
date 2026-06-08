"""
Tests for forward_model.py — Phase 8 of the GS solver pipeline.

This is the last solver-side module: an end-to-end forward operator that
glues SplineProfile → solver → DiagnosticOperator into one callable.

What these tests actually defend
--------------------------------
- Shape + no-exception contract on every public method.
- The FD step formula is correct *and* the FD signal is above the Picard
  noise floor — this catches the trap where a literal absolute eps=1e-5
  with θ ~ 1e6 silently returns J ≡ 0.
- Fisher = JᵀΣ⁻¹J is symmetric and positive semidefinite (PSD, not strict —
  rank deficiency is the thesis's central finding, not a bug).
- Posterior Hessian H = I + C₀⁻¹ is strictly positive definite under a
  proper Gaussian prior; np.linalg.inv(H) does not raise; the resulting
  Laplace covariance is narrower than the prior on every coordinate.
- The Fisher trace grows with sensor count (data quantity → more info).
- The NaN-return path is reachable (extra test beyond the spec — forces
  non-convergence with max_iter=1 to exercise the path explicitly).
"""
from __future__ import annotations

import numpy as np
import pytest

from gs_solver.geometry import DShapeBoundary
from gs_solver.grids import RectangularGrid
from gs_solver.config import DiagnosticConfig, SolverConfig
from gs_solver.profiles import SplineProfile
from gs_solver.solver import FixedBoundaryGSSolver
from gs_solver.diagnostics import (
    SensorLayout,
    NoiseModel,
    DiagnosticOperator,
)
from gs_solver.dataset import PriorSpec
from gs_solver.forward_model import ForwardModel


# ── Helpers ──────────────────────────────────────────────────────────────────

def _build_pipeline(
    n_bprobes:    int   = 12,
    n_flux_loops: int   = 8,
    nr:           int   = 48,
    nz:           int   = 48,
    solver_cfg:   SolverConfig | None = None,
    seed_theta:   np.ndarray | None = None,
):
    """Build a (ForwardModel, DiagnosticConfig) pair on a 48×48 D-shape.

    Uses a separate seed solver to build the sensor layout (the layout has
    to come from a converged equilibrium, but the ForwardModel solver may
    deliberately be configured to fail — see test_call_returns_nan_when_solver_does_not_converge).
    """
    bdy  = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
    grid = RectangularGrid(nr, nz, R_min=3.5, R_max=9.0,
                           Z_min=-4.0, Z_max=4.0)
    grid.attach_boundary(bdy)

    profile = SplineProfile(np.full(5, 1.0e6) if seed_theta is None
                            else np.asarray(seed_theta, dtype=float))
    if solver_cfg is None:
        solver_cfg = SolverConfig(tol=1e-7, max_iter=100, relaxation=0.5)
    solver = FixedBoundaryGSSolver(grid, profile, solver_cfg)

    # Independent seed solve (always well-tolerant) for the sensor layout
    seed_profile = SplineProfile(np.full(5, 1.0e6))
    seed_solver  = FixedBoundaryGSSolver(
        grid, seed_profile,
        SolverConfig(tol=1e-6, max_iter=100, relaxation=0.5),
    )
    seed_result  = seed_solver.solve()
    assert seed_result.converged, "Seed solve failed — bad fixture parameters."

    diag_cfg = DiagnosticConfig(
        n_bprobes=n_bprobes, n_flux_loops=n_flux_loops,
        probe_psinorm=0.85,
        noise_level=0.01, noise_floor_B=1e-4, noise_floor_psi=1e-3,
    )
    layout = SensorLayout.default_layout(diag_cfg, bdy, seed_result)
    op     = DiagnosticOperator(layout, grid)

    return ForwardModel(solver, profile, op), diag_cfg


# ── Module-scoped fixtures ──────────────────────────────────────────────────

@pytest.fixture(scope="module")
def setup():
    """The standard 48×48 / 12 B-probes / 8 flux loops pipeline."""
    fm, diag_cfg = _build_pipeline(n_bprobes=12, n_flux_loops=8)
    prior        = PriorSpec.default_prior(n_coeffs=5)
    theta        = prior.mean.copy()
    y_clean      = fm(theta)
    noise        = NoiseModel.from_config(diag_cfg, y_clean)
    return {
        "fm":       fm,
        "diag_cfg": diag_cfg,
        "prior":    prior,
        "theta":    theta,
        "noise":    noise,
        "y_clean":  y_clean,
    }


# ── 1. __call__ shape ────────────────────────────────────────────────────────

def test_call_shape(setup):
    fm, theta = setup["fm"], setup["theta"]
    y = fm(theta)
    assert y.shape == (fm.n_obs,)
    assert y.shape == (32,)               # 2·12 + 8
    assert np.all(np.isfinite(y))


# ── 2. __call__ does not raise on degenerate θ ──────────────────────────────

def test_call_returns_nan_on_bad_theta(setup):
    """All-zero coefficients → j_φ ≡ 0 → trivial ψ = 0 solution.

    The solver converges to ψ = 0; observations are all zero, not NaN.
    The spec only requires (shape, no exception) — the actual NaN-return
    path is exercised separately below.
    """
    fm = setup["fm"]
    y = fm(np.zeros(fm.n_params))
    assert y.shape == (fm.n_obs,)


def test_call_returns_nan_when_solver_does_not_converge():
    """Force non-convergence with max_iter=1 and verify NaN propagation."""
    bad_cfg = SolverConfig(tol=1e-12, max_iter=1, relaxation=0.5)
    fm, _   = _build_pipeline(
        n_bprobes=4, n_flux_loops=4, solver_cfg=bad_cfg,
        seed_theta=np.array([1.5e6, 1.2e6, 9e5, 6e5, 3e5]),
    )
    y = fm(np.array([1.5e6, 1.2e6, 9e5, 6e5, 3e5]))
    assert y.shape == (fm.n_obs,)
    assert np.all(np.isnan(y)), "Expected NaN-filled vector on non-convergence"


# ── 3. Jacobian shape and finiteness ────────────────────────────────────────

def test_jacobian_shape(setup):
    fm, theta = setup["fm"], setup["theta"]
    J = fm.jacobian(theta)
    assert J.shape == (fm.n_obs, fm.n_params)
    assert np.all(np.isfinite(J))


# ── 4. Every Jacobian column carries signal ─────────────────────────────────

def test_jacobian_columns_nonzero(setup):
    """If eps is too small relative to θ, FD signal sinks below Picard
    noise and entire columns become zero — this test catches that."""
    fm, theta = setup["fm"], setup["theta"]
    J = fm.jacobian(theta)
    for j in range(fm.n_params):
        col_max = float(np.max(np.abs(J[:, j])))
        assert col_max > 0.0, (
            f"Jacobian column {j} is identically zero — FD step is too "
            f"small for θ_j={theta[j]:.3e}; check the relative-scaling."
        )


# ── 5. Jacobian matches its definition ──────────────────────────────────────

def test_jacobian_consistency(setup):
    """Re-derive J[:, j] from __call__ with the same per-coordinate step
    `h_j = eps · max(|θ_j|, 1)` the implementation uses.

    Both paths invoke the same deterministic Picard solver on the same θ ±
    h_j perturbations, so agreement is bit-level — 1e-10 tolerance is loose.
    """
    fm, theta = setup["fm"], setup["theta"]
    eps = 1e-5
    J   = fm.jacobian(theta, eps=eps)

    for j in range(fm.n_params):
        h = eps * max(abs(theta[j]), 1.0)
        theta_plus  = theta.copy(); theta_plus [j] += h
        theta_minus = theta.copy(); theta_minus[j] -= h
        y_plus      = fm(theta_plus)
        y_minus     = fm(theta_minus)
        J_manual_j  = (y_plus - y_minus) / (2.0 * h)
        assert np.allclose(J[:, j], J_manual_j, atol=1e-10), (
            f"Column {j} disagrees with manual FD: "
            f"max diff = {np.max(np.abs(J[:, j] - J_manual_j)):.3e}"
        )


# ── 6. Fisher shape + symmetry ──────────────────────────────────────────────

def test_fisher_shape_and_symmetry(setup):
    fm, theta, noise = setup["fm"], setup["theta"], setup["noise"]
    I = fm.fisher_information(theta, noise)
    assert I.shape == (fm.n_params, fm.n_params)
    assert np.allclose(I, I.T, atol=1e-12), "I(θ) is not symmetric"


# ── 7. Fisher is PSD (rank deficiency is allowed and expected) ──────────────

def test_fisher_psd(setup):
    """All eigenvalues ≥ −1e-10 (tiny negatives from floating-point only).

    We do NOT assert strict positivity — rank deficiency of I(θ) is the
    thesis's central finding, not a bug.
    """
    fm, theta, noise = setup["fm"], setup["theta"], setup["noise"]
    I = fm.fisher_information(theta, noise)
    eigvals = np.linalg.eigvalsh(I)
    assert np.all(eigvals >= -1e-10), (
        f"Smallest Fisher eigenvalue = {eigvals.min():.3e} — not PSD."
    )


# ── 8. Posterior Hessian is SPD; inversion works ────────────────────────────

def test_posterior_hessian_positive_definite(setup):
    fm, theta, noise, prior = (setup["fm"], setup["theta"], setup["noise"],
                               setup["prior"])
    H = fm.posterior_hessian(theta, noise, prior.cov_inv)
    eigvals = np.linalg.eigvalsh(H)
    assert np.all(eigvals > 0), (
        f"Posterior Hessian has non-positive eigenvalue {eigvals.min():.3e} "
        "— proper Gaussian prior should make it SPD."
    )
    # Must invert without error
    Sigma_post = np.linalg.inv(H)
    assert Sigma_post.shape == (fm.n_params, fm.n_params)


# ── 9. Posterior covariance shrinks below the prior ─────────────────────────

def test_laplace_covariance_reasonable(setup):
    """Per-coordinate posterior variance ≤ prior variance — data is informative.

    Strict inequality is expected on this setup (32 obs, 5 params, well above
    noise floor), but we allow equality to a small tolerance: a fully sloppy
    direction could push diag(H⁻¹) right up against diag(C₀).
    """
    fm, theta, noise, prior = (setup["fm"], setup["theta"], setup["noise"],
                               setup["prior"])
    H = fm.posterior_hessian(theta, noise, prior.cov_inv)
    laplace_cov  = np.linalg.inv(H)
    diag_post    = np.diag(laplace_cov)
    diag_prior   = np.diag(prior.cov)
    assert np.all(diag_post > 0), "Posterior covariance has non-positive diag"
    assert np.all(diag_post <= diag_prior + 1e-8 * diag_prior), (
        "diag(H⁻¹) exceeds diag(C₀) — data is not narrowing the posterior."
    )


# ── 10. More sensors → more Fisher information ──────────────────────────────

def test_fisher_increases_with_more_sensors():
    """tr(I) is monotone in the number of independent observations
    (each adds a non-negative term to JᵀΣ⁻¹J)."""
    prior = PriorSpec.default_prior(n_coeffs=5)
    theta = prior.mean.copy()

    fm_8,  cfg_8  = _build_pipeline(n_bprobes=8,  n_flux_loops=4)
    fm_16, cfg_16 = _build_pipeline(n_bprobes=16, n_flux_loops=4)

    y_8   = fm_8 (theta);   noise_8  = NoiseModel.from_config(cfg_8,  y_8)
    y_16  = fm_16(theta);   noise_16 = NoiseModel.from_config(cfg_16, y_16)

    I_8   = fm_8 .fisher_information(theta, noise_8)
    I_16  = fm_16.fisher_information(theta, noise_16)

    tr_8, tr_16 = float(np.trace(I_8)), float(np.trace(I_16))
    assert tr_16 > tr_8, (
        f"tr(I_16)={tr_16:.3e} ≤ tr(I_8)={tr_8:.3e} — Fisher did not "
        "increase with more sensors."
    )


# ── 11. Constructor safety — mismatched profile / grid raise ────────────────

class TestConstructorSafety:

    def test_mismatched_profile_raises(self):
        bdy  = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
        grid = RectangularGrid(32, 32, R_min=3.5, R_max=9.0,
                               Z_min=-4.0, Z_max=4.0)
        grid.attach_boundary(bdy)
        profile_a = SplineProfile(np.full(5, 1e6))
        profile_b = SplineProfile(np.full(5, 1e6))                # different instance
        solver    = FixedBoundaryGSSolver(grid, profile_a,
                                          SolverConfig(max_iter=20))
        seed      = solver.solve()
        layout    = SensorLayout.default_layout(
            DiagnosticConfig(n_bprobes=4, n_flux_loops=4, probe_psinorm=0.85,
                             noise_level=0.01, noise_floor_B=1e-4,
                             noise_floor_psi=1e-3),
            bdy, seed,
        )
        op = DiagnosticOperator(layout, grid)
        with pytest.raises(ValueError, match="SAME instance"):
            ForwardModel(solver, profile_b, op)

    def test_mismatched_grid_raises(self):
        bdy  = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
        grid_a = RectangularGrid(32, 32, R_min=3.5, R_max=9.0,
                                 Z_min=-4.0, Z_max=4.0)
        grid_a.attach_boundary(bdy)
        grid_b = RectangularGrid(32, 32, R_min=3.5, R_max=9.0,
                                 Z_min=-4.0, Z_max=4.0)
        grid_b.attach_boundary(bdy)                               # different instance
        profile = SplineProfile(np.full(5, 1e6))
        solver  = FixedBoundaryGSSolver(grid_a, profile,
                                        SolverConfig(max_iter=20))
        seed    = solver.solve()
        layout  = SensorLayout.default_layout(
            DiagnosticConfig(n_bprobes=4, n_flux_loops=4, probe_psinorm=0.85,
                             noise_level=0.01, noise_floor_B=1e-4,
                             noise_floor_psi=1e-3),
            bdy, seed,
        )
        op = DiagnosticOperator(layout, grid_b)                    # built on grid_b
        with pytest.raises(ValueError, match="SAME instance"):
            ForwardModel(solver, profile, op)

    def test_bad_theta_shape_raises(self, setup):
        fm = setup["fm"]
        with pytest.raises(ValueError, match="theta has shape"):
            fm(np.zeros(3))
        with pytest.raises(ValueError, match="theta has shape"):
            fm.jacobian(np.zeros(3))
