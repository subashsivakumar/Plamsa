"""Phase 9 pipeline: fit both surrogates, measure, decide, write artifact.

Outputs
-------
  Forward Surrogate/artifacts/phase9_run_<timestamp>.json
  Forward Surrogate/artifacts/latest.json (symlink-equivalent copy)
  Forward Surrogate/artifacts/pce/      — saved PCESurrogate
  Forward Surrogate/artifacts/mlp/      — saved MLPSurrogate
"""
from __future__ import annotations

import os
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Forward Surrogate"))
sys.path.insert(0, str(ROOT / "Grad-Shafranov Solver"))

from gs_solver.geometry      import DShapeBoundary
from gs_solver.grids         import RectangularGrid
from gs_solver.config        import DiagnosticConfig, SolverConfig
from gs_solver.profiles      import SplineProfile
from gs_solver.solver        import FixedBoundaryGSSolver
from gs_solver.diagnostics   import SensorLayout, DiagnosticOperator, NoiseModel
from gs_solver.dataset       import PriorSpec
from gs_solver.forward_model import ForwardModel

from forward_surrogate.data      import load_training_data
from forward_surrogate.pce       import PCESurrogate
from forward_surrogate.mlp       import MLPSurrogate
from forward_surrogate.metrics   import prepare_context, measure
from forward_surrogate.decision  import decide
from forward_surrogate.artifacts import write_artifact


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    K = 5
    npz_path = ROOT / "Forward Surrogate" / "data" / "pilot.npz"
    if not npz_path.exists():
        raise SystemExit(f"Pilot data missing: {npz_path}. Run "
                         "scripts/01_generate_pilot.py first.")

    print("=" * 72)
    print("Phase 9 pipeline — measurement-first surrogate bake-off")
    print("=" * 72)

    # ── Rebuild the gs_solver pipeline used during pilot generation ────────
    bdy  = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
    grid = RectangularGrid(48, 48, R_min=3.5, R_max=9.0, Z_min=-4.0, Z_max=4.0)
    grid.attach_boundary(bdy)

    profile = SplineProfile(np.linspace(1.5e6, 0.3e6, K))
    solver_cfg = SolverConfig(tol=1e-5, max_iter=80, relaxation=0.5)
    solver = FixedBoundaryGSSolver(grid, profile, solver_cfg)

    # Seed equilibrium → sensor layout
    seed_profile = SplineProfile(np.linspace(1.5e6, 0.3e6, K))
    seed_solver  = FixedBoundaryGSSolver(grid, seed_profile, solver_cfg)
    seed_result  = seed_solver.solve()

    diag_cfg = DiagnosticConfig(
        n_bprobes=12, n_flux_loops=8, probe_psinorm=0.85,
        noise_level=0.01, noise_floor_B=1e-4, noise_floor_psi=1e-3,
    )
    layout  = SensorLayout.default_layout(diag_cfg, bdy, seed_result)
    diag_op = DiagnosticOperator(layout, grid)
    print(f"Forward model: m = {diag_op.n_obs} sensors "
          f"(2 × {diag_cfg.n_bprobes} BR/BZ + {diag_cfg.n_flux_loops} flux loops).")

    fm    = ForwardModel(solver, profile, diag_op)
    prior = PriorSpec.default_prior(n_coeffs=K)

    # Representative noise model — built at the prior mean (issue (A) in data.py)
    y_at_mean    = fm(prior.mean.copy())
    if not np.all(np.isfinite(y_at_mean)):
        raise RuntimeError("Forward model at prior mean produced NaN.")
    noise_model  = NoiseModel.from_config(diag_cfg, y_at_mean)
    sigma_median = float(np.median(noise_model.sigma))
    print(f"σ_median (noise-floor anchor) = {sigma_median:.3e}")

    # ── Load training data ─────────────────────────────────────────────────
    data = load_training_data(
        str(npz_path),
        prior=prior,
        noise_model=noise_model,
        val_fraction=0.2,
        test_fraction=0.2,
        split_seed=0,
        noise_seed=1,
    )
    print(f"Loaded {data.n_total} samples → train {data.n_train} | "
          f"val {data.n_val} | test {data.n_test}.")

    # ── Fit PCE ────────────────────────────────────────────────────────────
    print("\n[1/4] Fitting PCESurrogate (LARS + hybrid LOO) …")
    pce = PCESurrogate(prior, max_degree=8, q_norm=0.6, n_cv=5)
    t0 = time.perf_counter()
    pce_fit = pce.fit(data)
    print(f"   PCE fit: {time.perf_counter() - t0:.1f}s | "
          f"train_rmse={pce_fit.train_rmse:.3e} | "
          f"active terms total = {pce_fit.extras['active_terms_total']} / "
          f"{pce_fit.extras['basis_size'] * data.m} "
          f"(sparsity {pce_fit.extras['sparsity_ratio'] * 100:.1f}%).")

    # ── Fit MLP ────────────────────────────────────────────────────────────
    print("\n[2/4] Fitting MLPSurrogate (3×64 tanh, Adam, 3 restarts) …")
    mlp = MLPSurrogate(prior, n_hidden=64, n_layers=3, n_restarts=3,
                       max_steps=10_000, lr=1e-3, batch_size=128, seed_base=0,
                       val_eval_every=200)
    t0 = time.perf_counter()
    mlp_fit = mlp.fit(data)
    print(f"   MLP fit: {time.perf_counter() - t0:.1f}s | "
          f"train_rmse={mlp_fit.train_rmse:.3e} | "
          f"val_rmse={mlp_fit.val_rmse:.3e} | "
          f"best restart = {mlp_fit.extras['best_restart_index']} "
          f"(per-restart val (normalised) = "
          f"{[f'{v:.3e}' for v in mlp_fit.extras['per_restart_val_rmse_normalised']]}).")

    # ── Save fitted surrogates ─────────────────────────────────────────────
    art_dir = ROOT / "Forward Surrogate" / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    pce.save(str(art_dir / "pce"))
    mlp.save(str(art_dir / "mlp"))

    # ── Measurement context (FD calibration + Saltelli true-solver Sobol) ──
    print("\n[3/4] Preparing measurement context (FD calibration + "
          "Saltelli Sobol on true solver) …")
    n_sobol = 2048   # Tier 1 upgrade: 8× more Saltelli samples for tighter Sobol reference
    t0 = time.perf_counter()
    ctx = prepare_context(
        data=data, true_forward_model=fm,
        n_sobol_samples_saltelli=n_sobol,
        calibration_seed=0, sobol_seed=1,
    )
    print(f"   Context built in {time.perf_counter() - t0:.1f}s "
          f"(Saltelli used {n_sobol * (K + 2)} true-solver evaluations); "
          f"calibrated FD step h = {ctx.fd_step_h:.2e}.")

    # ── Measure both surrogates ────────────────────────────────────────────
    print("\n[4/4] Running 5-test measurement protocol …")
    rng = np.random.default_rng(7)
    t0 = time.perf_counter()
    m_pce = measure(pce, data, fm, ctx,
                    n_jacobian_points=15, lhs_seed=100,
                    edge_seed=200,
                    timing_batch_size=32, timing_repeats=5)
    print(f"   PCE measured in {time.perf_counter() - t0:.1f}s.")
    t0 = time.perf_counter()
    m_mlp = measure(mlp, data, fm, ctx,
                    n_jacobian_points=15, lhs_seed=100,
                    edge_seed=200,
                    timing_batch_size=32, timing_repeats=5)
    print(f"   MLP measured in {time.perf_counter() - t0:.1f}s.")

    # ── Decide ─────────────────────────────────────────────────────────────
    print()
    decision = decide(m_pce, m_mlp, sigma_median=sigma_median)

    # Headline summary
    print("=" * 72)
    print("  PCE rmse =", f"{m_pce.rmse_overall:.3e}",
          " | rmse/σ_med =", f"{m_pce.rmse_over_noise_median:.2e}",
          " | J col-norm max =", f"{m_pce.j_col_norm_relerr_max:.2e}",
          " | stiff angle max =",
          f"{np.degrees(m_pce.fisher_principal_angle_stiff_max_rad):.2f}°")
    print("  MLP rmse =", f"{m_mlp.rmse_overall:.3e}",
          " | rmse/σ_med =", f"{m_mlp.rmse_over_noise_median:.2e}",
          " | J col-norm max =", f"{m_mlp.j_col_norm_relerr_max:.2e}",
          " | stiff angle max =",
          f"{np.degrees(m_mlp.fisher_principal_angle_stiff_max_rad):.2f}°")
    print("-" * 72)
    print(f"  WINNER: {decision.winner}")
    for line in decision.reasoning:
        print("    " + line)
    for warning in decision.warnings:
        print("    [warning] " + warning)
    print("=" * 72)

    # ── Write artifact ─────────────────────────────────────────────────────
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    artifact_path = art_dir / f"phase9_run_{timestamp}.json"
    write_artifact(
        str(artifact_path),
        decision=decision,
        pce_metrics=m_pce, mlp_metrics=m_mlp,
        pce_fit_report=pce_fit, mlp_fit_report=mlp_fit,
        data_metadata=data.metadata,
        sigma_median=sigma_median,
        context_seeds=ctx.seeds,
        notes=(
            "Strategy doc names 'Legendre basis (Gaussian prior after "
            "reparameterization)'; resolved to Hermite-on-N(0,1) since "
            "Hermite is the orthogonal family for the Gaussian measure. "
            "Diagonal-covariance reparameterization ξ = (θ−μ₀)/σ₀. "
            "PCE consumes train ∪ val with internal LarsCV; MLP uses val "
            "for restart selection — documented asymmetry."
        ),
        gs_solver_root=str(ROOT / "Grad-Shafranov Solver"),
    )

    latest_path = art_dir / "latest.json"
    shutil.copy(str(artifact_path), str(latest_path))
    print(f"\nWrote artifact: {artifact_path}")
    print(f"Also as:        {latest_path}")


if __name__ == "__main__":
    main()
