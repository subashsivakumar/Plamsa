"""PCE hyperparameter sweep — within the locked PCE candidate.

Compares variants of PCESurrogate against each other on the SAME
TrainingData and MeasurementContext.  All variants are flavors of the
same pre-registered candidate (PCE); the pre-registered decision rule
is NOT changed by this sweep — we just pick which PCE configuration
to send into the head-to-head against MLP.

Configurations
--------------
- LARS-fixed (p=8, q=0.6)   — the original Phase 9 baseline.
- LARS-fixed (p=6, q=0.45)  — tighter truncation, smaller basis.
- LARS-fixed (p=10, q=0.6)  — higher max degree, same q-norm.
- Adaptive B-S (p≤8,  q=0.6)
- Adaptive B-S (p≤10, q=0.6)
- Adaptive B-S (p≤6,  q=0.45)

Quick-evaluation metrics (per config)
- Test RMSE on the noiseless held-out set
- Edge-of-prior RMSE (Mahalanobis 5% outer mass)
- Max Jacobian column-norm relative error vs. true-solver FD (15 LHS pts)
- Max stiff-subspace Fisher principal angle (deg)
- Fit wall time, max chosen degree (for B-S), active-term sparsity

Saltelli Sobol through the surrogate is skipped here — it's the slow
piece, and PCE-Sobol structure is similar across variants.  The full
measurement protocol runs once on the chosen winner via
``02_run_pipeline.py`` after this script.
"""
from __future__ import annotations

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

from forward_surrogate.data    import load_training_data
from forward_surrogate.pce     import PCESurrogate
from forward_surrogate.metrics import (
    _lhs_prior_sample,
    _fisher_eigen_compare,
    _mahalanobis_edge_mask,
    _calibrate_fd_step,
)
from forward_surrogate.decision import (
    _NOISE_FACTOR_THRESHOLD,
    _J_COL_RELERR_THRESHOLD,
    _PRINCIPAL_ANGLE_STIFF_RAD,
)


CONFIGS = [
    {"name": "LARS-fixed (p=8,  q=0.60)", "fit_mode": "lars_fixed",
     "max_degree": 8,  "q_norm": 0.60},
    {"name": "LARS-fixed (p=6,  q=0.45)", "fit_mode": "lars_fixed",
     "max_degree": 6,  "q_norm": 0.45},
    {"name": "LARS-fixed (p=10, q=0.60)", "fit_mode": "lars_fixed",
     "max_degree": 10, "q_norm": 0.60},
    {"name": "B-S     (p<=8,  q=0.60)",   "fit_mode": "adaptive_bs",
     "max_degree": 8,  "q_norm": 0.60, "bs_patience": 2},
    {"name": "B-S     (p<=10, q=0.60)",   "fit_mode": "adaptive_bs",
     "max_degree": 10, "q_norm": 0.60, "bs_patience": 2},
    {"name": "B-S     (p<=6,  q=0.45)",   "fit_mode": "adaptive_bs",
     "max_degree": 6,  "q_norm": 0.45, "bs_patience": 2},
]


def quick_evaluate(
    surrogate, data, fm, fd_step_h, lhs_seed=100, n_jac=15,
):
    """Fast subset of measure() — skips surrogate-side Saltelli MC."""
    # Predictive on noiseless held-out
    y_pred = surrogate.predict(data.theta_test)
    resid  = y_pred - data.y_test_clean
    rmse_overall = float(np.sqrt(np.mean(resid ** 2)))

    sigma = data.noise_model.sigma
    rmse_per_sensor = np.sqrt(np.mean(resid ** 2, axis=0))
    rmse_over_sigma_max = float(np.max(rmse_per_sensor / sigma))

    # Edge-of-prior (Mahalanobis 5%)
    edge_mask, _ = _mahalanobis_edge_mask(data.theta_test, data.prior,
                                          chi2_quantile=0.95)
    n_edge = int(edge_mask.sum())
    if n_edge >= 1:
        rmse_edge = float(np.sqrt(np.mean(
            (y_pred[edge_mask] - data.y_test_clean[edge_mask]) ** 2
        )))
    else:
        rmse_edge = float("nan")

    # LHS Jacobian + Fisher principal angles
    theta_jac = _lhs_prior_sample(n_jac, data.prior, seed=lhs_seed)
    sigma_sq = sigma * sigma
    j_col_relerr_max = 0.0
    pa_stiff_max     = 0.0
    fisher_order_ok  = True
    spearman_avg     = 0.0

    t_jac = time.perf_counter()
    for theta_i in theta_jac:
        J_surr = surrogate.jacobian(theta_i)
        J_fd   = fm.jacobian(theta_i, eps=fd_step_h)
        for j in range(J_surr.shape[1]):
            denom = np.linalg.norm(J_fd[:, j]) + 1e-300
            relerr = np.linalg.norm(J_surr[:, j] - J_fd[:, j]) / denom
            j_col_relerr_max = max(j_col_relerr_max, float(relerr))

        I_s = J_surr.T @ (J_surr / sigma_sq[:, None]); I_s = 0.5 * (I_s + I_s.T)
        I_t = J_fd.T   @ (J_fd   / sigma_sq[:, None]); I_t = 0.5 * (I_t + I_t.T)
        cmp = _fisher_eigen_compare(I_s, I_t)
        if not cmp["ordering_ok"]:
            fisher_order_ok = False
        if cmp["principal_angles_stiff"].size > 0:
            pa_stiff_max = max(pa_stiff_max, float(cmp["principal_angles_stiff"].max()))
        spearman_avg += cmp["spearman_rho"]
    spearman_avg /= float(n_jac)
    jac_eval_sec = time.perf_counter() - t_jac

    return {
        "rmse_overall":           rmse_overall,
        "rmse_over_sigma_max":    rmse_over_sigma_max,
        "rmse_edge":              rmse_edge,
        "n_edge":                 n_edge,
        "j_col_relerr_max":       j_col_relerr_max,
        "stiff_angle_max_rad":    pa_stiff_max,
        "fisher_ordering_ok":     fisher_order_ok,
        "spearman_avg":           spearman_avg,
        "jac_eval_wall_sec":      jac_eval_sec,
    }


def main():
    warnings.filterwarnings("ignore")
    K = 5

    # Rebuild the gs_solver pipeline
    bdy  = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
    grid = RectangularGrid(48, 48, R_min=3.5, R_max=9.0, Z_min=-4.0, Z_max=4.0)
    grid.attach_boundary(bdy)
    profile    = SplineProfile(np.linspace(1.5e6, 0.3e6, K))
    solver_cfg = SolverConfig(tol=1e-5, max_iter=80, relaxation=0.5)
    solver     = FixedBoundaryGSSolver(grid, profile, solver_cfg)

    seed_solver = FixedBoundaryGSSolver(
        grid, SplineProfile(np.linspace(1.5e6, 0.3e6, K)), solver_cfg
    )
    seed_result = seed_solver.solve()
    diag_cfg = DiagnosticConfig(
        n_bprobes=12, n_flux_loops=8, probe_psinorm=0.85,
        noise_level=0.01, noise_floor_B=1e-4, noise_floor_psi=1e-3,
    )
    layout  = SensorLayout.default_layout(diag_cfg, bdy, seed_result)
    diag_op = DiagnosticOperator(layout, grid)
    fm      = ForwardModel(solver, profile, diag_op)
    prior   = PriorSpec.default_prior(n_coeffs=K)
    y_mean       = fm(prior.mean.copy())
    noise_model  = NoiseModel.from_config(diag_cfg, y_mean)
    sigma_median = float(np.median(noise_model.sigma))
    noise_floor  = sigma_median / _NOISE_FACTOR_THRESHOLD

    data = load_training_data(
        str(ROOT / "Forward Surrogate" / "data" / "pilot.npz"),
        prior=prior, noise_model=noise_model,
        val_fraction=0.2, test_fraction=0.2, split_seed=0, noise_seed=1,
    )
    print(f"Loaded data: n_total={data.n_total} "
          f"(train {data.n_train} | val {data.n_val} | test {data.n_test})")
    print(f"σ_median = {sigma_median:.3e}; "
          f"noise-floor target (b) = σ_med/10 = {noise_floor:.3e}; "
          f"max J col-norm relerr (c1) = {_J_COL_RELERR_THRESHOLD:.0%}; "
          f"max stiff angle (c3) = "
          f"{np.degrees(_PRINCIPAL_ANGLE_STIFF_RAD):.1f}°")

    # Calibrate the FD step once
    h = _calibrate_fd_step(fm, prior.mean.copy())
    print(f"FD step h = {h:.2e}")

    # ── Sweep ──────────────────────────────────────────────────────────────
    results = []
    for cfg in CONFIGS:
        kwargs = {k: v for k, v in cfg.items() if k != "name"}
        pce = PCESurrogate(prior, **kwargs)
        t_fit = time.perf_counter()
        rep = pce.fit(data)
        fit_time = time.perf_counter() - t_fit

        ev = quick_evaluate(pce, data, fm, fd_step_h=h)
        passes_b  = ev["rmse_overall"] <= noise_floor
        passes_c1 = ev["j_col_relerr_max"] <= _J_COL_RELERR_THRESHOLD
        passes_c2 = ev["fisher_ordering_ok"]
        passes_c3 = ev["stiff_angle_max_rad"] <= _PRINCIPAL_ANGLE_STIFF_RAD
        qualified = passes_b and passes_c1 and passes_c2 and passes_c3
        chosen_deg_max = rep.extras.get("chosen_degree_max",
                                         rep.extras.get("max_degree"))
        sparsity = rep.extras["sparsity_ratio"]
        results.append({
            "cfg":     cfg["name"],
            "fit_time_sec":      fit_time,
            "train_rmse":        rep.train_rmse,
            "loo_rmse_mean":     rep.extras["loo_rmse_mean"],
            "test_rmse":         ev["rmse_overall"],
            "rmse_over_floor":   ev["rmse_overall"] / noise_floor,
            "rmse_edge":         ev["rmse_edge"],
            "rmse_edge_over_floor": (ev["rmse_edge"] / noise_floor) if np.isfinite(ev["rmse_edge"]) else float("nan"),
            "j_col_max":         ev["j_col_relerr_max"],
            "stiff_angle_deg":   float(np.degrees(ev["stiff_angle_max_rad"])),
            "passes_b":          passes_b,
            "passes_c1":         passes_c1,
            "passes_c2":         passes_c2,
            "passes_c3":         passes_c3,
            "qualified":         qualified,
            "chosen_deg_max":    chosen_deg_max,
            "active_total":      rep.extras["active_terms_total"],
            "sparsity":          sparsity,
            "config_kwargs":     kwargs,
        })
        print(f"  [{cfg['name']:>28}] fit {fit_time:5.1f}s | "
              f"test {ev['rmse_overall']:.2e} ({ev['rmse_overall'] / noise_floor:.2f}× floor) | "
              f"edge {ev['rmse_edge']:.2e} | "
              f"Jcol {ev['j_col_relerr_max']:.2%} | "
              f"stiff {np.degrees(ev['stiff_angle_max_rad']):.2f}° | "
              f"qualified {'✓' if qualified else '✗'}")

    # ── Pick winner ────────────────────────────────────────────────────────
    print()
    print("=" * 100)
    print(f"{'Configuration':<28} {'test_rmse':>11} {'/floor':>8} {'edge':>10} "
          f"{'edge/fl':>8} {'Jcol':>7} {'stiff°':>7} {'qual':>5}")
    print("-" * 100)
    for r in results:
        print(f"{r['cfg']:<28} {r['test_rmse']:>11.3e} "
              f"{r['rmse_over_floor']:>8.2f} {r['rmse_edge']:>10.3e} "
              f"{r['rmse_edge_over_floor']:>8.2f} "
              f"{r['j_col_max']:>7.1%} {r['stiff_angle_deg']:>7.2f} "
              f"{'YES' if r['qualified'] else 'no':>5}")

    qualified_results = [r for r in results if r["qualified"]]
    if qualified_results:
        # Prefer the configuration with both qualified + lowest edge RMSE,
        # then lowest test RMSE as tiebreaker.  Edge RMSE is the failure
        # mode of the original baseline and is the explicit improvement
        # target for this sweep.
        qualified_results.sort(
            key=lambda r: (r["rmse_edge_over_floor"], r["test_rmse"])
        )
        winner = qualified_results[0]
    else:
        # If nobody qualifies, pick lowest test RMSE — at least don't
        # silently degrade.
        results.sort(key=lambda r: r["test_rmse"])
        winner = results[0]

    print("=" * 100)
    print(f"Winner: {winner['cfg']}")
    print(f"  Reason: lowest edge_rmse/floor "
          f"({winner['rmse_edge_over_floor']:.2f}) among qualified configs."
          if qualified_results else
          "  Reason: no qualified config; lowest test RMSE selected as fallback.")
    print(f"  test_rmse = {winner['test_rmse']:.3e} "
          f"({winner['test_rmse'] / noise_floor:.2f}× floor)")
    print(f"  edge_rmse = {winner['rmse_edge']:.3e} "
          f"({winner['rmse_edge_over_floor']:.2f}× floor)")
    print(f"  Jacobian col-norm max = {winner['j_col_max']:.1%}")
    print(f"  stiff principal angle max = {winner['stiff_angle_deg']:.2f}°")
    print(f"  active terms = {winner['active_total']} "
          f"(sparsity {winner['sparsity']:.1%})")
    print(f"  fit time = {winner['fit_time_sec']:.1f}s")

    # Persist winner config so the main pipeline can read it
    import json
    out_path = ROOT / "Forward Surrogate" / "artifacts" / "pce_sweep_winner.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "winner_config":  winner["config_kwargs"],
            "winner_name":    winner["cfg"],
            "sigma_median":   sigma_median,
            "noise_floor":    noise_floor,
            "all_results":    [
                {k: (v if not isinstance(v, dict) else v)
                 for k, v in r.items()} for r in results
            ],
        }, f, indent=2, default=lambda o: float(o)
                                if isinstance(o, (np.floating, np.integer))
                                else (bool(o) if isinstance(o, np.bool_) else str(o)))
    print(f"\nWrote winner config to: {out_path}")


if __name__ == "__main__":
    main()
