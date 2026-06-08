"""Phase 10 sanity diagnostics.

Three quick checks on top of the Phase 10 artifact:

(A) Posterior covariance vs Laplace covariance.
    Empirical covariance of NUTS samples (n_chains·n_samples, K) compared
    against laplace["cov_exact"].  Frobenius and per-coordinate ratios.

(B) Surrogate vs true-forward at θ_MAP.
    Call the GS solver ONCE at θ_MAP.  Decompose
        residual_obs    = y_obs − G_true(θ_MAP)
        surrogate_bias  = G_true(θ_MAP) − G_surrogate(θ_MAP)
        noise_realised  = y_obs − G_true(θ*)
    so we can say whether the MAP error is driven by surrogate bias
    or by data noise.

(C) Posterior predictive check (cheap, surrogate-only).
    Push 500 posterior samples through the surrogate; check coverage of
    y_obs against the per-sensor predictive intervals.

Writes ``phase10_diagnostics_<timestamp>.json`` and appends a
``diagnostics`` key into ``latest.json``.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Bayesian Inversion"))
sys.path.insert(0, str(ROOT / "Forward Surrogate"))
sys.path.insert(0, str(ROOT / "Grad-Shafranov Solver"))

from bayesian_inversion import _config  # noqa: F401

from gs_solver.geometry      import DShapeBoundary
from gs_solver.grids         import RectangularGrid
from gs_solver.config        import DiagnosticConfig, SolverConfig
from gs_solver.profiles      import SplineProfile
from gs_solver.solver        import FixedBoundaryGSSolver
from gs_solver.diagnostics   import SensorLayout, DiagnosticOperator, NoiseModel
from gs_solver.dataset       import PriorSpec
from gs_solver.forward_model import ForwardModel

from forward_surrogate.pce import PCESurrogate


def _build_forward_pipeline(K: int = 5):
    bdy  = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
    grid = RectangularGrid(48, 48, R_min=3.5, R_max=9.0, Z_min=-4.0, Z_max=4.0)
    grid.attach_boundary(bdy)
    profile    = SplineProfile(np.linspace(1.5e6, 0.3e6, K))
    solver_cfg = SolverConfig(tol=1e-5, max_iter=80, relaxation=0.5)
    solver     = FixedBoundaryGSSolver(grid, profile, solver_cfg)
    seed_profile = SplineProfile(np.linspace(1.5e6, 0.3e6, K))
    seed_solver  = FixedBoundaryGSSolver(grid, seed_profile, solver_cfg)
    seed_result  = seed_solver.solve()
    diag_cfg = DiagnosticConfig(
        n_bprobes=12, n_flux_loops=8, probe_psinorm=0.85,
        noise_level=0.01, noise_floor_B=1e-4, noise_floor_psi=1e-3,
    )
    layout  = SensorLayout.default_layout(diag_cfg, bdy, seed_result)
    diag_op = DiagnosticOperator(layout, grid)
    fm = ForwardModel(solver, profile, diag_op)
    return fm, diag_op, profile


def main():
    art_dir = ROOT / "Bayesian Inversion" / "artifacts"
    latest_path = art_dir / "latest.json"
    if not latest_path.exists():
        raise SystemExit(f"{latest_path} missing — run run_phase10.py first.")
    with open(latest_path) as f:
        art = json.load(f)
    samples_path = Path(art["samples_path"])
    npz = np.load(samples_path)
    samples      = npz["samples"]                # (n_chains, n_samples, K)
    theta_star   = npz["theta_star"]
    theta_map    = npz["theta_map"]
    y_obs        = npz["y_obs"]
    y_clean_star = npz["y_clean"]
    sigma        = npz["sigma"]
    cov_exact    = npz["cov_exact"]              # may be all-NaN if non-SPD
    cov_gn       = npz["cov_gn"]
    K = int(theta_star.size)
    n_chains, n_samples, _ = samples.shape

    print("=" * 72)
    print("Phase 10 — diagnostics")
    print("=" * 72)

    # ── (A) NUTS vs Laplace covariance ──────────────────────────────────────
    flat = samples.reshape(-1, K)                # (n_chains·n_samples, K)
    nuts_mean = flat.mean(axis=0)
    nuts_cov  = np.cov(flat, rowvar=False, ddof=1)
    if np.all(np.isfinite(cov_exact)):
        ref_cov = cov_exact
        ref_name = "cov_exact"
    else:
        ref_cov = cov_gn
        ref_name = "cov_gn"
    rel_fro = float(
        np.linalg.norm(nuts_cov - ref_cov) / max(np.linalg.norm(ref_cov), 1e-300)
    )
    nuts_std = np.sqrt(np.diag(nuts_cov))
    ref_std  = np.sqrt(np.diag(ref_cov))
    std_ratio = nuts_std / ref_std

    # Compare eigenvalues
    eig_nuts = np.sort(np.linalg.eigvalsh(nuts_cov))[::-1]
    eig_ref  = np.sort(np.linalg.eigvalsh(ref_cov ))[::-1]
    eig_ratio = eig_nuts / eig_ref

    print("\n(A) NUTS empirical cov  vs  Laplace cov (%s)" % ref_name)
    print(f"    ||Σ_nuts − Σ_lap||_F / ||Σ_lap||_F = {rel_fro:.3e}")
    print(f"    diag-std ratio (Σ_nuts/Σ_lap): {np.array2string(std_ratio, precision=3)}")
    print(f"    eigenvalue ratios (descending): {np.array2string(eig_ratio, precision=3)}")
    cov_agreement_pass = bool(rel_fro < 0.15 and np.all(np.abs(np.log(std_ratio)) < 0.2))
    print(f"    Agreement pass (rel_fro < 0.15, log-std-ratio < 0.2 each): {cov_agreement_pass}")

    # ── (B) Surrogate vs true forward at θ_MAP ──────────────────────────────
    print("\n(B) Surrogate vs true forward at θ_MAP (one GS solve)")
    fm, diag_op, profile = _build_forward_pipeline(K)
    pce_path = ROOT / "Forward Surrogate" / "artifacts" / "pce"
    pce = PCESurrogate.load(str(pce_path))

    t0 = time.perf_counter()
    y_true_at_map = np.asarray(fm(theta_map))
    t_gs = time.perf_counter() - t0
    y_surr_at_map = np.asarray(pce.predict(theta_map))

    residual_obs   = y_obs - y_true_at_map        # what NUTS could not absorb
    surrogate_bias = y_true_at_map - y_surr_at_map  # G_true − G_surr at MAP
    noise_real     = y_obs - y_clean_star         # realised noise from run_phase10

    norm = np.linalg.norm
    print(f"    GS wall time:                       {t_gs:.2f} s")
    print(f"    ||noise_realised||                  = {norm(noise_real):.3e}")
    print(f"    ||y_obs − G_true(θ_MAP)||           = {norm(residual_obs):.3e}    (MAP residual against truth)")
    print(f"    ||G_true(θ_MAP) − G_surr(θ_MAP)||   = {norm(surrogate_bias):.3e}    (surrogate bias at MAP)")
    print(f"    ||noise||/||y_clean||               = {norm(noise_real)/norm(y_clean_star):.3%}")
    print(f"    ||surrogate_bias||/||y_clean||      = {norm(surrogate_bias)/norm(y_clean_star):.3%}")

    # Per-sensor in σ units
    resid_obs_zs   = residual_obs / sigma
    surr_bias_zs   = surrogate_bias / sigma
    noise_zs       = noise_real / sigma
    print(f"    max |residual_obs / σ|              = {np.max(np.abs(resid_obs_zs)):.3f}")
    print(f"    max |surrogate_bias / σ|            = {np.max(np.abs(surr_bias_zs)):.3f}")
    print(f"    max |noise / σ|                     = {np.max(np.abs(noise_zs)):.3f}")
    bias_lt_noise = float(norm(surrogate_bias) / norm(noise_real))
    print(f"    Surrogate bias / noise (||·||₂ ratio): {bias_lt_noise:.3f}")

    # ── (C) Posterior predictive check (surrogate-only, cheap) ──────────────
    print("\n(C) Posterior predictive check (surrogate-only)")
    n_ppc = min(500, flat.shape[0])
    rng = np.random.default_rng(0)
    idx = rng.choice(flat.shape[0], size=n_ppc, replace=False)
    theta_ppc = flat[idx]
    y_ppc = pce.predict(theta_ppc)             # (n_ppc, m)
    # Posterior predictive uncertainty includes both posterior spread AND noise
    y_ppc_with_noise = y_ppc + rng.standard_normal(y_ppc.shape) * sigma
    lo = np.percentile(y_ppc_with_noise, 2.5,  axis=0)
    hi = np.percentile(y_ppc_with_noise, 97.5, axis=0)
    inside_95 = float(np.mean((y_obs >= lo) & (y_obs <= hi)))
    print(f"    {n_ppc} posterior draws pushed through surrogate + noise.")
    print(f"    Fraction of y_obs entries inside 95% predictive interval: "
          f"{inside_95:.2%}   (target ≈ 95%)")

    # ── Write diagnostics back to artifact ──────────────────────────────────
    diagnostics = {
        "A_cov_vs_laplace": {
            "ref_cov_used":        ref_name,
            "rel_fro_diff":        rel_fro,
            "nuts_std_per_dim":    nuts_std.tolist(),
            "ref_std_per_dim":     ref_std.tolist(),
            "std_ratio":           std_ratio.tolist(),
            "eig_nuts":            eig_nuts.tolist(),
            "eig_ref":             eig_ref.tolist(),
            "eig_ratio":           eig_ratio.tolist(),
            "agreement_pass":      cov_agreement_pass,
        },
        "B_surrogate_vs_true_at_map": {
            "gs_wall_time_s":             float(t_gs),
            "norm_noise_realised":        float(norm(noise_real)),
            "norm_residual_at_map":       float(norm(residual_obs)),
            "norm_surrogate_bias_at_map": float(norm(surrogate_bias)),
            "rel_surrogate_bias":         float(norm(surrogate_bias) / norm(y_clean_star)),
            "rel_noise":                  float(norm(noise_real)   / norm(y_clean_star)),
            "max_residual_obs_over_sigma":   float(np.max(np.abs(resid_obs_zs))),
            "max_surrogate_bias_over_sigma": float(np.max(np.abs(surr_bias_zs))),
            "max_noise_over_sigma":          float(np.max(np.abs(noise_zs))),
            "bias_norm_over_noise_norm":  bias_lt_noise,
        },
        "C_posterior_predictive": {
            "n_draws":      int(n_ppc),
            "fraction_in_95pct": inside_95,
            "ci_lo":        lo.tolist(),
            "ci_hi":        hi.tolist(),
        },
    }
    art["diagnostics"] = diagnostics
    with open(latest_path, "w") as f:
        json.dump(art, f, indent=2)

    # Standalone copy with timestamp
    ts = time.strftime("%Y%m%d_%H%M%S")
    diag_path = art_dir / f"phase10_diagnostics_{ts}.json"
    with open(diag_path, "w") as f:
        json.dump(diagnostics, f, indent=2)
    print(f"\nWrote diagnostics to:")
    print(f"  {diag_path}")
    print(f"  appended into {latest_path}")


if __name__ == "__main__":
    main()
