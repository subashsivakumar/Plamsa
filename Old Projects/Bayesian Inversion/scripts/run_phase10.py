"""Phase 10 end-to-end: load PCE → draw θ* → MAP → Laplace → NUTS → artifact.

The GS solver is called ONCE (to generate y_obs from a freshly drawn θ*);
all inversion machinery downstream uses the Phase 9 PCE surrogate.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Bayesian Inversion"))
sys.path.insert(0, str(ROOT / "Forward Surrogate"))
sys.path.insert(0, str(ROOT / "Grad-Shafranov Solver"))

# Configure JAX before any array is created.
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

from bayesian_inversion.log_posterior import make_log_posterior
from bayesian_inversion.map_estimate  import find_map
from bayesian_inversion.laplace       import laplace_approximation
from bayesian_inversion.nuts          import run_nuts


# ── Reproducibility metadata for the artifact ───────────────────────────────

def _package_versions() -> dict:
    import importlib.metadata as ilm
    pkgs = ["numpy", "scipy", "chaospy", "jax", "jaxlib",
            "equinox", "optax", "blackjax", "arviz", "matplotlib"]
    out = {}
    for p in pkgs:
        try:
            out[p] = ilm.version(p)
        except Exception:
            out[p] = "not_installed"
    return out


def main():
    print("=" * 72)
    print("Phase 10 — Bayesian inversion (MAP + Laplace + NUTS) on PCE surrogate")
    print("=" * 72)

    K = 5
    seed = 0

    # ── 1. Rebuild the gs_solver pipeline (used ONCE to generate y_obs) ───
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
    fm      = ForwardModel(solver, profile, diag_op)
    prior   = PriorSpec.default_prior(n_coeffs=K)

    # Representative noise model (built at prior mean, used everywhere)
    y_at_mean = fm(prior.mean.copy())
    if not np.all(np.isfinite(y_at_mean)):
        raise RuntimeError("ForwardModel at prior mean returned NaN.")
    noise_model = NoiseModel.from_config(diag_cfg, y_at_mean)
    sigma = np.asarray(noise_model.sigma)
    sigma_median = float(np.median(sigma))
    print(f"σ_median = {sigma_median:.3e}, K = {K}, m = {diag_op.n_obs}")

    # ── 2. Load Phase 9 PCE surrogate ─────────────────────────────────────
    pce_path = ROOT / "Forward Surrogate" / "artifacts" / "pce"
    pce = PCESurrogate.load(str(pce_path))
    print(f"Loaded PCE from {pce_path} (K={pce.n_params}, m={pce.n_obs})")

    # ── 3. Draw θ*, compute y_obs once ────────────────────────────────────
    rng = np.random.default_rng(seed)
    theta_star = prior.sample(rng)
    y_clean    = fm(theta_star)
    if not np.all(np.isfinite(y_clean)):
        raise RuntimeError("Forward model on sampled θ* returned NaN.")
    noise_real = rng.standard_normal(diag_op.n_obs) * sigma
    y_obs      = y_clean + noise_real
    print(f"Drew θ* and computed y_obs (||noise||₂/||y_clean||₂ = "
          f"{np.linalg.norm(noise_real)/np.linalg.norm(y_clean):.3f})")

    # ── 4. Build JAX log-posterior ────────────────────────────────────────
    logp = make_log_posterior(pce, prior, y_obs, sigma)

    # ── 5. MAP ────────────────────────────────────────────────────────────
    print("\n[1/3] MAP via L-BFGS …")
    t0 = time.perf_counter()
    theta_map, map_info = find_map(
        logp, prior.mean.copy(), max_iter=2000, tol=1e-7, verbose=False,
    )
    t_map = time.perf_counter() - t0
    theta_map_np = np.asarray(theta_map)
    err_map = float(np.linalg.norm(theta_map_np - theta_star) /
                    np.linalg.norm(theta_star))
    print(f"   MAP done in {t_map:.1f}s | converged={map_info['converged']} | "
          f"||θ_MAP − θ*|| / ||θ*|| = {err_map:.3%} | "
          f"grad_norm={map_info['grad_norm']:.3e}")

    # ── 6. Laplace ────────────────────────────────────────────────────────
    print("\n[2/3] Laplace approximation at θ_MAP …")
    t0 = time.perf_counter()
    laplace = laplace_approximation(logp, theta_map, prior, pce, y_obs, sigma)
    t_lap = time.perf_counter() - t0
    print(f"   Laplace done in {t_lap:.2f}s | {laplace['notes']}")
    # GN error indicator
    gn_err = float(np.linalg.norm(laplace["H_exact"] - laplace["H_gn"]) /
                   np.linalg.norm(laplace["H_gn"]))
    print(f"   ||H_exact − H_gn||_F / ||H_gn||_F = {gn_err:.3e}")

    # ── 7. NUTS ───────────────────────────────────────────────────────────
    print("\n[3/3] NUTS via BlackJAX (window adaptation, 4 chains) …")
    t0 = time.perf_counter()
    nuts_out = run_nuts(
        logp, laplace,
        n_warmup=1000, n_samples=1000, n_chains=4, seed=seed,
        verbose=True,
    )
    t_nuts = time.perf_counter() - t0
    print(f"\n   NUTS done in {t_nuts:.1f}s | {nuts_out['notes']}")
    print(f"   max R-hat = {float(nuts_out['r_hat'].max()):.4f}")
    print(f"   min ESS   = {float(nuts_out['ess'].min()):.0f}")

    # ── 8. Posterior summary (mean ± std vs θ*) ──────────────────────────
    samples = nuts_out["samples"]                                # (4, 1000, K)
    flat = samples.reshape(-1, K)
    post_mean = flat.mean(axis=0)
    post_std  = flat.std(axis=0)
    print("\nPer-parameter posterior summary (θ_k = c_k):")
    print(f"   {'k':>3} {'true':>14} {'MAP':>14} {'post_mean':>14} "
          f"{'post_std':>14} {'|err|/std':>10}")
    for k in range(K):
        err = abs(post_mean[k] - theta_star[k])
        z = err / max(post_std[k], 1e-300)
        print(f"   {k:>3} {theta_star[k]:>14.5e} {theta_map_np[k]:>14.5e} "
              f"{post_mean[k]:>14.5e} {post_std[k]:>14.5e} {z:>10.2f}")

    # ── 9. Save artifact ──────────────────────────────────────────────────
    art_dir = ROOT / "Bayesian Inversion" / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    artifact_path = art_dir / f"phase10_run_{timestamp}.json"
    samples_path  = art_dir / f"phase10_run_{timestamp}_samples.npz"

    # Save heavy arrays separately as compressed NPZ
    np.savez_compressed(
        samples_path,
        samples=samples,
        initial_thetas=nuts_out["initial_thetas"],
        theta_star=theta_star,
        theta_map=theta_map_np,
        y_obs=y_obs,
        y_clean=y_clean,
        sigma=sigma,
        H_exact=laplace["H_exact"],
        H_gn=laplace["H_gn"],
        cov_exact=laplace["cov_exact"] if laplace["cov_exact"] is not None
                  else np.full((K, K), np.nan),
        cov_gn=laplace["cov_gn"],
        I_fisher=laplace["I_fisher"],
    )

    artifact = {
        "timestamp_iso":  time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        "K":              K,
        "m":              int(diag_op.n_obs),
        "seed":           seed,
        "sigma_median":   sigma_median,
        "theta_star":     theta_star.tolist(),
        "theta_map":      theta_map_np.tolist(),
        "y_obs":          y_obs.tolist(),
        "map_info": {
            "converged":   bool(map_info["converged"]),
            "n_iter":      int(map_info["n_iter"]),
            "grad_norm":   float(map_info["grad_norm"]),
            "final_value": float(map_info["final_value"]),
            "wall_time_s": float(t_map),
        },
        "laplace": {
            "spd_exact":     bool(laplace["spd_exact"]),
            "min_eig_exact": float(laplace["min_eig_exact"]),
            "min_eig_gn":    float(laplace["min_eig_gn"]),
            "h_exact_minus_h_gn_relfro": float(gn_err),
            "notes":         str(laplace["notes"]),
            "wall_time_s":   float(t_lap),
        },
        "nuts": {
            "n_warmup":      1000,
            "n_samples":     1000,
            "n_chains":      4,
            "max_r_hat":     float(nuts_out["r_hat"].max()),
            "min_ess":       float(nuts_out["ess"].min()),
            "ess":           nuts_out["ess"].tolist(),
            "r_hat":         nuts_out["r_hat"].tolist(),
            "n_divergences": nuts_out["n_divergences"].tolist(),
            "accept_rate":   nuts_out["accept_rate"].tolist(),
            "step_sizes":    nuts_out["step_sizes"].tolist(),
            "cov_source":    str(nuts_out["cov_source"]),
            "health_notes":  str(nuts_out["notes"]),
            "wall_time_s":   float(t_nuts),
        },
        "posterior_summary": {
            "mean":  post_mean.tolist(),
            "std":   post_std.tolist(),
            "abs_err_over_std": [float(abs(post_mean[k] - theta_star[k]) /
                                       max(post_std[k], 1e-300))
                                 for k in range(K)],
        },
        "samples_path":         str(samples_path),
        "pce_surrogate_path":   str(pce_path),
        "package_versions":     _package_versions(),
        "notes": (
            "Phase 10 run. PCE bridged to JAX via monomial extraction "
            "(coefs + exponents into JAX arrays; iterative power evaluation "
            "to avoid NaN at xi=0 in second derivatives).  jax.hessian "
            "produces the exact posterior Hessian; H_gn = J^T Σ^{-1} J + "
            "C0_inv is the Gauss-Newton baseline.  Chains initialised by "
            "drawing from N(θ_MAP, cov_exact) when SPD, else cov_gn."
        ),
    }
    with open(artifact_path, "w") as f:
        json.dump(artifact, f, indent=2)
    latest = art_dir / "latest.json"
    shutil.copy(str(artifact_path), str(latest))
    print(f"\nWrote artifact: {artifact_path}")
    print(f"Samples NPZ:    {samples_path}")
    print(f"latest.json:    {latest}")


if __name__ == "__main__":
    main()
