"""Phase 11 end-to-end: identifiability analysis on the GS forward map.

What this driver produces (the central thesis result)
------------------------------------------------------
- rank(I(θ)) at K ∈ {5, 6, 8, 10, 20} via FD Jacobians.
- The right singular vectors of J at K=20, plotted as profile shapes
  j_φ(ψ̄): the *identifiable* profile modes and the *null-space* modes.
- Cross-basis Rothenberg check at K=6: SplineProfile vs PolynomialProfile.
  Ranks must agree if rank(I) is a physics property, not a basis artifact.
- Sobol indices at K=5 from the Phase-9 PCE surrogate (analytic).
- Noise sweep: rank(I(θ)) vs σ-scale at K=10.
- Sensor ablation: rank(I(θ)) for several sensor subsets at K=10.

Geometry & sensors are FROZEN to the Phase 9 / 10 layout (ITER-like
D-shape, 48×48 grid, 12 B-probes ×2 components + 8 flux loops = 32
sensors).  The surrogate's σ_median (≈ 7e-3) is the noise reference.

Outputs
-------
- artifacts/phase11_run_<timestamp>.json — headline numbers
- artifacts/phase11_run_<timestamp>_data.npz — Jacobians, eigvals, V's
- artifacts/latest_phase11.json — symlink-by-copy of the run's JSON
- Plots, Graphs, Results/phase11_<timestamp>/*.png — all figures
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Bayesian Inversion"))
sys.path.insert(0, str(ROOT / "Forward Surrogate"))
sys.path.insert(0, str(ROOT / "Grad-Shafranov Solver"))

from gs_solver.geometry      import DShapeBoundary
from gs_solver.grids         import RectangularGrid
from gs_solver.config        import DiagnosticConfig, SolverConfig
from gs_solver.profiles      import SplineProfile, PolynomialProfile
from gs_solver.solver        import FixedBoundaryGSSolver
from gs_solver.diagnostics   import SensorLayout, DiagnosticOperator, NoiseModel
from gs_solver.dataset       import PriorSpec
from gs_solver.forward_model import ForwardModel
from gs_solver.identifiability import (
    compute_fisher_information,
    eigenspectrum_analysis,
    svd_profile_modes,
    rank_saturation_sweep,
    cross_basis_rank_check,
    noise_sweep,
    sensor_ablation_sweep,
    sobol_indices,
    plot_profile_modes,
    plot_rank_vs_K,
    plot_sobol,
    plot_noise_sweep,
    plot_sensor_ablation,
)


# ── small helpers ───────────────────────────────────────────────────────────

def _polynomial_match_to_spline(spline_theta: np.ndarray, K_poly: int) -> np.ndarray:
    """Find PolynomialProfile coefficients whose j_φ(ψ̄) shape closely
    matches the (linearised) SplineProfile evaluation, by least-squares
    fit on a 200-point ψ̄ grid.

    Doesn't have to be perfect — Rothenberg invariance only requires
    that both bases represent essentially the same profile family at
    the same parameter dimension, so the rank should agree if and only
    if the truncation classes of the two bases coincide.
    """
    K = int(K_poly)
    psi = np.linspace(0.0, 1.0, 200)
    # Evaluate the spline profile (linear, no positivity clip) on psi
    spl = SplineProfile(np.asarray(spline_theta, dtype=float),
                        n_coeffs=spline_theta.size,
                        enforce_positivity=False)
    j_target = spl.jphi(psi)
    # Build PolynomialProfile basis matrix at the same psi
    B = np.empty((psi.size, K), dtype=float)
    for k in range(K):
        B[:, k] = (1.0 - psi) * (psi ** k)
    # Solve least-squares B θ ≈ j_target
    coeffs, *_ = np.linalg.lstsq(B, j_target, rcond=None)
    return coeffs


def _package_versions() -> dict:
    import importlib.metadata as ilm
    pkgs = ["numpy", "scipy", "chaospy", "jax", "matplotlib"]
    out = {}
    for p in pkgs:
        try:
            out[p] = ilm.version(p)
        except Exception:
            out[p] = "not_installed"
    return out


# ── main ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 72)
    print("Phase 11 — Identifiability analysis (Fisher rank + SVD profile modes)")
    print("=" * 72)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    fig_dir = ROOT / "Plots, Graphs, Results" / f"phase11_{timestamp}"
    fig_dir.mkdir(parents=True, exist_ok=True)
    art_dir = ROOT / "Bayesian Inversion" / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Build shared geometry + grid + reference equilibrium ───────────
    bdy  = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
    grid = RectangularGrid(48, 48, R_min=3.5, R_max=9.0, Z_min=-4.0, Z_max=4.0)
    grid.attach_boundary(bdy)
    solver_cfg = SolverConfig(tol=1e-5, max_iter=80, relaxation=0.5)

    # Reference (K=5) solve to fix the sensor positions on the ψ̄=0.85 surface
    # so every K in the sweep gets the SAME sensor layout (apples-to-apples).
    K_ref = 5
    ref_profile = SplineProfile(np.linspace(1.5e6, 0.3e6, K_ref))
    ref_solver  = FixedBoundaryGSSolver(grid, ref_profile, solver_cfg)
    ref_result  = ref_solver.solve()
    if not ref_result.converged:
        raise RuntimeError("Reference K=5 equilibrium failed to converge.")

    diag_cfg = DiagnosticConfig(
        n_bprobes=12, n_flux_loops=8, probe_psinorm=0.85,
        noise_level=0.01, noise_floor_B=1e-4, noise_floor_psi=1e-3,
    )
    layout  = SensorLayout.default_layout(diag_cfg, bdy, ref_result)
    diag_op = DiagnosticOperator(layout, grid)
    n_obs   = diag_op.n_obs

    # Representative noise model — built from the reference equilibrium.
    # σ_i scales with |y_clean_i|; this fixes σ_median once across the sweep
    # so the noise levels reported in the artifact mean the same thing at
    # every K.
    y_ref = diag_op.observe(ref_result)
    noise_model = NoiseModel.from_config(diag_cfg, y_ref)
    sigma_ref = np.asarray(noise_model.sigma).copy()
    sigma_median = float(np.median(sigma_ref))
    print(f"Sensors: m = {n_obs} ({2*diag_cfg.n_bprobes} B + "
          f"{diag_cfg.n_flux_loops} flux), σ_median = {sigma_median:.3e}")

    # ── 2. Build per-K ForwardModel factory ──────────────────────────────
    K_values = [5, 6, 8, 10, 20]

    def build_fm(K: int) -> ForwardModel:
        prof = SplineProfile(PriorSpec.default_prior(K).mean.copy(), n_coeffs=K)
        slv  = FixedBoundaryGSSolver(grid, prof, solver_cfg)
        return ForwardModel(slv, prof, diag_op)

    def theta_at_K(K: int) -> np.ndarray:
        return PriorSpec.default_prior(K).mean.copy()

    def sigma_at_K(K: int) -> np.ndarray:
        # Sensor layout is K-independent → σ is K-independent
        return sigma_ref.copy()

    # ── 3. Rank-saturation sweep ─────────────────────────────────────────
    print("\n[1/6] Rank saturation sweep across K ∈ {5, 6, 8, 10, 20} …")
    t0 = time.perf_counter()
    sweep = rank_saturation_sweep(
        build_fm, theta_at_K, sigma_at_K,
        K_values=K_values, eps_rel=1e-3, eps_jac=1e-5, verbose=True,
    )
    t_sweep = time.perf_counter() - t0
    print(f"   Sweep done in {t_sweep:.1f}s")

    # ── 4. SVD profile modes at K=20 (main thesis figure) ────────────────
    print("\n[2/6] SVD profile modes at K=20 (main thesis figure) …")
    K_main = 20
    J20 = sweep["jacobians"][K_main]
    psi_grid = np.linspace(0, 1, 200)
    rank_main = sweep["ranks"][K_main]
    modes = svd_profile_modes(J20, psi_grid, r=rank_main, basis="spline")
    main_fig = fig_dir / "phase11_main_profile_modes.png"
    plot_profile_modes(modes, main_fig, n_null_show=2,
                       title_suffix=f"K={K_main}, m={n_obs}")
    print(f"   Wrote main figure: {main_fig.name}  (r = {rank_main})")

    # ── 5. Rank vs K plot ────────────────────────────────────────────────
    rank_fig = fig_dir / "phase11_rank_vs_K.png"
    plot_rank_vs_K(sweep, rank_fig)
    print(f"   Wrote rank-vs-K figure: {rank_fig.name}")

    # ── 6. Cross-basis check at K=6 (Spline vs Polynomial) ───────────────
    print("\n[3/6] Cross-basis rank check at K=6 (Spline vs Polynomial) …")
    K_cb = 6
    # Spline ForwardModel at K=6 — already built in the sweep, but build a
    # fresh instance for symmetry with PolynomialProfile.
    spl_prof = SplineProfile(PriorSpec.default_prior(K_cb).mean.copy(), n_coeffs=K_cb)
    spl_solver = FixedBoundaryGSSolver(grid, spl_prof, solver_cfg)
    fm_spl = ForwardModel(spl_solver, spl_prof, diag_op)
    theta_spl = PriorSpec.default_prior(K_cb).mean.copy()

    theta_poly = _polynomial_match_to_spline(theta_spl, K_cb)
    poly_prof = PolynomialProfile(theta_poly)
    poly_solver = FixedBoundaryGSSolver(grid, poly_prof, solver_cfg)
    fm_poly = ForwardModel(poly_solver, poly_prof, diag_op)

    cb = cross_basis_rank_check(
        fm_basis_a=fm_spl,  theta_a=theta_spl,  label_a="spline",
        fm_basis_b=fm_poly, theta_b=theta_poly, label_b="polynomial",
        sigma=sigma_ref, eps_rel=1e-3, eps_jac=1e-5,
    )
    print(f"   spline    rank = {cb['spline']['rank']}, "
          f"cond = {cb['spline']['condition_number']:.3e}")
    print(f"   polynomial rank = {cb['polynomial']['rank']}, "
          f"cond = {cb['polynomial']['condition_number']:.3e}")
    print(f"   ranks_agree = {cb['ranks_agree']}")

    # ── 7. Sobol indices from Phase-9 PCE surrogate (K=5, analytic) ──────
    print("\n[4/6] Sobol indices from Phase-9 PCE (K=5, analytic) …")
    pce_path = ROOT / "Forward Surrogate" / "artifacts" / "pce"
    sobol = None
    if pce_path.exists():
        try:
            from forward_surrogate.pce import PCESurrogate
            pce = PCESurrogate.load(str(pce_path))
            sobol = sobol_indices(pce)
            print(f"   method = {sobol['method']}")
            print(f"   S1 = {np.array2string(sobol['S1'], precision=3)}")
            print(f"   ST = {np.array2string(sobol['ST'], precision=3)}")
            sobol_fig = fig_dir / "phase11_sobol.png"
            plot_sobol(sobol, sobol_fig)
        except Exception as e:
            print(f"   PCE Sobol failed ({type(e).__name__}: {e}) — skipping.")
            sobol = None
    else:
        print(f"   PCE artifact not found at {pce_path} — skipping Sobol.")

    # ── 8. Noise sweep (uses K=10 Jacobian) ─────────────────────────────
    print("\n[5/6] Noise sweep at K=10 (σ scaling) …")
    K_ns = 10
    J_ns = sweep["jacobians"][K_ns]
    C0_inv_ns = PriorSpec.default_prior(K_ns).cov_inv
    sigma_scales = [0.01, 0.1, 1.0, 10.0, 100.0]
    ns = noise_sweep(
        J_ns, sigma_ref, sigma_scales=sigma_scales,
        prior_precision=C0_inv_ns, eps_rel=1e-3,
    )
    for s in sigma_scales:
        eff = ns["effective_ranks"][s]; inf = ns["informed_ranks"].get(s)
        print(f"   σ × {s:>6.2f}:  effective_rank = {eff}, informed_rank = {inf}")
    noise_fig = fig_dir / "phase11_noise_sweep.png"
    plot_noise_sweep(ns, noise_fig)

    # ── 9. Sensor ablation (uses K=10 Jacobian) ─────────────────────────
    print("\n[6/6] Sensor ablation at K=10 …")
    n_B = 2 * diag_cfg.n_bprobes
    n_f = diag_cfg.n_flux_loops
    subsets = {
        "all":           list(range(n_obs)),
        "B-probes only": list(range(0, n_B)),
        "flux only":     list(range(n_B, n_obs)),
        "half B-probes": list(range(0, n_B, 2)),
        "4 flux loops":  list(range(n_B, n_obs, max(n_f // 4, 1))),
    }
    abl = sensor_ablation_sweep(J_ns, sigma_ref, subsets, eps_rel=1e-3)
    for label in abl["labels"]:
        print(f"   {label:>15s}: m = {abl['sensor_counts'][label]:>3d}, "
              f"rank = {abl['ranks'][label]}")
    abl_fig = fig_dir / "phase11_sensor_ablation.png"
    plot_sensor_ablation(abl, abl_fig)

    # ── 10. Save artifact ───────────────────────────────────────────────
    print("\nSaving artifact …")
    artifact_path = art_dir / f"phase11_run_{timestamp}.json"
    npz_path      = art_dir / f"phase11_run_{timestamp}_data.npz"

    # NPZ — heavy arrays
    npz_payload = {
        "psi_grid":              psi_grid,
        "K_values":              np.asarray(K_values),
        "ranks":                 np.asarray([sweep["ranks"][K] for K in K_values]),
        "sigma_ref":             sigma_ref,
        "main_J_K20":            J20,
        "main_V_K20":            modes.V,
        "main_singular_values":  modes.singular_values,
        "main_profile_modes":    modes.profile_modes,
        "main_basis_matrix":     modes.basis_matrix,
        "noise_sweep_eigvals":   np.array([ns["eigenvalues"][s] for s in sigma_scales]),
        "noise_sweep_scales":    np.asarray(sigma_scales),
        "cb_spline_eigvals":     cb["spline"]["eigenvalues"],
        "cb_polynomial_eigvals": cb["polynomial"]["eigenvalues"],
    }
    if sobol is not None:
        npz_payload["sobol_S1"] = sobol["S1"]
        npz_payload["sobol_ST"] = sobol["ST"]
    for K in K_values:
        npz_payload[f"J_K{K}"]       = sweep["jacobians"][K]
        npz_payload[f"eigvals_K{K}"] = sweep["eigenvalues"][K]
        npz_payload[f"theta_K{K}"]   = sweep["thetas"][K]
    np.savez_compressed(npz_path, **npz_payload)

    artifact = {
        "timestamp_iso":   time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        "K_values":        K_values,
        "m":               n_obs,
        "sigma_median":    sigma_median,
        "eps_rel":         1e-3,
        "rank_saturation": {
            "ranks":             {str(K): int(sweep["ranks"][K]) for K in K_values},
            "condition_numbers": {str(K): float(sweep["condition_numbers"][K])
                                  for K in K_values},
            "plateau_rank_at_K20": int(sweep["ranks"][20]),
            "wall_time_s":       float(t_sweep),
        },
        "main_figure": {
            "K":                K_main,
            "rank":             int(rank_main),
            "top_eigenvalues":  modes.singular_values[:min(modes.singular_values.size,10)].tolist(),
        },
        "cross_basis_check": {
            "K":              K_cb,
            "spline_rank":    int(cb["spline"]["rank"]),
            "polynomial_rank": int(cb["polynomial"]["rank"]),
            "ranks_agree":    bool(cb["ranks_agree"]),
            "spline_cond":    float(cb["spline"]["condition_number"]),
            "polynomial_cond": float(cb["polynomial"]["condition_number"]),
        },
        "sobol": (
            {
                "method": sobol["method"],
                "S1":     sobol["S1"].tolist(),
                "ST":     sobol["ST"].tolist(),
            } if sobol is not None else None
        ),
        "noise_sweep": {
            "K":               K_ns,
            "sigma_scales":    sigma_scales,
            "effective_ranks": [int(ns["effective_ranks"][s]) for s in sigma_scales],
            "informed_ranks":  [int(ns["informed_ranks"].get(s, -1))
                                for s in sigma_scales],
        },
        "sensor_ablation": {
            "K":             K_ns,
            "subsets":       abl["labels"],
            "sensor_counts": [int(abl["sensor_counts"][l]) for l in abl["labels"]],
            "ranks":         [int(abl["ranks"][l])         for l in abl["labels"]],
        },
        "figures_dir":     str(fig_dir),
        "npz_path":        str(npz_path),
        "package_versions": _package_versions(),
        "notes": (
            "Phase 11: identifiability analysis at the prior mean for each K. "
            "FD Jacobians via ForwardModel.jacobian (no surrogate approximation "
            "in the headline rank result). Sensor layout frozen to the K_ref=5 "
            "reference equilibrium so the comparison is apples-to-apples across "
            "K. Cross-basis test uses SplineProfile and PolynomialProfile at "
            "matched j_phi(psibar) shapes."
        ),
    }
    with open(artifact_path, "w") as f:
        json.dump(artifact, f, indent=2)
    latest = art_dir / "latest_phase11.json"
    shutil.copy(str(artifact_path), str(latest))

    print(f"\nArtifact:  {artifact_path}")
    print(f"NPZ data:  {npz_path}")
    print(f"latest:    {latest}")
    print(f"Figures:   {fig_dir}/")
    print("\n" + "=" * 72)
    print("Phase 11 headline result")
    print("=" * 72)
    print(f"rank(I(θ)) vs K:")
    for K in K_values:
        marker = "  ← plateau" if K >= 10 and sweep["ranks"][K] == sweep["ranks"][K_main] else ""
        print(f"   K = {K:>3d}  →  rank = {sweep['ranks'][K]:>3d}{marker}")
    print(f"\nPhysically identifiable profile degrees of freedom: "
          f"r = {sweep['ranks'][K_main]}")
    print(f"Cross-basis (K={K_cb}) ranks agree: {cb['ranks_agree']}")


if __name__ == "__main__":
    main()
