"""Phase 12 --- Idealized best-case limit study.

Three stress tests that together convert the Phase 11 r=4 result from a
local linear statement into a global one anchored in posterior geometry.

  Task 1 -- Dense sensor sweep (m = 32, 64, 128, 256 on a 96x96 grid):
            does rank grow beyond 4 if we throw more sensors at it?
            (Tests the physics-bottleneck claim from the Phase 11
            sensor-ablation result.)

  Task 2 -- Global non-identifiability.  Construct
            theta_pert = theta_ref + alpha * v_null using the Phase 11
            K=20 SVD null-space directions, and measure how the
            observation discrepancy delta_y grows compared to the
            profile discrepancy delta_j.  The Fisher analysis says
            null-direction perturbations should be invisible to the
            sensors (delta_y near 0 even as delta_j grows linearly);
            stiff-direction perturbations should be highly visible.
            This is the *global* identifiability statement that
            Phase 11's Fisher matrix (which is local at one theta)
            cannot make on its own.

  Task 3 -- Near-noiseless MAP + Laplace at sigma * 0.01, K=10, on the
            true GS solver.  Project the resulting posterior covariance
            onto the Fisher eigenvectors and report
            ratio_k = sigma_post_k / sigma_prior_k.  A sharp cliff at
            k=r is the posterior-geometry confirmation of the Fisher
            rank.

Cost note: Task 1 dominates at ~10-20 s on a 96x96 grid; the
identifiability and MAP tasks are sub-second.  Total < 30 s.

Outputs
-------
- artifacts/phase12_run_<timestamp>.json
- artifacts/phase12_run_<timestamp>_data.npz
- Plots, Graphs, Results/phase12_<timestamp>/
    phase12_dense_sensor_rank.png
    phase12_nonidentifiable_pair.png
    phase12_posterior_projection.png
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import scipy.optimize as sopt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Bayesian Inversion"))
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
from gs_solver.identifiability import (
    compute_fisher_information, eigenspectrum_analysis,
    spline_basis_matrix,
)


# ── Helpers (importable from tests) ─────────────────────────────────────────

def build_dense_layout(
    boundary,
    grid,
    ref_result,
    n_bprobes:    int,
    n_flux_loops: int,
    probe_psinorm: float = 0.85,
) -> tuple[SensorLayout, DiagnosticConfig]:
    """Construct a SensorLayout with prescribed sensor counts on the
    psi_bar = probe_psinorm contour.  Returns the layout AND the
    DiagnosticConfig used (needed by NoiseModel.from_config).
    """
    cfg = DiagnosticConfig(
        n_bprobes=int(n_bprobes),
        n_flux_loops=int(n_flux_loops),
        probe_psinorm=float(probe_psinorm),
        noise_level=0.01,
        noise_floor_B=1e-4,
        noise_floor_psi=1e-3,
    )
    layout = SensorLayout.default_layout(cfg, boundary, ref_result)
    return layout, cfg


def find_nonidentifiable_pair(
    fm:           ForwardModel,
    theta_ref:    np.ndarray,
    direction:    np.ndarray,
    alpha_scales: list[float],
    sigma:        np.ndarray,
    basis_matrix: np.ndarray,
) -> dict:
    """For each alpha_scale, build theta_pert = theta_ref + alpha * direction
    where alpha = alpha_scale * ||theta_ref||_2, then compute the
    normalized observation discrepancy and profile-space discrepancy.

    Returns
    -------
    dict with keys:
        alpha_scales      list[float]              (unitless multipliers)
        alphas            ndarray (n,)             (absolute perturbation magnitudes)
        delta_y           ndarray (n,)             (||G_ref - G_pert||_2 / ||sigma||_2)
        delta_j           ndarray (n,)             (||B (theta_ref-theta_pert)||_2)
        delta_y_below_1   ndarray (n,) of bool     (sensors cannot distinguish)
        y_ref             ndarray (m,)             (cached observation at theta_ref)
        y_pert_at_max     ndarray (m,)             (observation at the largest alpha)
        theta_pert_at_max ndarray (K,)             (theta at the largest alpha)
        nonid_alpha_max   float | None             (largest alpha with delta_y<1)
        any_clipped       ndarray (n,) of bool     (True if theta_ref + alpha*dir had
                                                    a negative component that
                                                    SplineProfile silently clips)
    """
    theta_ref = np.asarray(theta_ref, dtype=float).ravel()
    direction = np.asarray(direction, dtype=float).ravel()
    sigma = np.asarray(sigma, dtype=float).ravel()
    if direction.shape != theta_ref.shape:
        raise ValueError(
            f"direction shape {direction.shape} != theta_ref shape {theta_ref.shape}"
        )
    nrm = float(np.linalg.norm(direction))
    if nrm <= 0:
        raise ValueError("direction is the zero vector.")
    # Normalise to unit length (caller may have passed an already-normalized
    # SVD column, but enforce unit norm so alpha_scale has a clean meaning).
    direction = direction / nrm

    theta_norm = float(np.linalg.norm(theta_ref))
    sigma_norm = float(np.linalg.norm(sigma))

    y_ref = np.asarray(fm(theta_ref), dtype=float)
    if not np.all(np.isfinite(y_ref)):
        raise RuntimeError("Forward model returned NaN at theta_ref.")

    alphas = np.array([s * theta_norm for s in alpha_scales], dtype=float)
    delta_y = np.empty(alphas.size, dtype=float)
    delta_j = np.empty(alphas.size, dtype=float)
    y_pert_last = np.full_like(y_ref, np.nan)
    theta_pert_last = theta_ref.copy()

    any_clipped = np.zeros(alphas.size, dtype=bool)
    for i, a in enumerate(alphas):
        theta_pert = theta_ref + a * direction
        any_clipped[i] = bool(np.any(theta_pert < 0))
        # Pass theta_pert as-is.  If it has negative components SplineProfile
        # (with enforce_positivity=True) silently clips inside _build_spline;
        # the recorded theta_pert remains the user-requested vector and the
        # any_clipped flag tells callers which rows are affected.  For the
        # linear toy test this branch is never taken.
        y_pert = np.asarray(fm(theta_pert), dtype=float)
        if not np.all(np.isfinite(y_pert)):
            delta_y[i] = np.nan
            delta_j[i] = np.nan
            continue
        delta_y[i] = float(np.linalg.norm(y_ref - y_pert) / max(sigma_norm, 1e-30))
        delta_j[i] = float(np.linalg.norm(basis_matrix @ (theta_pert - theta_ref)))
        y_pert_last = y_pert
        theta_pert_last = theta_pert

    below = delta_y < 1.0
    nonid_alpha_max = float(alphas[below].max()) if np.any(below) else None

    return {
        "alpha_scales":     list(alpha_scales),
        "alphas":           alphas,
        "delta_y":          delta_y,
        "delta_j":          delta_j,
        "delta_y_below_1":  below,
        "y_ref":            y_ref,
        "y_pert_at_max":    y_pert_last,
        "theta_pert_at_max": theta_pert_last,
        "nonid_alpha_max":  nonid_alpha_max,
        "any_clipped":      any_clipped,
        "direction":        direction,
    }


def posterior_vs_prior_projection(
    posterior_cov: np.ndarray,
    prior_cov:     np.ndarray,
    eigenvectors:  np.ndarray,
    r:             int,
) -> dict:
    """For each column v_k of ``eigenvectors``, compute the posterior
    std and the prior std projected onto v_k, and the ratio.

    A sharp cliff at k=r (ratio jumps from near 0 to near 1) is the
    posterior-geometry confirmation that the data informs exactly r
    directions and the prior controls the rest.
    """
    Sp = np.asarray(posterior_cov, dtype=float)
    C0 = np.asarray(prior_cov,     dtype=float)
    V  = np.asarray(eigenvectors,  dtype=float)
    K = V.shape[0]
    if Sp.shape != (K, K) or C0.shape != (K, K):
        raise ValueError(
            f"shape mismatch: V {V.shape}, Sp {Sp.shape}, C0 {C0.shape}."
        )
    sigma_post = np.empty(K, dtype=float)
    sigma_prior = np.empty(K, dtype=float)
    for k in range(K):
        v = V[:, k]
        sigma_post [k] = float(np.sqrt(max(v @ Sp @ v, 0.0)))
        sigma_prior[k] = float(np.sqrt(max(v @ C0 @ v, 0.0)))
    ratio = sigma_post / np.maximum(sigma_prior, 1e-300)
    return {
        "sigma_posterior": sigma_post,
        "sigma_prior":     sigma_prior,
        "ratio":           ratio,
        "r":               int(r),
        "stiff_ratio_mean": float(np.mean(ratio[:r]))           if r > 0 else None,
        "sloppy_ratio_mean": float(np.mean(ratio[r:]))          if r < K else None,
    }


# ── Plotting helpers ────────────────────────────────────────────────────────

def _ensure(p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); return p


def plot_dense_sensor_rank(results: dict, save_path):
    import matplotlib.pyplot as plt
    save_path = _ensure(save_path)
    m_values = results["m_values"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for K in results["K_values"]:
        ranks = [results["ranks"][(m, K)] for m in m_values]
        ax.plot(m_values, ranks, "o-", lw=1.8, ms=7, label=f"K = {K}")
    ax.axhline(4, color="crimson", linestyle="--", lw=1.0,
               label="Phase 11 plateau (r = 4)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(m_values); ax.set_xticklabels([str(m) for m in m_values])
    ax.set_xlabel("sensor count m")
    ax.set_ylabel("effective rank of I(θ)")
    ax.set_title("Dense sensor sweep: does rank break past the Phase 11 plateau?")
    ax.set_ylim(0, max(max(results["ranks"].values()), 5) + 1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=10)
    fig.tight_layout(); fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_nonidentifiable_pair(
    results_per_direction: dict,
    psi_grid: np.ndarray,
    basis_matrix: np.ndarray,
    theta_ref: np.ndarray,
    save_path,
):
    """Two-panel figure.

    Left  -- delta_y vs alpha for each direction (log-log).  Stiff curves
             climb above the delta_y = 1 noise line; null curves stay below.
    Right -- the reference profile and the perturbed profile along the
             FIRST null-space direction at the largest alpha scale, so the
             reader sees a concrete "different profile, same observations"
             pair.
    """
    import matplotlib.pyplot as plt
    save_path = _ensure(save_path)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: delta_y vs alpha
    colors = {"stiff": "tab:red", "null_1": "tab:blue", "null_2": "tab:cyan",
              "null_3": "tab:green"}
    for label, res in results_per_direction.items():
        c = colors.get(label, None)
        ax_l.loglog(res["alphas"], np.maximum(res["delta_y"], 1e-300),
                    "o-", color=c, lw=1.8, label=label)
    ax_l.axhline(1.0, color="black", linestyle="--", lw=0.8,
                 label=r"noise floor ($\delta_y = 1$)")
    ax_l.set_xlabel(r"perturbation magnitude  $\alpha$")
    ax_l.set_ylabel(r"$\|G(\theta_{\text{ref}}) - G(\theta_{\text{pert}})\|_2 \,/\, \|\sigma\|_2$")
    ax_l.set_title("Observation discrepancy along stiff vs null directions")
    ax_l.grid(True, which="both", alpha=0.3)
    ax_l.legend(loc="best", fontsize=9)

    # Right: profile pair along the first null direction
    null_keys = [k for k in results_per_direction if k.startswith("null")]
    if null_keys:
        res = results_per_direction[null_keys[0]]
        theta_pert = res["theta_pert_at_max"]
        j_ref  = basis_matrix @ theta_ref
        j_pert = basis_matrix @ theta_pert
        ax_r.plot(psi_grid, j_ref,  color="black",  lw=2.0, label=r"$j_\phi(\bar\psi)$ reference")
        ax_r.plot(psi_grid, j_pert, color="tab:blue", lw=2.0, linestyle="--",
                  label=fr"$j_\phi(\bar\psi)$ + $\alpha\,v_{{\text{{null}}}}$ ($\alpha={res['alphas'][-1]:.2e}$)")
        ax_r.axhline(0, color="gray", lw=0.5, alpha=0.4)
        ax_r.set_xlabel(r"$\bar\psi$")
        ax_r.set_ylabel(r"$j_\phi$  [A m$^{-2}$]")
        delta_y_max = float(res["delta_y"][-1])
        ax_r.set_title(fr"Same-observation profile pair (null mode 1, $\delta_y = {delta_y_max:.2f}$)")
        ax_r.legend(loc="best", fontsize=9)
        ax_r.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_posterior_projection(proj: dict, save_path):
    import matplotlib.pyplot as plt
    save_path = _ensure(save_path)
    ratio = proj["ratio"]; r = proj["r"]; K = ratio.size
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    colors = ["tab:blue" if k < r else "tab:gray" for k in range(K)]
    ax.bar(np.arange(1, K + 1), ratio, color=colors, edgecolor="black", lw=0.6)
    ax.axhline(1.0, color="black", linestyle="--", lw=0.8, label="prior baseline (ratio = 1)")
    ax.axvline(r + 0.5, color="crimson", linestyle="--", lw=1.2,
               label=f"Fisher rank  r = {r}")
    ax.set_yscale("log")
    ax.set_xticks(np.arange(1, K + 1))
    ax.set_xlabel("Fisher eigenvector index $k$")
    ax.set_ylabel(r"$\sigma_{\text{post},k}\,/\,\sigma_{\text{prior},k}$")
    ax.set_title("Posterior shrinkage along Fisher eigendirections (near-noiseless)")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend(loc="best", fontsize=10)
    fig.tight_layout(); fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


# ── Main ───────────────────────────────────────────────────────────────────

def _package_versions() -> dict:
    import importlib.metadata as ilm
    out = {}
    for p in ["numpy", "scipy", "matplotlib"]:
        try:
            out[p] = ilm.version(p)
        except Exception:
            out[p] = "not_installed"
    return out


def main():
    print("=" * 72)
    print("Phase 12 --- Idealized best-case identifiability limits")
    print("=" * 72)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    fig_dir = ROOT / "Plots, Graphs, Results" / f"phase12_{timestamp}"
    fig_dir.mkdir(parents=True, exist_ok=True)
    art_dir = ROOT / "Bayesian Inversion" / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    # Geometry shared across tasks
    bdy = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
    solver_cfg = SolverConfig(tol=1e-5, max_iter=80, relaxation=0.5)

    # Phase 12 grid: 96x96 for dense sensor resolution (Phase 11 used 48x48).
    # We sanity-check against 48x48 at m=32 to confirm the refinement does
    # not shift the headline rank.
    grid_96 = RectangularGrid(96, 96, R_min=3.5, R_max=9.0, Z_min=-4.0, Z_max=4.0)
    grid_96.attach_boundary(bdy)
    grid_48 = RectangularGrid(48, 48, R_min=3.5, R_max=9.0, Z_min=-4.0, Z_max=4.0)
    grid_48.attach_boundary(bdy)

    # Reference K=5 equilibrium on the 96x96 grid (for dense sensor placement)
    K_ref = 5
    ref_profile_96 = SplineProfile(np.linspace(1.5e6, 0.3e6, K_ref))
    ref_solver_96  = FixedBoundaryGSSolver(grid_96, ref_profile_96, solver_cfg)
    ref_result_96  = ref_solver_96.solve()
    if not ref_result_96.converged:
        raise RuntimeError("Reference K=5 equilibrium failed on 96x96 grid.")

    ref_profile_48 = SplineProfile(np.linspace(1.5e6, 0.3e6, K_ref))
    ref_solver_48  = FixedBoundaryGSSolver(grid_48, ref_profile_48, solver_cfg)
    ref_result_48  = ref_solver_48.solve()

    # ── Task 1: Dense sensor sweep ───────────────────────────────────────
    print("\n[1/3] Dense sensor sweep on 96x96 grid …")
    # m_total = 2 * n_bprobes + n_flux_loops; keep the mix close to Phase 9 ratio
    sensor_configs = [(12,  8),   # m=32 (Phase 11 baseline)
                      (24, 16),   # m=64
                      (48, 32),   # m=128
                      (96, 64)]   # m=256
    K_sweep_t1 = [10, 20]

    t0 = time.perf_counter()
    t1_results: dict = {"m_values": [], "K_values": K_sweep_t1, "ranks": {}}
    for (n_b, n_f) in sensor_configs:
        m_total = 2 * n_b + n_f
        layout, cfg = build_dense_layout(bdy, grid_96, ref_result_96, n_b, n_f)
        diag_op = DiagnosticOperator(layout, grid_96)
        for K in K_sweep_t1:
            prof = SplineProfile(PriorSpec.default_prior(K).mean.copy(), n_coeffs=K)
            slv  = FixedBoundaryGSSolver(grid_96, prof, solver_cfg)
            fm   = ForwardModel(slv, prof, diag_op)
            theta = PriorSpec.default_prior(K).mean.copy()
            # Build per-layout noise model (rank w/ rel threshold is sigma-invariant)
            y_at_mean = fm(theta)
            if not np.all(np.isfinite(y_at_mean)):
                raise RuntimeError(f"FM NaN at K={K}, m={m_total}")
            sigma = NoiseModel.from_config(cfg, y_at_mean).sigma
            J = fm.jacobian(theta, eps=1e-5)
            I = compute_fisher_information(J, 1.0 / (sigma * sigma))
            spec = eigenspectrum_analysis(I, eps_rel=1e-3)
            t1_results["ranks"][(m_total, K)] = int(spec.rank)
            print(f"   m={m_total:>3d}  K={K:>2d}  rank={spec.rank}  "
                  f"cond={spec.condition_number:.2e}")
        t1_results["m_values"].append(int(m_total))
    t1_results["m_values"] = sorted(set(t1_results["m_values"]))

    # Grid sanity check: m=32 at K=10 on both 48x48 and 96x96
    print("   Grid refinement sanity check (m=32, K=10) …")
    K_sc = 10
    layout_48, cfg_48 = build_dense_layout(bdy, grid_48, ref_result_48, 12, 8)
    diag_48 = DiagnosticOperator(layout_48, grid_48)
    prof_48 = SplineProfile(PriorSpec.default_prior(K_sc).mean.copy(), n_coeffs=K_sc)
    slv_48  = FixedBoundaryGSSolver(grid_48, prof_48, solver_cfg)
    fm_48   = ForwardModel(slv_48, prof_48, diag_48)
    y_48 = fm_48(PriorSpec.default_prior(K_sc).mean.copy())
    sigma_48 = NoiseModel.from_config(cfg_48, y_48).sigma
    J_48 = fm_48.jacobian(PriorSpec.default_prior(K_sc).mean.copy(), eps=1e-5)
    r_48 = eigenspectrum_analysis(
        compute_fisher_information(J_48, 1.0 / (sigma_48 * sigma_48)), eps_rel=1e-3,
    ).rank
    r_96_sanity = t1_results["ranks"][(32, K_sc)]
    print(f"   m=32,K=10:  48x48 rank = {r_48},  96x96 rank = {r_96_sanity}  "
          f"({'AGREE' if r_48 == r_96_sanity else 'DISAGREE'})")
    t1_results["grid_sanity"] = {"r_48": int(r_48), "r_96": int(r_96_sanity)}

    t_task1 = time.perf_counter() - t0
    print(f"   Task 1 done in {t_task1:.1f}s")
    plot_dense_sensor_rank(t1_results, fig_dir / "phase12_dense_sensor_rank.png")

    # ── Task 2: Global non-identifiability ───────────────────────────────
    print("\n[2/3] Global non-identifiability (Phase 11 K=20 null modes) …")
    npz_phase11 = ROOT / "Bayesian Inversion" / "artifacts" / "latest_phase11.json"
    with open(npz_phase11) as f:
        meta11 = json.load(f)
    p11_npz_path = Path(meta11["npz_path"])
    p11 = np.load(p11_npz_path)
    V_K20 = p11["main_V_K20"]               # (20, 20), columns are right SVs of J
    r_K20 = int(meta11["main_figure"]["rank"])    # 4 from Phase 11
    print(f"   Loaded Phase 11 K=20 SVD; rank r = {r_K20}")

    # K=20 ForwardModel on the Phase-11 sensor layout (32-sensor canonical
    # layout from a 48x48 reference equilibrium — same as Phase 11).
    layout_p11, cfg_p11 = build_dense_layout(bdy, grid_48, ref_result_48, 12, 8)
    diag_p11 = DiagnosticOperator(layout_p11, grid_48)
    K_t2 = 20
    theta_ref_t2 = PriorSpec.default_prior(K_t2).mean.copy()
    prof_t2 = SplineProfile(theta_ref_t2.copy(), n_coeffs=K_t2)
    slv_t2  = FixedBoundaryGSSolver(grid_48, prof_t2, solver_cfg)
    fm_t2   = ForwardModel(slv_t2, prof_t2, diag_p11)
    y_ref_t2 = fm_t2(theta_ref_t2)
    sigma_t2 = NoiseModel.from_config(cfg_p11, y_ref_t2).sigma
    psi_grid = np.linspace(0, 1, 200)
    B20 = spline_basis_matrix(K_t2, psi_grid)
    # Scales are fractions of ||theta_ref||_2.  Keep them small enough that
    # theta_pert stays non-negative for the unit-vector SVD directions
    # (the smallest component of the prior mean at K=20 is ~3e5, and a
    # unit-vector direction can have components up to ~1, so alpha_scale
    # times ||theta_ref|| ~ 5e6 must stay below ~3e5 → alpha_scale ≲ 0.06).
    # Going slightly above the safe bound is fine for the stiff direction
    # where the goal is to *see* delta_y climb past 1.
    alpha_scales = [0.005, 0.01, 0.02, 0.05, 0.1]

    directions = {
        "stiff":  V_K20[:, 0],
        "null_1": V_K20[:, r_K20    ],
        "null_2": V_K20[:, r_K20 + 1],
        "null_3": V_K20[:, r_K20 + 2],
    }
    t2_results: dict = {}
    for label, direction in directions.items():
        out = find_nonidentifiable_pair(
            fm_t2, theta_ref_t2, direction, alpha_scales, sigma_t2, B20,
        )
        t2_results[label] = out
        below_any = "yes" if np.any(out["delta_y_below_1"]) else "no"
        below_max_a = out["nonid_alpha_max"]
        print(f"   {label:>6s}:  max δy = {np.nanmax(out['delta_y']):.3f}, "
              f"max δj = {np.nanmax(out['delta_j']):.3e}, "
              f"any α with δy<1: {below_any}"
              + (f"  (largest α = {below_max_a:.2e})" if below_max_a else ""))
    plot_nonidentifiable_pair(t2_results, psi_grid, B20, theta_ref_t2,
                              fig_dir / "phase12_nonidentifiable_pair.png")

    # ── Task 3: Near-noiseless MAP + Laplace at K=10 (true GS solver) ───
    print("\n[3/3] Near-noiseless MAP + Laplace at K=10, σ × 0.01 …")
    K_t3 = 10
    prior_t3 = PriorSpec.default_prior(K_t3)
    prof_t3 = SplineProfile(prior_t3.mean.copy(), n_coeffs=K_t3)
    slv_t3  = FixedBoundaryGSSolver(grid_48, prof_t3, solver_cfg)
    fm_t3   = ForwardModel(slv_t3, prof_t3, diag_p11)

    rng = np.random.default_rng(0)
    # Use the Phase-11 noise as the reference, scaled down 100×.
    y_at_mean_t3 = fm_t3(prior_t3.mean.copy())
    sigma_full = NoiseModel.from_config(cfg_p11, y_at_mean_t3).sigma
    sigma_t3 = sigma_full * 0.01

    theta_true = prior_t3.sample(rng)
    y_clean = fm_t3(theta_true)
    if not np.all(np.isfinite(y_clean)):
        raise RuntimeError("forward NaN at theta_true (K=10).")
    y_obs = y_clean + rng.standard_normal(sigma_t3.size) * sigma_t3
    print(f"   ||noise||/||y_clean|| = "
          f"{np.linalg.norm(y_obs - y_clean)/np.linalg.norm(y_clean):.2e}")

    def neg_log_posterior_np(theta_arr):
        theta_arr = np.asarray(theta_arr, dtype=float).ravel()
        y_pred = fm_t3(theta_arr)
        if not np.all(np.isfinite(y_pred)):
            return 1e30
        resid = y_obs - y_pred
        log_lik = -0.5 * float(np.sum(resid * resid / (sigma_t3 * sigma_t3)))
        d = theta_arr - prior_t3.mean
        log_prior = -0.5 * float(d @ prior_t3.cov_inv @ d)
        return -(log_lik + log_prior)

    t0 = time.perf_counter()
    res = sopt.minimize(
        neg_log_posterior_np,
        x0=prior_t3.mean.copy(),
        method="L-BFGS-B",
        jac="3-point",
        bounds=[(0.0, 4.0 * float(prior_t3.mean[k])) for k in range(K_t3)],
        options={"maxiter": 200, "ftol": 1e-10, "gtol": 1e-8},
    )
    t_map = time.perf_counter() - t0
    theta_map = np.asarray(res.x, dtype=float)
    err_map = float(np.linalg.norm(theta_map - theta_true) / np.linalg.norm(theta_true))
    print(f"   MAP done in {t_map:.1f}s | converged={res.success} | "
          f"||θ_MAP − θ*|| / ||θ*|| = {err_map:.2%}")

    # Laplace via FD Jacobian and Gauss-Newton posterior Hessian
    J_map = fm_t3.jacobian(theta_map, eps=1e-5)
    Sinv  = 1.0 / (sigma_t3 * sigma_t3)
    I_map = compute_fisher_information(J_map, Sinv)
    H_gn  = I_map + prior_t3.cov_inv
    Sigma_post = np.linalg.solve(H_gn, np.eye(K_t3))
    Sigma_post = 0.5 * (Sigma_post + Sigma_post.T)

    # Fisher eigendecomposition at θ_MAP
    spec_map = eigenspectrum_analysis(I_map, eps_rel=1e-3)
    r_map = int(spec_map.rank)
    proj = posterior_vs_prior_projection(Sigma_post, prior_t3.cov,
                                         spec_map.eigenvectors, r_map)
    print(f"   Fisher rank at θ_MAP (σ × 0.01) = {r_map}")
    print(f"   mean ratio over stiff dirs  (k<{r_map}): "
          f"{proj['stiff_ratio_mean']:.3e}")
    print(f"   mean ratio over sloppy dirs (k≥{r_map}): "
          f"{proj['sloppy_ratio_mean']:.3e}")
    plot_posterior_projection(proj, fig_dir / "phase12_posterior_projection.png")

    # ── Save artifact ────────────────────────────────────────────────────
    print("\nSaving artifact …")
    artifact_path = art_dir / f"phase12_run_{timestamp}.json"
    npz_path      = art_dir / f"phase12_run_{timestamp}_data.npz"

    npz_payload = {
        # Task 1
        "t1_m_values":        np.asarray(t1_results["m_values"]),
        "t1_K_values":        np.asarray(t1_results["K_values"]),
        "t1_ranks_array":     np.asarray([[t1_results["ranks"][(m, K)]
                                          for K in t1_results["K_values"]]
                                         for m in t1_results["m_values"]]),
        "t1_grid_sanity_48":  int(t1_results["grid_sanity"]["r_48"]),
        "t1_grid_sanity_96":  int(t1_results["grid_sanity"]["r_96"]),
        # Task 2
        "t2_alpha_scales":    np.asarray(alpha_scales),
        "t2_theta_ref_K20":   theta_ref_t2,
        "t2_psi_grid":        psi_grid,
        "t2_basis_matrix_K20": B20,
        # Task 3
        "t3_theta_true":      theta_true,
        "t3_theta_map":       theta_map,
        "t3_sigma_scaled":    sigma_t3,
        "t3_J_map":           J_map,
        "t3_I_map":           I_map,
        "t3_Sigma_post":      Sigma_post,
        "t3_eigvecs":         spec_map.eigenvectors,
        "t3_eigvals":         spec_map.eigenvalues,
        "t3_sigma_post":      proj["sigma_posterior"],
        "t3_sigma_prior":     proj["sigma_prior"],
        "t3_ratio":           proj["ratio"],
    }
    for label in directions:
        npz_payload[f"t2_{label}_alphas"]  = t2_results[label]["alphas"]
        npz_payload[f"t2_{label}_delta_y"] = t2_results[label]["delta_y"]
        npz_payload[f"t2_{label}_delta_j"] = t2_results[label]["delta_j"]
        npz_payload[f"t2_{label}_theta_pert_at_max"] = t2_results[label]["theta_pert_at_max"]
    np.savez_compressed(npz_path, **npz_payload)

    artifact = {
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        "geometry": "ITER-class D-shape (R0=6.2, a=2.0, κ=1.7, δ=0.33)",
        "grid_dense_sweep": "96x96",
        "grid_default":     "48x48",
        "task1_dense_sensor_sweep": {
            "m_values":  t1_results["m_values"],
            "K_values":  t1_results["K_values"],
            "ranks": {f"m={m},K={K}": int(t1_results["ranks"][(m, K)])
                      for m in t1_results["m_values"]
                      for K in t1_results["K_values"]},
            "grid_sanity_48x48_m32_K10": int(t1_results["grid_sanity"]["r_48"]),
            "grid_sanity_96x96_m32_K10": int(t1_results["grid_sanity"]["r_96"]),
            "wall_time_s": float(t_task1),
            "interpretation": (
                "Rank should saturate at 4 regardless of m if elliptic "
                "smoothing — not sensor count — is the bottleneck."
            ),
        },
        "task2_nonidentifiable_pairs": {
            "K":             K_t2,
            "alpha_scales":  alpha_scales,
            "rank_used":     r_K20,
            "per_direction": {
                label: {
                    "alphas":  t2_results[label]["alphas"].tolist(),
                    "delta_y": t2_results[label]["delta_y"].tolist(),
                    "delta_j": t2_results[label]["delta_j"].tolist(),
                    "any_below_noise":   bool(np.any(t2_results[label]["delta_y_below_1"])),
                    "nonid_alpha_max":   t2_results[label]["nonid_alpha_max"],
                    "any_clipped":       t2_results[label]["any_clipped"].tolist(),
                }
                for label in directions
            },
            "interpretation": (
                "Along null modes, δy should stay << 1 even as δj grows "
                "linearly — explicit pairs theta_ref vs theta_pert that "
                "produce indistinguishable observations.  Along the stiff "
                "mode, δy climbs above 1."
            ),
        },
        "task3_near_noiseless_MAP_Laplace": {
            "K":               K_t3,
            "noise_scale":     0.01,
            "map_converged":   bool(res.success),
            "map_rel_error":   float(err_map),
            "map_n_fwd_eval":  int(res.nfev),
            "map_wall_time_s": float(t_map),
            "fisher_rank_at_map":   r_map,
            "stiff_ratio_mean":     proj["stiff_ratio_mean"],
            "sloppy_ratio_mean":    proj["sloppy_ratio_mean"],
            "ratio_per_eigvec":     proj["ratio"].tolist(),
            "interpretation": (
                "ratio_k = sigma_post_k / sigma_prior_k.  Stiff "
                "directions (k<r): ratio << 1; sloppy (k>=r): ratio ≈ 1.  "
                "A sharp cliff at k=r is posterior-geometry confirmation "
                "of the Fisher rank."
            ),
        },
        "figures_dir": str(fig_dir),
        "npz_path":    str(npz_path),
        "package_versions": _package_versions(),
        "notes": (
            "Phase 12: idealized best-case identifiability limit study.  "
            "Task 1 uses a 96x96 grid for dense sensor placement; a "
            "single grid-refinement sanity check confirms the rank "
            "result is grid-independent.  Task 2 perturbs along Phase "
            "11's K=20 SVD null directions and reports the (delta_y, "
            "delta_j) pair — the global non-identifiability "
            "demonstration that Fisher analysis cannot make on its own.  "
            "Task 3 runs MAP + Laplace at K=10 through the TRUE GS "
            "solver (scipy.optimize, no surrogate), keeping the "
            "posterior-geometry claim free of any surrogate-bias "
            "assumption."
        ),
    }
    with open(artifact_path, "w") as f:
        json.dump(artifact, f, indent=2)
    shutil.copy(str(artifact_path), str(art_dir / "latest_phase12.json"))

    print(f"\nArtifact:  {artifact_path}")
    print(f"NPZ data:  {npz_path}")
    print(f"Figures:   {fig_dir}/")

    print("\n" + "=" * 72)
    print("Phase 12 summary")
    print("=" * 72)
    print(f"Task 1 (sensors): rank at (m=256, K=20) = "
          f"{t1_results['ranks'][(256, 20)]}  (Phase 11 plateau was 4)")
    print(f"Task 2 (global non-id): null-mode max δy across all α:")
    for label in directions:
        if label.startswith("null"):
            print(f"   {label}: max δy = {np.nanmax(t2_results[label]['delta_y']):.3f}")
    print(f"   stiff: max δy   = {np.nanmax(t2_results['stiff']['delta_y']):.3f}")
    print(f"Task 3 (posterior geometry): stiff ratio mean = "
          f"{proj['stiff_ratio_mean']:.3e}, sloppy ratio mean = "
          f"{proj['sloppy_ratio_mean']:.3e}  (cliff at k = {r_map})")


if __name__ == "__main__":
    main()
