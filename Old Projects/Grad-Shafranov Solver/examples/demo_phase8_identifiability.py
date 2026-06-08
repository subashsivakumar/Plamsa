"""
demo_phase8_identifiability.py — End-to-end identifiability analysis demo.

Runs the full Phase 5-8 pipeline on one ITER-like equilibrium and produces
the figures that drive the thesis's central identifiability finding:

    Setup
        SplineProfile θ ∈ ℝ⁵
        128×128 D-shape grid, 12 B-probes + 8 flux loops (32 obs)
        1% relative noise + absolute floors

    Forward operator
        G(θ) → y ∈ ℝ³² (clean and noisy)

    Local sensitivity / identifiability at θ_MAP-like
        J(θ)               ∈ ℝ^(32×5)   central-difference Jacobian
        I(θ) = JᵀΣ⁻¹J      ∈ ℝ^(5×5)   expected Fisher information
        H_GN = I + C₀⁻¹    ∈ ℝ^(5×5)   Gauss-Newton posterior Hessian
        Σ_post = H_GN⁻¹                Laplace covariance estimate

    Six-panel figure (saved to Plots, Graphs, Results/):
        (a) Equilibrium ψ with the 32 sensors overlaid
        (b) Jacobian heatmap with B/flux row groupings
        (c) Fisher matrix heatmap (symmetric)
        (d) Fisher eigenspectrum, log-scale — *the headline plot*
        (e) Fisher eigenvectors, columns sorted from stiffest to sloppiest
            — which θ combinations are well-identified vs invisible
        (f) Per-coordinate posterior shrinkage: prior σ vs Laplace σ

Run from the gs_solver/ project root:
    python examples/demo_phase8_identifiability.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import time
import numpy as np
import matplotlib.pyplot as plt

from gs_solver import (
    DShapeBoundary,
    RectangularGrid,
    SplineProfile,
    FixedBoundaryGSSolver,
    SensorLayout, NoiseModel, DiagnosticOperator,
    PriorSpec,
    ForwardModel,
)
from gs_solver.config import DiagnosticConfig, SolverConfig


# ── Setup ────────────────────────────────────────────────────────────────────

DSHAPE = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
NR, NZ = 128, 128
R_MIN, R_MAX = 3.2, 9.2
Z_MIN, Z_MAX = -5.1, 5.1

DIAG_CFG = DiagnosticConfig(
    n_bprobes=12, n_flux_loops=8,
    probe_psinorm=0.90,
    noise_level=0.01,
    noise_floor_B=1e-4,    # 0.1 mT
    noise_floor_psi=1e-3,  # 1 mWb/rad
)

SOLVER_CFG = SolverConfig(tol=1e-7, max_iter=100, relaxation=0.5)

# Anchor θ for the local identifiability analysis — interpret as "the truth"
# or as a typical posterior draw; the Fisher analysis is local at this θ.
THETA_TRUE = np.array([1.5e6, 1.2e6, 9e5, 6e5, 3e5])


# ── Build the pipeline ──────────────────────────────────────────────────────

def build():
    grid = RectangularGrid(NR, NZ, R_MIN, R_MAX, Z_MIN, Z_MAX)
    grid.attach_boundary(DSHAPE)

    profile = SplineProfile(THETA_TRUE.copy())
    solver  = FixedBoundaryGSSolver(grid, profile, SOLVER_CFG)

    # First (seed) solve — provides ψ̄ to place sensors on
    seed = solver.solve()
    assert seed.converged, "Seed solve did not converge — bad config."

    layout = SensorLayout.default_layout(DIAG_CFG, DSHAPE, seed)
    op     = DiagnosticOperator(layout, grid)
    fm     = ForwardModel(solver, profile, op)
    prior  = PriorSpec.default_prior(n_coeffs=5)
    return fm, layout, prior, seed


# ── Run the analysis ────────────────────────────────────────────────────────

def analyse(fm, layout, prior, seed):
    print("=" * 68)
    print(f"Phase 8 demo — local identifiability at θ_true")
    print("=" * 68)
    print(f"Equilibrium ({NR}×{NZ}):  I_p={seed.I_p:.3e} A   "
          f"n_iter={seed.n_iter}   wall={seed.wall_time*1000:.1f} ms")
    print(f"θ_true     : {np.array2string(THETA_TRUE, precision=2)}")
    print(f"n_params={fm.n_params}, n_obs={fm.n_obs}  "
          f"({DIAG_CFG.n_bprobes} BR + {DIAG_CFG.n_bprobes} BZ + "
          f"{DIAG_CFG.n_flux_loops} ψ-loops)")
    print(f"Probe surface: ψ̄ = {DIAG_CFG.probe_psinorm}")
    print()

    # Forward + noise
    y_clean = fm(THETA_TRUE)
    noise   = NoiseModel.from_config(DIAG_CFG, y_clean)
    rng     = np.random.default_rng(42)
    y_noisy = fm.observe_with_noise_if_available(THETA_TRUE, noise, rng) \
        if hasattr(fm, "observe_with_noise_if_available") \
        else y_clean + noise.sample(rng)
    snr_B   = np.median(np.abs(y_clean[:2 * DIAG_CFG.n_bprobes])
                        / noise.sigma[:2 * DIAG_CFG.n_bprobes])
    snr_psi = np.median(np.abs(y_clean[2 * DIAG_CFG.n_bprobes:])
                        / noise.sigma[2 * DIAG_CFG.n_bprobes:])
    print(f"Observation summary:")
    print(f"  ||y_clean||₂ = {np.linalg.norm(y_clean):.3e}")
    print(f"  ||y_noisy − y_clean||₂ = {np.linalg.norm(y_noisy - y_clean):.3e}")
    print(f"  median SNR  (B-probes)  = {snr_B:6.1f}")
    print(f"  median SNR  (ψ-loops)   = {snr_psi:6.1f}")
    print()

    # Jacobian (10 forward solves)
    t0 = time.perf_counter()
    J  = fm.jacobian(THETA_TRUE)
    dt_J = time.perf_counter() - t0
    print(f"Jacobian J ∈ ℝ^{J.shape}:    "
          f"{dt_J * 1000:.1f} ms ({2 * fm.n_params} forward solves)")
    print(f"  max|J| = {np.max(np.abs(J)):.3e}   "
          f"min|J| (nonzero) = {np.min(np.abs(J[J != 0])):.3e}")
    print()

    # Fisher
    I = fm.fisher_information(THETA_TRUE, noise)
    eigvals, eigvecs = np.linalg.eigh(I)              # ascending eigenvalues
    eigvals_desc     = eigvals[::-1]
    eigvecs_desc     = eigvecs[:, ::-1]                # columns = eigenvectors
    cond             = eigvals_desc[0] / max(eigvals_desc[-1], 1e-300)
    eff_rank         = int(np.sum(eigvals_desc > eigvals_desc[0] * 1e-10))

    print(f"Fisher information I(θ) = JᵀΣ⁻¹J ∈ ℝ^{I.shape}:")
    print(f"  eigenvalues (desc): {np.array2string(eigvals_desc, precision=2)}")
    print(f"  condition number  : {cond:.3e}")
    print(f"  effective rank    : {eff_rank}/{fm.n_params}  "
          f"(threshold: λ > 1e-10 × λ_max)")
    print(f"  ⇒ {fm.n_params - eff_rank} essentially non-identifiable "
          f"direction(s) at this sensor layout.")
    print()

    # Posterior Hessian + Laplace covariance
    H            = fm.posterior_hessian(THETA_TRUE, noise, prior.cov_inv)
    Sigma_post   = np.linalg.inv(H)
    sigma_post   = np.sqrt(np.diag(Sigma_post))
    sigma_prior  = np.sqrt(np.diag(prior.cov))
    print(f"Posterior σ vs prior σ (Gauss–Newton Laplace, per coefficient):")
    print(f"  {'k':>2}  {'prior σ':>10}  {'post σ':>10}   shrink ×")
    for k in range(fm.n_params):
        print(f"  {k:>2}  {sigma_prior[k]:>10.2e}  {sigma_post[k]:>10.2e}   "
              f"{sigma_prior[k] / sigma_post[k]:>6.2f}")
    print()
    print("Note: this is the Gauss-Newton approximation H ≈ JᵀΣ⁻¹J + C₀⁻¹.")
    print("Phase 10 will compute the exact posterior Hessian via jax.hessian.")
    print("=" * 68)

    return {
        "y_clean":      y_clean,
        "y_noisy":      y_noisy,
        "noise":        noise,
        "J":            J,
        "I":            I,
        "eigvals_desc": eigvals_desc,
        "eigvecs_desc": eigvecs_desc,
        "H":            H,
        "Sigma_post":   Sigma_post,
        "sigma_post":   sigma_post,
        "sigma_prior":  sigma_prior,
        "cond":         cond,
        "eff_rank":     eff_rank,
    }


# ── Plot ─────────────────────────────────────────────────────────────────────

def plot(fm, layout, seed, prior, res):
    fig = plt.figure(figsize=(17, 10))
    gs  = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.40)

    n_b = DIAG_CFG.n_bprobes
    R_b, Z_b = DSHAPE.boundary_points(512)

    # (a) Equilibrium ψ + sensors
    ax = fig.add_subplot(gs[0, 0])
    grid = fm.solver.grid
    psi_plot = np.where(grid.mask, seed.psi, np.nan)
    cf = ax.contourf(grid.RR, grid.ZZ, psi_plot, levels=20, cmap="plasma")
    ax.contour(grid.RR, grid.ZZ, np.where(grid.mask, seed.psinorm, np.nan),
               levels=[DIAG_CFG.probe_psinorm], colors="cyan",
               linewidths=1.2, linestyles="--")
    ax.plot(R_b, Z_b, "w-", lw=1.3)
    ax.plot(layout.R[:n_b], layout.Z[:n_b], "o",
            mfc="white", mec="red", ms=6, mew=1.2,
            label=f"{n_b} B-probes")
    ax.plot(layout.R[2 * n_b:], layout.Z[2 * n_b:], "s",
            mfc="yellow", mec="black", ms=6, mew=1.0,
            label=f"{DIAG_CFG.n_flux_loops} flux loops")
    plt.colorbar(cf, ax=ax, label="ψ [Wb/rad]")
    ax.set_xlabel("R [m]"); ax.set_ylabel("Z [m]")
    ax.set_title("(a) Equilibrium + sensors", fontsize=11)
    ax.set_aspect("equal"); ax.legend(fontsize=8, loc="upper right")

    # (b) Jacobian heatmap
    ax = fig.add_subplot(gs[0, 1])
    J = res["J"]
    vmax = np.max(np.abs(J))
    im = ax.imshow(J, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    # Row group boundaries
    ax.axhline(n_b - 0.5,       color="black", lw=0.8)
    ax.axhline(2 * n_b - 0.5,   color="black", lw=0.8)
    ax.text(-0.7, n_b / 2 - 0.5,            "BR",  va="center", ha="right", fontsize=9)
    ax.text(-0.7, n_b * 1.5 - 0.5,          "BZ",  va="center", ha="right", fontsize=9)
    ax.text(-0.7, 2 * n_b + DIAG_CFG.n_flux_loops / 2 - 0.5,
            "ψ", va="center", ha="right", fontsize=9)
    plt.colorbar(im, ax=ax, label="∂y_i / ∂θ_j")
    ax.set_xlabel("θ index j"); ax.set_ylabel("obs index i")
    ax.set_title(f"(b) Jacobian J ∈ ℝ^{J.shape}", fontsize=11)
    ax.set_xticks(range(fm.n_params))

    # (c) Fisher matrix
    ax = fig.add_subplot(gs[0, 2])
    I = res["I"]
    im = ax.imshow(I, cmap="viridis")
    plt.colorbar(im, ax=ax, label="I(θ) entries")
    ax.set_xticks(range(fm.n_params)); ax.set_yticks(range(fm.n_params))
    ax.set_xlabel("θ_j"); ax.set_ylabel("θ_i")
    ax.set_title("(c) Fisher I(θ) = JᵀΣ⁻¹J", fontsize=11)
    for i in range(fm.n_params):
        for j in range(fm.n_params):
            ax.text(j, i, f"{I[i, j]:.1e}",
                    ha="center", va="center", fontsize=6,
                    color="white" if I[i, j] < I.max() / 2 else "black")

    # (d) Eigenspectrum — HEADLINE
    ax = fig.add_subplot(gs[1, 0])
    eigvals = res["eigvals_desc"]
    floor = max(eigvals[-1], 1e-20)
    ax.bar(range(len(eigvals)), eigvals, color="steelblue",
           edgecolor="navy", log=True)
    ax.set_yscale("log")
    ax.set_xticks(range(len(eigvals)))
    ax.set_xlabel("eigenvalue index (stiff → sloppy)")
    ax.set_ylabel("Fisher eigenvalue λ_k")
    ax.set_title(f"(d) Fisher eigenspectrum  "
                 f"cond(I) = {res['cond']:.1e}", fontsize=11)
    ax.axhline(eigvals[0] * 1e-10, color="red", ls="--", lw=1,
               label=f"identifiability floor (λ_max × 10⁻¹⁰)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, which="both", axis="y", alpha=0.3)
    # Annotate effective rank
    ax.text(0.04, 0.05,
            f"effective rank = {res['eff_rank']}/{fm.n_params}\n"
            f"⇒ {fm.n_params - res['eff_rank']} essentially "
            f"non-identifiable direction(s)",
            transform=ax.transAxes, fontsize=9, va="bottom",
            family="monospace",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="grey"))

    # (e) Eigenvector matrix (columns = eigenvectors, descending eigenvalue)
    ax = fig.add_subplot(gs[1, 1])
    V = res["eigvecs_desc"]
    vmax = np.max(np.abs(V))
    im = ax.imshow(V, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    plt.colorbar(im, ax=ax, label="component weight")
    ax.set_xticks(range(fm.n_params))
    ax.set_xticklabels([f"v_{k}\nλ={res['eigvals_desc'][k]:.1e}"
                        for k in range(fm.n_params)],
                       fontsize=8)
    ax.set_yticks(range(fm.n_params))
    ax.set_yticklabels([f"c_{k}" for k in range(fm.n_params)])
    ax.set_xlabel("eigenvector  (stiff ← → sloppy)")
    ax.set_ylabel("spline coefficient θ_k")
    ax.set_title("(e) Eigenvectors — which θ combos are sloppy?", fontsize=11)

    # (f) Posterior shrinkage per coefficient
    ax = fig.add_subplot(gs[1, 2])
    sigma_prior = res["sigma_prior"]
    sigma_post  = res["sigma_post"]
    x = np.arange(fm.n_params)
    w = 0.35
    ax.bar(x - w / 2, sigma_prior, w, label="prior σ",
           color="lightgrey", edgecolor="black")
    ax.bar(x + w / 2, sigma_post,  w, label="Laplace σ",
           color="seagreen",  edgecolor="darkgreen")
    ax.set_xticks(x)
    ax.set_xticklabels([f"c_{k}" for k in range(fm.n_params)])
    ax.set_ylabel("std-dev [A/m²]")
    ax.set_title("(f) Posterior shrinkage per coefficient", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    for k in range(fm.n_params):
        ax.text(k, sigma_post[k] * 1.05,
                f"×{sigma_prior[k] / sigma_post[k]:.2f}",
                ha="center", fontsize=8, color="darkgreen")

    fig.suptitle(
        f"Phase 8 — local identifiability at θ_true   "
        f"({NR}×{NZ} grid, {fm.n_obs} obs, 1% noise + floors)",
        fontsize=12,
    )

    out = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../../Plots, Graphs, Results",
        "phase8_identifiability.png",
    ))
    if os.path.isdir(os.path.dirname(out)):
        fig.savefig(out, dpi=130, bbox_inches="tight")
        print(f"\nSaved: {out}")
    plt.show()


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    fm, layout, prior, seed = build()
    res = analyse(fm, layout, prior, seed)
    plot(fm, layout, seed, prior, res)


if __name__ == "__main__":
    main()
