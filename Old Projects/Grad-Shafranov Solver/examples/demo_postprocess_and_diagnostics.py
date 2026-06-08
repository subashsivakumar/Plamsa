"""
demo_postprocess_and_diagnostics.py — Phase 5-6 end-to-end pipeline demo.

Pipeline shown:
    SplineProfile θ
        → FixedBoundaryGSSolver.solve()              [Phase 2-4]
        → compute_magnetic_field()                    [Phase 5]
        → SensorLayout.default_layout()               [Phase 6]
        → DiagnosticOperator(layout, grid).observe()  [Phase 6]
        → NoiseModel.from_config() + observe_with_noise()
        → synthetic measurement vector  y ∈ ℝ^m

This is the forward operator G(θ) that the Bayesian inversion will invert.
Every dot you see on the plot will produce one scalar entry of y.

Run from the gs_solver/ project root:
    python examples/demo_postprocess_and_diagnostics.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt

from gs_solver import (
    DShapeBoundary,
    GSConfig, RectangularGrid,
    SplineProfile,
    FixedBoundaryGSSolver,
    compute_magnetic_field,
    SensorLayout, NoiseModel, DiagnosticOperator,
)
from gs_solver.config import DiagnosticConfig


# ── Setup ────────────────────────────────────────────────────────────────────

DSHAPE = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
NR, NZ = 128, 128
R_MIN, R_MAX = 3.2, 9.2
Z_MIN, Z_MAX = -5.1, 5.1

# Probe surface kept at ψ̄ = 0.90 (not 0.95) so bilinear-interp cells stay
# well inside the mask on 128×128 — see diagnostics.py v1 limitation #3.
DIAG_CFG = DiagnosticConfig(
    n_bprobes=12, n_flux_loops=8,
    probe_psinorm=0.90,
    noise_level=0.01,
    noise_floor_B=1e-4,    # 0.1 mT
    noise_floor_psi=1e-3,  # 1 mWb/rad
)


# ── 1. Solve the equilibrium ─────────────────────────────────────────────────

def run_solve():
    cfg = GSConfig()
    cfg.solver.tol        = 1e-6
    cfg.solver.max_iter   = 80
    cfg.solver.relaxation = 0.5

    grid = RectangularGrid(NR, NZ, R_MIN, R_MAX, Z_MIN, Z_MAX)
    grid.attach_boundary(DSHAPE)

    # Peaked SplineProfile — typical L-mode-like j_φ
    theta   = np.array([1.5e6, 1.2e6, 9e5, 6e5, 3e5])
    profile = SplineProfile(theta)
    solver  = FixedBoundaryGSSolver(grid, profile, cfg)
    result  = solver.solve()
    return result, grid, profile, theta


# ── 2-4. Post-process, build diagnostics, observe ────────────────────────────

def run_diagnostics(result, grid):
    """Phase 5 (B field) → Phase 6 (sensors → observation vector)."""
    field = compute_magnetic_field(result)                              # Phase 5

    layout = SensorLayout.default_layout(DIAG_CFG, DSHAPE, result)      # Phase 6
    op     = DiagnosticOperator(layout, grid)
    y_clean = op.observe(result)

    noise = NoiseModel.from_config(DIAG_CFG, y_clean)
    rng   = np.random.default_rng(42)
    y_noisy = op.observe_with_noise(result, noise, rng)

    return field, layout, op, y_clean, y_noisy, noise


# ── Plot ─────────────────────────────────────────────────────────────────────

def plot(result, grid, theta, field, layout, y_clean, y_noisy, noise):
    fig = plt.figure(figsize=(15, 11))
    gs  = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.30)

    R_b, Z_b = DSHAPE.boundary_points(512)
    n_b = DIAG_CFG.n_bprobes

    # Per-sensor (R, Z): BR-probes 0..n_b-1, BZ-probes n_b..2n_b-1 are the same
    # physical locations.  Plot only the unique B-probe positions.
    R_Bprobe, Z_Bprobe = layout.R[:n_b], layout.Z[:n_b]
    R_flux,   Z_flux   = layout.R[2 * n_b:], layout.Z[2 * n_b:]

    # (a) ψ contours + sensor overlay
    ax = fig.add_subplot(gs[0, 0])
    psi_plot = np.where(grid.mask, result.psi, np.nan)
    cf = ax.contourf(grid.RR, grid.ZZ, psi_plot, levels=20, cmap="plasma")
    ax.contour(grid.RR, grid.ZZ, np.where(grid.mask, result.psinorm, np.nan),
               levels=[DIAG_CFG.probe_psinorm], colors="cyan",
               linewidths=1.5, linestyles="--")
    ax.plot(R_b, Z_b, "w-", lw=1.5)
    ax.plot(R_Bprobe, Z_Bprobe, "o",  mfc="white", mec="red",   ms=8,
            mew=1.5, label=f"{n_b} B-probes (BR+BZ)")
    ax.plot(R_flux, Z_flux, "s",      mfc="yellow", mec="black", ms=8,
            mew=1.0, label=f"{DIAG_CFG.n_flux_loops} flux loops")
    plt.colorbar(cf, ax=ax, label="ψ [Wb/rad]")
    ax.set_xlabel("R [m]"); ax.set_ylabel("Z [m]")
    ax.set_title(f"Equilibrium ψ + sensors on ψ̄ = {DIAG_CFG.probe_psinorm}")
    ax.set_aspect("equal"); ax.legend(fontsize=8, loc="upper right")

    # (b) |B_pol| heatmap + sensor overlay
    ax = fig.add_subplot(gs[0, 1])
    Bpol_plot = np.where(grid.mask, field.Bpol, np.nan)
    cf = ax.contourf(grid.RR, grid.ZZ, Bpol_plot, levels=20, cmap="viridis")
    ax.plot(R_b, Z_b, "w-", lw=1.5)
    ax.plot(R_Bprobe, Z_Bprobe, "o", mfc="white", mec="red", ms=8, mew=1.5)
    ax.plot(R_flux, Z_flux, "s",     mfc="yellow", mec="black", ms=8, mew=1.0)
    plt.colorbar(cf, ax=ax, label="|B_pol| [T]")
    ax.set_xlabel("R [m]"); ax.set_ylabel("Z [m]")
    ax.set_title("Poloidal field magnitude |B_pol|")
    ax.set_aspect("equal")

    # (c) Observation vector — clean values + noisy realisation + ±σ bars
    ax = fig.add_subplot(gs[1, 0])
    n_obs   = len(y_clean)
    idx_BR  = np.arange(0, n_b)
    idx_BZ  = np.arange(n_b, 2 * n_b)
    idx_flx = np.arange(2 * n_b, n_obs)
    ax.errorbar(idx_BR,  y_clean[idx_BR],  yerr=noise.sigma[idx_BR],
                fmt="o", color="C0", capsize=3, label=f"BR ({n_b})")
    ax.errorbar(idx_BZ,  y_clean[idx_BZ],  yerr=noise.sigma[idx_BZ],
                fmt="s", color="C1", capsize=3, label=f"BZ ({n_b})")
    ax.errorbar(idx_flx, y_clean[idx_flx], yerr=noise.sigma[idx_flx],
                fmt="D", color="C2", capsize=3,
                label=f"ψ-loops ({DIAG_CFG.n_flux_loops})")
    ax.plot(np.arange(n_obs), y_noisy, "kx", ms=6, alpha=0.6,
            label="noisy sample")
    ax.axhline(0, color="grey", lw=0.5)
    ax.axvline(2 * n_b - 0.5, color="grey", lw=0.5, ls=":")
    ax.set_xlabel("observation index k")
    ax.set_ylabel("y_k  [T or Wb/rad]")
    ax.set_title(f"Observation vector y ∈ ℝ^{n_obs}  "
                 f"(error bars = ±σ from NoiseModel)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # (d) Input profile + scalar summary
    ax = fig.add_subplot(gs[1, 1])
    psn = np.linspace(0, 1, 400)
    jphi = SplineProfile(theta).jphi(psn)
    ax.plot(psn, jphi / 1e6, "b-", lw=2)
    ax.set_xlabel(r"$\bar{\psi}$"); ax.set_ylabel(r"$j_\varphi$ [MA/m²]")
    ax.set_title(f"Input profile θ = {np.array2string(theta, precision=2)}")
    ax.grid(True, alpha=0.3); ax.set_xlim(0, 1); ax.set_ylim(bottom=0)
    snr_B  = np.median(np.abs(y_clean[:2 * n_b])     / noise.sigma[:2 * n_b])
    snr_f  = np.median(np.abs(y_clean[2 * n_b:])     / noise.sigma[2 * n_b:])
    ax.text(0.55, 0.95,
            f"I_p          = {result.I_p:.2e} A\n"
            f"n_iter      = {result.n_iter}\n"
            f"n_obs       = {n_obs}\n"
            f"median SNR_B = {snr_B:.1f}\n"
            f"median SNR_ψ = {snr_f:.1f}",
            transform=ax.transAxes, fontsize=10, va="top",
            family="monospace",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="grey"))

    fig.suptitle(
        f"Phase 5-6 forward operator G(θ) → y  |  "
        f"D-shape {NR}×{NZ}, ψ̄_probe = {DIAG_CFG.probe_psinorm}, "
        f"n_obs = {n_obs}",
        fontsize=12,
    )

    out = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../../Plots, Graphs, Results",
        "phase56_postprocess_diagnostics.png",
    ))
    if os.path.isdir(os.path.dirname(out)):
        fig.savefig(out, dpi=130, bbox_inches="tight")
        print(f"Saved: {out}")
    plt.show()


def plot_clean(result, grid, theta, field):
    """Same equilibrium + field plots, no sensor markers or labels."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(wspace=0.30)

    R_b, Z_b = DSHAPE.boundary_points(512)

    # (a) ψ flux contours
    ax = axes[0]
    psi_plot = np.where(grid.mask, result.psi, np.nan)
    cf = ax.contourf(grid.RR, grid.ZZ, psi_plot, levels=20, cmap="plasma")
    ax.contour(grid.RR, grid.ZZ, np.where(grid.mask, result.psinorm, np.nan),
               levels=np.linspace(0.1, 0.9, 9), colors="white",
               linewidths=0.8, linestyles="-", alpha=0.5)
    ax.plot(R_b, Z_b, "w-", lw=1.5)
    plt.colorbar(cf, ax=ax, label="ψ [Wb/rad]")
    ax.set_xlabel("R [m]"); ax.set_ylabel("Z [m]")
    ax.set_title("Poloidal flux ψ(R, Z)")
    ax.set_aspect("equal")

    # (b) |B_pol| magnitude
    ax = axes[1]
    Bpol_plot = np.where(grid.mask, field.Bpol, np.nan)
    cf = ax.contourf(grid.RR, grid.ZZ, Bpol_plot, levels=20, cmap="viridis")
    ax.plot(R_b, Z_b, "w-", lw=1.5)
    plt.colorbar(cf, ax=ax, label="|B_pol| [T]")
    ax.set_xlabel("R [m]"); ax.set_ylabel("Z [m]")
    ax.set_title("Poloidal field magnitude |B_pol|")
    ax.set_aspect("equal")

    fig.suptitle(
        f"D-shape equilibrium  |  {NR}×{NZ} grid  |  "
        f"I_p = {result.I_p:.2e} A",
        fontsize=12,
    )

    out = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../../Plots, Graphs, Results",
        "phase56_equilibrium_clean.png",
    ))
    if os.path.isdir(os.path.dirname(out)):
        fig.savefig(out, dpi=130, bbox_inches="tight")
        print(f"Saved: {out}")
    plt.show()


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Phase 5-6 demo: solve → B field → sensors → y")
    print("=" * 60)

    result, grid, profile, theta = run_solve()
    print(f"\n{result}")
    print(f"  I_p = {result.I_p:.3e} A,  axis = ({result.R_axis:.3f}, "
          f"{result.Z_axis:.3f}) m")

    field, layout, op, y_clean, y_noisy, noise = run_diagnostics(result, grid)
    n_b   = DIAG_CFG.n_bprobes
    n_obs = len(y_clean)
    print(f"\nDiagnostic operator: {n_obs} scalar observations")
    print(f"  {n_b} B-probes → {n_b} BR + {n_b} BZ readings")
    print(f"  {DIAG_CFG.n_flux_loops} flux loops    → {DIAG_CFG.n_flux_loops} ψ readings")
    print(f"  |BR|  median = {np.median(np.abs(y_clean[:n_b])):.3e} T")
    print(f"  |BZ|  median = {np.median(np.abs(y_clean[n_b:2*n_b])):.3e} T")
    print(f"  |ψ|   median = {np.median(np.abs(y_clean[2*n_b:])):.3e} Wb/rad")
    print(f"  ||y_noisy − y_clean||_2 = {np.linalg.norm(y_noisy - y_clean):.3e}")

    plot(result, grid, theta, field, layout, y_clean, y_noisy, noise)
    plot_clean(result, grid, theta, field)


if __name__ == "__main__":
    main()
