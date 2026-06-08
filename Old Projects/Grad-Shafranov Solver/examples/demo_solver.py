"""
demo_solver.py — GS solver demo: D-shape solve + D-shape Solov'ev benchmark.

Two independent sections, both using a D-shaped plasma boundary:

  Section 1 — D-shape GS Solve
      Solves Δ*ψ = -μ₀ R j_φ(ψ̄) with a PolynomialProfile current profile.
      Represents a realistic tokamak equilibrium computation.

  Section 2 — D-shape Solov'ev Benchmark
      Solves the same GS equation with a Solov'ev source (j_φ ∝ 1/R),
      for which an analytic solution is known.  Uses run_exact() so the
      Dirichlet BC matches the analytic solution exactly — error is pure
      O(h²) FD truncation (~0.001% at 128×128 on D-shape).

Run from the gs_solver/ project root:
    python examples/demo_solver.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt

from gs_solver import (
    DShapeBoundary,
    GSConfig, RectangularGrid,
    PolynomialProfile,
    FixedBoundaryGSSolver,
    SolovevProfile, SolovevBenchmark,
)
from gs_solver.config import debug_config


MU0 = 4.0e-7 * np.pi

# ── Shared geometry — both sections use the same D-shape ─────────────────────
DSHAPE = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
NR, NZ = 128, 128
R_MIN, R_MAX = 3.2, 9.2
Z_MIN, Z_MAX = -5.1, 5.1


# ─────────────────────────────────────────────────────────────────────────────
#  Section 1 — D-shape GS solve  (realistic PolynomialProfile)
# ─────────────────────────────────────────────────────────────────────────────

def run_dshape_solve():
    """Solve the fixed-boundary GS equation with a polynomial current profile.

    Boundary : D-shape  (R0=6.2 m, a=2.0 m, κ=1.7, δ=0.33)
    Grid     : 128×128
    Profile  : j_φ(ψ̄) = (c₀ + c₁ψ̄ + c₂ψ̄²)(1 − ψ̄)  [peaked on-axis]
    """
    print("=" * 60)
    print("Section 1 — D-Shape GS Solve  (128×128, PolynomialProfile)")
    print("=" * 60)

    cfg = GSConfig()
    cfg.solver.max_iter   = 50
    cfg.solver.tol        = 1e-6
    cfg.solver.relaxation = 0.5
    cfg.solver.mode       = "production"

    # MITCAT@vc25

    grid = RectangularGrid(NR, NZ, R_MIN, R_MAX, Z_MIN, Z_MAX)
    grid.attach_boundary(DSHAPE)

    profile = PolynomialProfile(coeffs=[1.5e6, 0.5e6, 0.2e6])
    solver  = FixedBoundaryGSSolver(grid, profile, cfg)
    result  = solver.solve()

    print(f"\n{result}")
    print(f"  psi_axis  = {result.psi_axis:.4f} Wb/rad")
    print(f"  Converged : {result.converged}  ({result.n_iter} iterations)")
    print(f"  I_p       = {result.I_p:.3e} A")
    return result, grid


# ─────────────────────────────────────────────────────────────────────────────
#  Section 2 — D-shape Solov'ev benchmark  (exact analytic comparison)
# ─────────────────────────────────────────────────────────────────────────────

def run_solovev_benchmark():
    """Validate the GS solver against the Solov'ev analytic solution.

    Boundary : D-shape  (same R0, a, κ, δ as Section 1)
    Grid     : 128×128
    Source   : Δ*ψ = A + BR²  (A=1.0, B=0.0) — linear, no ψ dependence
    Method   : run_exact() — analytic BC on exterior points, pure O(h²) error

    Note: run() would give ~4% error regardless of resolution because the 4
    Solov'ev null-space functions cannot exactly satisfy ψ=0 on an arbitrary
    D-shape.  run_exact() removes this floor; error is ~0.001% at 128×128.
    """
    print("\n" + "=" * 60)
    print("Section 2 — D-Shape Solov'ev Benchmark  (128×128, run_exact)")
    print("=" * 60)

    cfg = debug_config()
    cfg.grid.nr = cfg.grid.nz = NR
    cfg.solver.max_iter = 60
    cfg.solver.mode     = "production"

    grid = RectangularGrid(NR, NZ, R_MIN, R_MAX, Z_MIN, Z_MAX)
    grid.attach_boundary(DSHAPE)

    A, B    = 1.0, 0.0
    profile = SolovevProfile(A=A, B=B).attach_grid(grid)
    solver  = FixedBoundaryGSSolver(grid, profile, cfg)

    bench = SolovevBenchmark.run_exact(solver, A=A, B=B)

    print(bench.summary())
    return bench


# ─────────────────────────────────────────────────────────────────────────────
#  Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(result, dshape_grid, bench):
    fig = plt.figure(figsize=(18, 10))
    gs  = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.40)

    R_b, Z_b = DSHAPE.boundary_points(512)

    # ── (a) ψ contour — D-shape solve ────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    psi_plot = np.where(dshape_grid.mask, result.psi, np.nan)
    levels   = np.linspace(0, np.nanmax(psi_plot) * 0.99, 20)
    cf = ax.contourf(dshape_grid.RR, dshape_grid.ZZ, psi_plot,
                     levels=levels, cmap="plasma")
    ax.contour(dshape_grid.RR, dshape_grid.ZZ, psi_plot,
               levels=levels, colors="white", linewidths=0.4, alpha=0.4)
    ax.plot(R_b, Z_b, "w-", lw=1.5)
    ax.plot(result.R_axis, result.Z_axis, "w+", ms=10, mew=2,
            label=f"axis ({result.R_axis:.2f}, {result.Z_axis:.2f})")
    plt.colorbar(cf, ax=ax, label="ψ [Wb/rad]")
    ax.set_xlabel("R [m]"); ax.set_ylabel("Z [m]")
    ax.set_title("Sec 1 — Poloidal flux ψ\n(PolynomialProfile)")
    ax.set_aspect("equal"); ax.legend(fontsize=7)

    # ── (b) ψ̄ contour — D-shape solve ────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    psn_plot = np.where(dshape_grid.mask, result.psinorm, np.nan)
    cf = ax.contourf(dshape_grid.RR, dshape_grid.ZZ, psn_plot,
                     levels=np.linspace(0, 1, 21), cmap="viridis_r")
    ax.contour(dshape_grid.RR, dshape_grid.ZZ, psn_plot,
               levels=[0.25, 0.5, 0.75, 0.95], colors="white", linewidths=1.0)
    ax.plot(R_b, Z_b, "w-", lw=1.5)
    plt.colorbar(cf, ax=ax, label="ψ̄")
    ax.set_xlabel("R [m]")
    ax.set_title("Sec 1 — Normalised flux ψ̄")
    ax.set_aspect("equal")

    # ── (c) Picard convergence — D-shape solve ────────────────────────────────
    ax = fig.add_subplot(gs[0, 2:])
    iters = np.arange(1, len(result.residuals) + 1)
    ax.semilogy(iters, result.residuals, "b.-", ms=5, lw=1.5, label="rel residual")
    ax.axhline(1e-6, color="red", ls="--", lw=1, label="tol = 1e-6")
    ax.set_xlabel("Picard iteration"); ax.set_ylabel("‖Δψ‖ / max(‖ψ‖, 1)")
    ax.set_title("Sec 1 — Picard convergence")
    ax.legend(); ax.grid(True, which="both", alpha=0.3)

    # ── (d) Solov'ev: numeric ψ ───────────────────────────────────────────────
    bgrid = bench.grid
    R_bb, Z_bb = DSHAPE.boundary_points(256)

    ax = fig.add_subplot(gs[1, 0])
    psi_num = np.where(bgrid.mask, bench.psi_numeric, np.nan)
    cf = ax.contourf(bgrid.RR, bgrid.ZZ, psi_num, levels=20, cmap="plasma")
    ax.plot(R_bb, Z_bb, "w-", lw=1.5)
    plt.colorbar(cf, ax=ax, label="ψ [Wb/rad]")
    ax.set_xlabel("R [m]"); ax.set_ylabel("Z [m]")
    ax.set_title("Sec 2 — Solov'ev: numeric ψ\n(D-shape, run_exact)")
    ax.set_aspect("equal")

    # ── (e) Solov'ev: analytic ψ ─────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    psi_ana = np.where(bgrid.mask, bench.psi_analytic, np.nan)
    vmin, vmax = np.nanmin(psi_num), np.nanmax(psi_num)
    cf = ax.contourf(bgrid.RR, bgrid.ZZ, psi_ana,
                     levels=np.linspace(vmin, vmax, 21), cmap="plasma")
    ax.plot(R_bb, Z_bb, "w-", lw=1.5)
    plt.colorbar(cf, ax=ax, label="ψ [Wb/rad]")
    ax.set_xlabel("R [m]")
    ax.set_title("Sec 2 — Solov'ev: analytic ψ")
    ax.set_aspect("equal")

    # ── (f) Solov'ev: absolute error ─────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 2])
    err_plot = np.where(bgrid.mask, bench.error_abs, np.nan)
    cf = ax.contourf(bgrid.RR, bgrid.ZZ, err_plot, levels=20, cmap="Reds")
    ax.plot(R_bb, Z_bb, "k-", lw=1.5)
    plt.colorbar(cf, ax=ax, label="|ψ_num - ψ_ana|")
    ax.set_xlabel("R [m]")
    ax.set_title(f"Sec 2 — |error|\nrel RMS = {bench.rel_rms:.2e}")
    ax.set_aspect("equal")

    # ── (g) Solov'ev: error vs R scatter ─────────────────────────────────────
    ax = fig.add_subplot(gs[1, 3])
    int_ij  = bgrid.interior_indices
    r_int   = bgrid.R_1d[int_ij[:, 0]]
    err_int = bench.error_abs[int_ij[:, 0], int_ij[:, 1]]
    ax.scatter(r_int, err_int, s=2, c="steelblue", alpha=0.4)
    ax.set_xlabel("R [m]"); ax.set_ylabel("|ψ_num − ψ_ana| [Wb/rad]")
    ax.set_title("Sec 2 — Error vs R\n(interior points)")
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"GS Solver — D-Shape  ({NR}×{NZ} grid)  |  "
        f"Sec 1: I_p = {result.I_p:.2e} A, {result.n_iter} iters  |  "
        f"Sec 2: Solov'ev rel_RMS = {bench.rel_rms:.2e}  (run_exact)",
        fontsize=11,
    )

    out = os.path.join(os.path.dirname(__file__), "..", "demo_solver.png")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nSaved: {out}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
#  main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    result, dshape_grid = run_dshape_solve()
    bench               = run_solovev_benchmark()
    plot_results(result, dshape_grid, bench)


if __name__ == "__main__":
    main()
