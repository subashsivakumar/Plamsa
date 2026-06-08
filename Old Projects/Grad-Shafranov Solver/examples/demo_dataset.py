"""
demo_dataset.py — Phase 7 pilot dataset generation demo.

Runs the full forward pipeline for 200 prior samples:
    PriorSpec.default_prior()
        → SyntheticDatasetGenerator.generate()
            → SplineProfile.set_parameter_vector(θ)
            → FixedBoundaryGSSolver.solve()   [warm-started]
            → DiagnosticOperator.observe()
        → saves (θ, y_pred) to .npz
        → plots observation statistics

Run from Grad-Shafranov Solver/:
    python examples/demo_dataset.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt

from gs_solver import (
    GSConfig, RectangularGrid, DShapeBoundary,
    SplineProfile, SolverConfig,
    SensorLayout, DiagnosticOperator,
)
from gs_solver.config import DiagnosticConfig, DatasetConfig
from gs_solver.dataset import PriorSpec, SyntheticDatasetGenerator


# ── Configuration ─────────────────────────────────────────────────────────────

N_SAMPLES  = 200      # number of prior draws to attempt
N_COEFFS   = 5        # SplineProfile free coefficients (dim of θ)
GRID_SIZE  = 64       # use 64×64 for speed; switch to 128 for final dataset
SEED       = 42

DIAG_CFG = DiagnosticConfig(
    n_bprobes=12, n_flux_loops=8,
    probe_psinorm=0.90,
    noise_level=0.01,
    noise_floor_B=1e-4,
    noise_floor_psi=1e-3,
)

SOLVER_CFG = SolverConfig(tol=1e-6, max_iter=80, relaxation=0.5)


# ── Build the fixed pipeline components ──────────────────────────────────────

def build_pipeline():
    boundary = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
    grid     = RectangularGrid(GRID_SIZE, GRID_SIZE,
                               R_min=3.2, R_max=9.2,
                               Z_min=-5.1, Z_max=5.1)
    grid.attach_boundary(boundary)

    # Solve one reference equilibrium to build the sensor layout
    ref_profile = SplineProfile(np.array([1.5e6, 1.2e6, 9e5, 6e5, 3e5]))
    from gs_solver import FixedBoundaryGSSolver
    ref_result  = FixedBoundaryGSSolver(grid, ref_profile, SOLVER_CFG).solve()

    layout = SensorLayout.default_layout(DIAG_CFG, boundary, ref_result)
    op     = DiagnosticOperator(layout, grid)

    prior  = PriorSpec.default_prior(N_COEFFS)
    profile = SplineProfile(prior.mean.copy())

    gen = SyntheticDatasetGenerator(
        grid=grid,
        boundary=boundary,
        profile=profile,
        solver_cfg=SOLVER_CFG,
        diagnostic_op=op,
        prior=prior,
        dataset_cfg=DatasetConfig(),
    )
    return gen, op, prior, layout


# ── Run ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print(f"Phase 7 demo: generating {N_SAMPLES} prior samples")
    print(f"  Grid:     {GRID_SIZE}×{GRID_SIZE}")
    print(f"  θ dim:    {N_COEFFS}")
    print(f"  Sensors:  {2*DIAG_CFG.n_bprobes + DIAG_CFG.n_flux_loops} obs")
    print("=" * 60)

    gen, op, prior, layout = build_pipeline()

    out_dir = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../../Plots, Graphs, Results",
    ))
    npz_path = os.path.join(out_dir, "pilot_dataset.npz") \
               if os.path.isdir(out_dir) else None

    import time
    t0 = time.perf_counter()
    dataset = gen.generate(
        n_samples=N_SAMPLES,
        seed=SEED,
        output_path=npz_path,
        verbose=True,
    )
    elapsed = time.perf_counter() - t0

    meta = dataset["metadata"]
    theta  = dataset["theta"]
    y_pred = dataset["y_pred"]

    print(f"\nDone in {elapsed:.1f}s  ({1000*elapsed/N_SAMPLES:.1f} ms/sample)")
    print(f"  Converged:        {meta['n_valid']} / {meta['n_samples']}  "
          f"({100*meta['convergence_rate']:.1f}%)")
    print(f"  θ shape:          {theta.shape}")
    print(f"  y_pred shape:     {y_pred.shape}")
    if npz_path:
        print(f"  Saved to:         {npz_path}")

    # ── Summary statistics ────────────────────────────────────────────────────
    n_b   = DIAG_CFG.n_bprobes
    n_obs = y_pred.shape[1]
    BR    = y_pred[:, :n_b]
    BZ    = y_pred[:, n_b:2*n_b]
    psi   = y_pred[:, 2*n_b:]

    print(f"\nObservation ranges across {meta['n_valid']} valid samples:")
    print(f"  BR  [{BR.min():.3e},  {BR.max():.3e}] T   "
          f"std={BR.std():.3e}")
    print(f"  BZ  [{BZ.min():.3e},  {BZ.max():.3e}] T   "
          f"std={BZ.std():.3e}")
    print(f"  ψ   [{psi.min():.3e}, {psi.max():.3e}] Wb/rad  "
          f"std={psi.std():.3e}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(
        f"Pilot dataset: {meta['n_valid']} samples  |  "
        f"{GRID_SIZE}×{GRID_SIZE} grid  |  θ dim={N_COEFFS}",
        fontsize=12,
    )

    # Panel 1: θ marginal distributions
    ax = axes[0]
    for k in range(N_COEFFS):
        ax.hist(theta[:, k] / 1e6, bins=20, alpha=0.6, label=f"c{k}")
    ax.set_xlabel("coefficient value [MA/m²]")
    ax.set_ylabel("count")
    ax.set_title("Prior samples θ (marginals)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: observation spread per sensor
    ax = axes[1]
    y_std = y_pred.std(axis=0)
    idx   = np.arange(n_obs)
    ax.bar(idx[:2*n_b],  y_std[:2*n_b],  color="C0", label="B-probes (BR+BZ)")
    ax.bar(idx[2*n_b:],  y_std[2*n_b:],  color="C2", label="flux loops")
    ax.axvline(2*n_b - 0.5, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("observation index k")
    ax.set_ylabel("std(y_k) across samples")
    ax.set_title("Observation variability across prior")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 3: I_p proxy — total current varies across prior
    ax = axes[2]
    # Use mean |BR| per sample as a proxy for field strength
    mean_B = np.mean(np.abs(y_pred[:, :2*n_b]), axis=1)
    ax.hist(mean_B, bins=25, color="C1", edgecolor="white", lw=0.5)
    ax.set_xlabel("mean |B| at sensors [T]")
    ax.set_ylabel("count")
    ax.set_title("Distribution of field strength across prior")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    png_path = os.path.join(out_dir, "phase7_dataset_demo.png") \
               if os.path.isdir(out_dir) else "phase7_dataset_demo.png"
    fig.savefig(png_path, dpi=130, bbox_inches="tight")
    print(f"\nSaved plot: {png_path}")
    plt.show()


if __name__ == "__main__":
    main()
