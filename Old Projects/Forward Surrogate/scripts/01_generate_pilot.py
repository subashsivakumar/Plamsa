"""Phase 9 pilot dataset generation.

Generates ~3340 valid (θ, y) pairs by running the GS solver on
prior-drawn SplineProfile parameter vectors at K=5 on a 48×48
D-shape ITER-like grid.

Output
------
``Forward Surrogate/data/pilot.npz`` — keys: theta, y_pred, converged_mask
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

# Importable hooks — Forward Surrogate / Grad-Shafranov Solver
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Forward Surrogate"))
sys.path.insert(0, str(ROOT / "Grad-Shafranov Solver"))

from gs_solver.geometry    import DShapeBoundary
from gs_solver.grids       import RectangularGrid
from gs_solver.config      import DiagnosticConfig, SolverConfig, DatasetConfig
from gs_solver.profiles    import SplineProfile
from gs_solver.solver      import FixedBoundaryGSSolver
from gs_solver.diagnostics import SensorLayout, DiagnosticOperator
from gs_solver.dataset     import PriorSpec, SyntheticDatasetGenerator


def main():
    K = 5
    grid_size = 48
    n_bprobes = 12
    n_flux_loops = 8
    n_request = 11_000                                 # Tier 1 upgrade: bigger pilot
    target_valid = 10_000                              # 60/20/20 → 6000/2000/2000

    output_path = ROOT / "Forward Surrogate" / "data" / "pilot.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Phase 9 pilot generation — target ≥ {target_valid} valid samples.")

    bdy  = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
    grid = RectangularGrid(grid_size, grid_size,
                           R_min=3.5, R_max=9.0, Z_min=-4.0, Z_max=4.0)
    grid.attach_boundary(bdy)

    profile = SplineProfile(np.linspace(1.5e6, 0.3e6, K))
    solver_cfg = SolverConfig(tol=1e-5, max_iter=80, relaxation=0.5)

    # Seed equilibrium for sensor layout (must be a converged equilibrium)
    seed_solver = FixedBoundaryGSSolver(grid, SplineProfile(np.linspace(1.5e6, 0.3e6, K)),
                                         solver_cfg)
    seed_result = seed_solver.solve()
    assert seed_result.converged, "Seed solve failed."

    diag_cfg = DiagnosticConfig(
        n_bprobes=n_bprobes, n_flux_loops=n_flux_loops,
        probe_psinorm=0.85,
        noise_level=0.01, noise_floor_B=1e-4, noise_floor_psi=1e-3,
    )
    layout = SensorLayout.default_layout(diag_cfg, bdy, seed_result)
    diag_op = DiagnosticOperator(layout, grid)
    print(f"Sensor layout: {layout.n_sensors} sensors "
          f"({n_bprobes} B-probes × 2 = {2 * n_bprobes} BR/BZ channels "
          f"+ {n_flux_loops} flux-loop channels) → m = {diag_op.n_obs}.")

    prior = PriorSpec.default_prior(n_coeffs=K)
    dataset_cfg = DatasetConfig(n_samples_pilot=n_request, n_samples_main=n_request,
                                seed=42)

    gen = SyntheticDatasetGenerator(
        grid=grid, boundary=bdy, profile=profile,
        solver_cfg=solver_cfg, diagnostic_op=diag_op,
        prior=prior, dataset_cfg=dataset_cfg,
    )

    t0 = time.perf_counter()
    out = gen.generate(n_samples=n_request, seed=0,
                       output_path=str(output_path), verbose=True)
    elapsed = time.perf_counter() - t0

    n_valid = out["metadata"]["n_valid"]
    rate    = out["metadata"]["convergence_rate"]
    print(f"\nDone in {elapsed:.1f}s — {n_valid} valid samples "
          f"(convergence rate {rate * 100:.1f}%).")
    print(f"Wrote: {output_path}")
    if n_valid < target_valid:
        print(f"\nWARNING: only {n_valid} valid samples, below target "
              f"{target_valid}. Subsequent surrogate fits will use a smaller "
              "split than expected.")
    return out


if __name__ == "__main__":
    main()
