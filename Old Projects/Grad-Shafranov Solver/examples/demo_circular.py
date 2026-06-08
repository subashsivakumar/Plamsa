"""
demo_circular.py — Phase 1 sanity check for circular boundary geometry.

Verifies:
  - CircularBoundary boundary_points
  - is_inside mask on a 65x65 grid
  - area vs analytic π·r² comparison
  - centroid location

Run from the gs_solver/ project root:
    python examples/demo_circular.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt

from gs_solver import CircularBoundary, RectangularGrid, GSConfig


def main():
    print("=" * 60)
    print("Phase 1 Demo: Circular Boundary")
    print("=" * 60)

    bdy = CircularBoundary(R0=6.2, r_minor=2.0)
    R_b, Z_b = bdy.boundary_points(512)

    area_computed = bdy.area(n_points=4096)
    area_analytic = np.pi * bdy.r_minor ** 2
    R_c, Z_c = bdy.centroid()

    print(f"\nBoundary   : {bdy}")
    print(f"Area       : {area_computed:.4f} m²  (analytic: {area_analytic:.4f} m²)"
          f"  error: {abs(area_computed - area_analytic)/area_analytic*100:.4f}%")
    print(f"Centroid   : R = {R_c:.6f} m  (expected {bdy.R0})")
    print(f"             Z = {Z_c:.6f} m  (expected 0.0)")

    # Grid
    cfg = GSConfig()
    grid = RectangularGrid(cfg.grid.nr, cfg.grid.nz,
                           cfg.grid.R_min, cfg.grid.R_max,
                           cfg.grid.Z_min, cfg.grid.Z_max)
    grid.attach_boundary(bdy)

    print(f"\nGrid       : {grid}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Left: boundary curve
    ax = axes[0]
    ax.plot(R_b, Z_b, "b-", lw=2)
    ax.fill(R_b, Z_b, alpha=0.15, color="blue")
    ax.plot(bdy.R0, 0, "r+", ms=12, mew=2, label=f"Centre ({bdy.R0}, 0)")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    ax.set_title("Circular Boundary Curve")
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Right: interior mask on grid
    ax = axes[1]
    ax.pcolormesh(grid.RR, grid.ZZ, grid.mask.astype(float),
                  cmap="Blues", vmin=0, vmax=1, shading="nearest")
    ax.plot(R_b, Z_b, "k-", lw=1.5, label="Boundary")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    ax.set_title(f"Interior Mask  ({cfg.grid.nr}×{cfg.grid.nz})\n"
                 f"{grid.n_interior} interior pts  ({grid.fill_fraction*100:.1f}%)")
    ax.set_aspect("equal")
    ax.legend()

    plt.tight_layout()
    out = "demo_circular.png"
    plt.savefig(out, dpi=120)
    print(f"\nSaved: {out}")
    plt.show()


if __name__ == "__main__":
    main()
