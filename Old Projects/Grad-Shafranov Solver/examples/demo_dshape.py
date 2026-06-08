"""
demo_dshape.py — Phase 1 sanity check for D-shaped boundary geometry.

Verifies:
  - DShapeBoundary geometric properties (outer/inner midplane, top point)
  - is_inside mask on the default 65x65 ITER-like grid
  - area comparison with ellipse approximation
  - centroid location

Run from the gs_solver/ project root:
    python examples/demo_dshape.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt

from gs_solver import DShapeBoundary, GSConfig, make_grid


def main():
    print("=" * 60)
    print("Phase 1 Demo: D-Shaped Boundary (ITER-like)")
    print("=" * 60)

    bdy = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta= 0.33)
    R_b, Z_b = bdy.boundary_points(512)

    area_computed = bdy.area(n_points=4096)
    area_ellipse  = np.pi * bdy.a ** 2 * bdy.kappa
    R_c, Z_c      = bdy.centroid()

    print(f"\nBoundary        : {bdy}")
    print(f"R range         : [{R_b.min():.3f}, {R_b.max():.3f}] m"
          f"  (expected [{bdy.R0-bdy.a:.3f}, {bdy.R0+bdy.a:.3f}])")
    print(f"Z range         : [{Z_b.min():.3f}, {Z_b.max():.3f}] m"
          f"  (expected [±{bdy.kappa*bdy.a:.3f}])")

    # Top point: R = R0 - a·sin(δ)
    expected_R_top = bdy.R0 - bdy.a * np.sin(bdy.delta)
    idx_top = np.argmax(Z_b)
    print(f"Top R           : {R_b[idx_top]:.4f} m"
          f"  (expected {expected_R_top:.4f} m — inward shift for δ>0)")

    print(f"\nArea (computed) : {area_computed:.4f} m²")
    print(f"Area (ellipse)  : {area_ellipse:.4f} m²")
    print(f"Centroid        : R = {R_c:.4f} m,  Z = {Z_c:.6f} m")

    # Grid
    cfg  = GSConfig()
    grid = make_grid(cfg, boundary=bdy)
    print(f"\nGrid            : {grid}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))

    # Left: boundary geometry
    ax = axes[0]
    ax.plot(R_b, Z_b, "b-", lw=2, label="D-shape boundary")
    ax.fill(R_b, Z_b, alpha=0.12, color="blue")
    ax.plot(bdy.R0, 0, "r+", ms=14, mew=2, label=f"Geometric centre ({bdy.R0}, 0)")
    ax.plot(R_c, Z_c, "g^", ms=9, label=f"Centroid ({R_c:.3f}, {Z_c:.3f})")
    # Mark outer midplane, inner midplane, top
    ax.plot(bdy.R0 + bdy.a, 0, "ko", ms=7, label="Outer midplane")
    ax.plot(bdy.R0 - bdy.a, 0, "ks", ms=7, label="Inner midplane")
    ax.plot(R_b[idx_top], Z_b[idx_top], "m*", ms=11, label="Top point")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    ax.set_title(f"D-Shape  κ={bdy.kappa}, δ={bdy.delta}")
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              bbox_transform=ax.transAxes, framealpha=0.9, borderaxespad=0)
    ax.grid(True, alpha=0.3)

    # Right: mask on grid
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

    plt.tight_layout(rect=[0, 0, 0.85, 1])
    out = "demo_dshape.png"
    plt.savefig(out, dpi=120)
    print(f"\nSaved: {out}")
    plt.show()


if __name__ == "__main__":
    main()
