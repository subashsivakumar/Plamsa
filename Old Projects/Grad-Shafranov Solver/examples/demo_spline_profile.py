"""
demo_spline_profile.py

Phase 4 verification:
  1. Plots several SplineProfile shapes vs a PolynomialProfile baseline
  2. Shows what each individual coefficient controls
  3. Solves the GS equation for different theta vectors and compares equilibria

Run from the Grad-Shafranov Solver/ directory:
    python examples/demo_spline_profile.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from gs_solver.profiles import SplineProfile, PolynomialProfile
from gs_solver import GSConfig, DShapeBoundary, make_grid, FixedBoundaryGSSolver

psi = np.linspace(0, 1, 500)

# ═══════════════════════════════════════════════════════════════════════════════
# Figure 1: SplineProfile shapes vs PolynomialProfile
# ═══════════════════════════════════════════════════════════════════════════════

spline_profiles = {
    "Peaked":   SplineProfile(np.array([2e6, 1.5e6, 1e6, 5e5, 1e5])),
    "Broad":    SplineProfile(np.array([1e6, 1e6, 1e6, 1e6, 1e6])),
    "Hollow":   SplineProfile(np.array([2e5, 5e5, 1e6, 1.5e6, 2e6])),
    "Edge-peaked": SplineProfile(np.array([1e5, 1e5, 5e5, 1.5e6, 2e6])),
    "Core-only": SplineProfile(np.array([2e6, 5e5, 0, 0, 0])),
}

poly_baseline = PolynomialProfile([1e6])  # flat-top polynomial

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

# --- Left: Spline profiles overlaid ---
ax = axes[0]
for label, p in spline_profiles.items():
    ax.plot(psi, p.jphi(psi) / 1e6, label=label, linewidth=2)
ax.plot(psi, poly_baseline.jphi(psi) / 1e6, 'k--', label="Poly [1e6]", linewidth=1.5)
ax.set_xlabel(r"$\bar{\psi}$", fontsize=13)
ax.set_ylabel(r"$j_\varphi$ [MA/m²]", fontsize=13)
ax.set_title("SplineProfile shapes", fontsize=14)
ax.legend(fontsize=9)
ax.set_xlim(0, 1); ax.set_ylim(bottom=0)
ax.grid(True, alpha=0.3)

# --- Middle: Individual basis function contributions ---
ax2 = axes[1]
colors = plt.cm.viridis(np.linspace(0.1, 0.9, 5))
for k, color in zip(range(5), colors):
    coeffs = np.zeros(5)
    coeffs[k] = 1e6
    p = SplineProfile(coeffs)
    ax2.plot(psi, p.jphi(psi) / 1e6, label=f"$c_{k}$ only", color=color, linewidth=2)
ax2.set_xlabel(r"$\bar{\psi}$", fontsize=13)
ax2.set_ylabel(r"$j_\varphi$ [MA/m²]", fontsize=13)
ax2.set_title("Basis: single coeff $= 10^6$, rest zero", fontsize=14)
ax2.legend(fontsize=9)
ax2.set_xlim(0, 1); ax2.set_ylim(bottom=0)
ax2.grid(True, alpha=0.3)

# --- Right: Spline vs Polynomial for similar shapes ---
ax3 = axes[2]
# Try to match a peaked polynomial with a peaked spline
poly_peaked = PolynomialProfile([1e6, 0, 1e6])
spline_peaked = SplineProfile(np.array([2e6, 1.5e6, 1e6, 5e5, 1e5]))
ax3.plot(psi, poly_peaked.jphi(psi) / 1e6, 'b--', label="Poly peaked", linewidth=2)
ax3.plot(psi, spline_peaked.jphi(psi) / 1e6, 'b-', label="Spline peaked", linewidth=2)

poly_flat = PolynomialProfile([1e6])
spline_flat = SplineProfile(np.ones(5) * 1e6)
ax3.plot(psi, poly_flat.jphi(psi) / 1e6, 'r--', label="Poly flat-top", linewidth=2)
ax3.plot(psi, spline_flat.jphi(psi) / 1e6, 'r-', label="Spline flat-ish", linewidth=2)
ax3.set_xlabel(r"$\bar{\psi}$", fontsize=13)
ax3.set_ylabel(r"$j_\varphi$ [MA/m²]", fontsize=13)
ax3.set_title("Spline vs Polynomial comparison", fontsize=14)
ax3.legend(fontsize=9)
ax3.set_xlim(0, 1); ax3.set_ylim(bottom=0)
ax3.grid(True, alpha=0.3)

plt.tight_layout()

outdir = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../../Plots, Graphs, Results"))
if os.path.isdir(outdir):
    fig.savefig(os.path.join(outdir, "spline_profile_shapes.png"),
                dpi=150, bbox_inches="tight")
    print(f"Saved spline_profile_shapes.png to {outdir}")


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 2: Solver sensitivity — different θ → different equilibria
# ═══════════════════════════════════════════════════════════════════════════════

print("\nSolving GS equation for 5 different theta vectors...")
print("=" * 65)

config = GSConfig()
g = config.geometry
boundary = DShapeBoundary(g.R0, g.a, g.kappa, g.delta)
grid = make_grid(config.grid, boundary)

theta_cases = {
    "Peaked":     np.array([2e6, 1.5e6, 1e6, 5e5, 1e5]),
    "Broad":      np.array([1e6, 1e6, 1e6, 1e6, 1e6]),
    "Hollow":     np.array([2e5, 5e5, 1e6, 1.5e6, 2e6]),
    "Core-only":  np.array([2e6, 5e5, 0, 0, 0]),
    "Strong":     np.array([3e6, 2e6, 1.5e6, 1e6, 5e5]),
}

fig2, axes2 = plt.subplots(2, 3, figsize=(16, 10))

# Top row: psi contours for each case
# Bottom left: j_phi profiles, Bottom middle: I_p comparison, Bottom right: psi on midplane

results = {}
for name, theta in theta_cases.items():
    profile = SplineProfile(theta)
    solver = FixedBoundaryGSSolver(grid, profile, config)
    result = solver.solve()
    results[name] = result
    print(f"  {name:<12s}  converged={result.converged}  "
          f"iter={result.n_iter:2d}  I_p={result.I_p:.4e} A  "
          f"t={result.wall_time*1000:.1f} ms")

# Top row: psi contour plots for 3 representative cases
for idx, name in enumerate(["Peaked", "Broad", "Hollow"]):
    ax = axes2[0, idx]
    r = results[name]
    R_1d, Z_1d = grid.R_1d, grid.Z_1d
    psi_plot = r.psi.copy()
    psi_plot[~grid.mask] = np.nan
    cs = ax.contourf(R_1d, Z_1d, psi_plot.T, levels=20, cmap="inferno")
    ax.contour(R_1d, Z_1d, psi_plot.T, levels=10, colors="white", linewidths=0.5)
    ax.set_title(f"{name}\n$I_p$ = {r.I_p:.3e} A", fontsize=12)
    ax.set_xlabel("R [m]"); ax.set_ylabel("Z [m]")
    ax.set_aspect("equal")
    plt.colorbar(cs, ax=ax, label=r"$\psi$ [Wb/rad]", shrink=0.8)

# Bottom left: all j_phi profiles
ax_j = axes2[1, 0]
for name, theta in theta_cases.items():
    p = SplineProfile(theta)
    ax_j.plot(psi, p.jphi(psi) / 1e6, linewidth=2, label=name)
ax_j.set_xlabel(r"$\bar{\psi}$", fontsize=13)
ax_j.set_ylabel(r"$j_\varphi$ [MA/m²]", fontsize=13)
ax_j.set_title("Input profiles", fontsize=12)
ax_j.legend(fontsize=9); ax_j.grid(True, alpha=0.3)
ax_j.set_xlim(0, 1); ax_j.set_ylim(bottom=0)

# Bottom middle: I_p bar chart
ax_ip = axes2[1, 1]
names = list(results.keys())
ips = [results[n].I_p / 1e6 for n in names]
bars = ax_ip.barh(names, ips, color=plt.cm.viridis(np.linspace(0.2, 0.8, len(names))))
ax_ip.set_xlabel("$I_p$ [MA]", fontsize=13)
ax_ip.set_title("Plasma current variation", fontsize=12)
for bar, ip in zip(bars, ips):
    ax_ip.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
               f"{ip:.2f}", va="center", fontsize=10)

# Bottom right: psi along midplane (Z=0) for each case
ax_mid = axes2[1, 2]
iz_mid = np.argmin(np.abs(Z_1d))
for name in theta_cases:
    r = results[name]
    psi_mid = r.psi[:, iz_mid]
    psi_mid_masked = np.where(grid.mask[:, iz_mid], psi_mid, np.nan)
    ax_mid.plot(R_1d, psi_mid_masked, linewidth=2, label=name)
ax_mid.set_xlabel("R [m]", fontsize=13)
ax_mid.set_ylabel(r"$\psi$ [Wb/rad]", fontsize=13)
ax_mid.set_title("Midplane $\\psi$ profile", fontsize=12)
ax_mid.legend(fontsize=9); ax_mid.grid(True, alpha=0.3)

plt.tight_layout()

if os.path.isdir(outdir):
    fig2.savefig(os.path.join(outdir, "spline_solver_sensitivity.png"),
                 dpi=150, bbox_inches="tight")
    print(f"\nSaved spline_solver_sensitivity.png to {outdir}")

print("\n" + "=" * 65)
print("VERIFICATION SUMMARY")
print("=" * 65)
ip_values = [results[n].I_p for n in names]
print(f"  I_p range:  {min(ip_values):.3e} — {max(ip_values):.3e} A")
print(f"  I_p ratio:  {max(ip_values)/min(ip_values):.2f}x")
print(f"  All converged: {all(r.converged for r in results.values())}")
if max(ip_values) / min(ip_values) > 1.5:
    print("  ✓ Forward map is sensitive to theta — good for identifiability")
else:
    print("  ⚠ Forward map shows weak sensitivity — check profile range")

plt.show()
