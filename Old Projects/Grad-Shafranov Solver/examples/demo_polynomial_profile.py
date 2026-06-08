"""
demo_polynomial_profile.py

Plots the PolynomialProfile j_phi(psi_bar) for several coefficient choices.
Shows the effect of each coefficient and compares a few physically motivated
profile shapes.

Run from the Grad-Shafranov Solver/ directory:
    python examples/demo_polynomial_profile.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from gs_solver.profiles import PolynomialProfile

psi = np.linspace(0, 1, 500)

# --- Define several profile shapes ---
profiles = {
    "Flat-top  [1e6]":           PolynomialProfile([1e6]),
    "Peaked    [1e6, 0, 1e6]":   PolynomialProfile([1e6, 0.0, 1e6]),
    "Broad     [1e6, 1e6]":      PolynomialProfile([1e6, 1e6]),
    "Hollow    [0, 0, 2e6]":     PolynomialProfile([0.0, 0.0, 2e6]),
    "3-term    [1e6, 5e5, 1e6]": PolynomialProfile([1e6, 5e5, 1e6]),
}

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# --- Left: all profiles overlaid ---
ax = axes[0]
for label, profile in profiles.items():
    jphi = profile.jphi(psi)
    ax.plot(psi, jphi / 1e6, label=label, linewidth=2)

ax.set_xlabel(r"$\bar{\psi}$ (normalized poloidal flux)", fontsize=13)
ax.set_ylabel(r"$j_\varphi$ [MA/m²]", fontsize=13)
ax.set_title("PolynomialProfile shapes", fontsize=14)
ax.legend(fontsize=10)
ax.set_xlim(0, 1)
ax.set_ylim(bottom=0)
ax.axvline(1.0, color="gray", linestyle="--", linewidth=1, label="LCFS (j=0)")
ax.grid(True, alpha=0.3)

# --- Right: single-coefficient sweep to show what each cₖ does ---
ax2 = axes[1]
base_val = 1e6
colors = plt.cm.tab10(np.linspace(0, 1, 5))

for k, color in zip(range(5), colors):
    coeffs = [0.0] * 5
    coeffs[k] = base_val
    p = PolynomialProfile(coeffs)
    jphi = p.jphi(psi)
    ax2.plot(psi, jphi / 1e6, label=f"$c_{k}$ only", color=color, linewidth=2)

ax2.set_xlabel(r"$\bar{\psi}$ (normalized poloidal flux)", fontsize=13)
ax2.set_ylabel(r"$j_\varphi$ [MA/m²]", fontsize=13)
ax2.set_title("Basis shapes: single coefficient $c_k = 10^6$, rest zero", fontsize=14)
ax2.legend(fontsize=10)
ax2.set_xlim(0, 1)
ax2.set_ylim(bottom=0)
ax2.grid(True, alpha=0.3)

plt.tight_layout()

# --- Print the polynomial formula to console ---
print("PolynomialProfile formula:")
print("  j_phi(psi_bar) = (1 - psi_bar) * sum_k c_k * psi_bar^k")
print("  Constraints: j_phi(1) = 0 (hard), j_phi >= 0 (clipped)")
print()
print(f"{'Profile':<35} {'Ip proxy (integral)':<25} {'Peak j [MA/m2]'}")
print("-" * 75)
for label, profile in profiles.items():
    jphi = profile.jphi(psi)
    integral = np.trapezoid(jphi, psi)
    peak = jphi.max() / 1e6
    print(f"{label:<35} {integral/1e6:<25.3f} {peak:.3f}")

outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "../../Plots, Graphs, Results")
outdir = os.path.normpath(outdir)
if os.path.isdir(outdir):
    path = os.path.join(outdir, "polynomial_profile_demo.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"\nSaved to {path}")
else:
    plt.savefig("polynomial_profile_demo.png", dpi=150, bbox_inches="tight")
    print("\nSaved to polynomial_profile_demo.png")

plt.show()
