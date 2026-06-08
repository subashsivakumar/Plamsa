"""chapter5_cr_floor.py --- Cramer-Rao floor + two-ceiling analysis.

For each of MAST-U, DIII-D, ITER:
  1. Compute the Cramer-Rao standard deviation on each stiff Fisher
     eigendirection from the eigenvalues of Section 7
     (tab:eigenvalues): 1 / sqrt(lambda_k).
  2. Compute the geometric effective rank r_geom (in poloidal-mode
     count) under both the circular d/a formula and the
     conformal-modulus refinement 2 pi d / L_perim for an elliptical
     LCFS.
  3. Identify the binding constraint --- parameterization (K=4) vs
     geometry (r_geom) --- for each device.

This script supports Section 9.12 of the free-boundary progress
report.  All Fisher eigenvalues are read directly from the report's
tab:eigenvalues entry (no FreeGS solve required), so the script
takes about a second to run.
"""
from __future__ import annotations
import numpy as np
from scipy.special import ellipe


# ── Fisher eigenvalues from Section 7 (tab:eigenvalues) ──────────────────

FISHER = {
    "MAST-U": dict(lam1=1.45e4, lam2=3.15e-5),
    "DIII-D": dict(lam1=1.52e5, lam2=7.52e3),
    "ITER":   dict(lam1=1.26e4, lam2=4.02e1),
}

# Device geometry from tab:device-params
GEOM = {
    "MAST-U": dict(R0=0.85, a=0.65, kappa=2.0, delta=0.45),
    "DIII-D": dict(R0=1.67, a=0.67, kappa=1.8, delta=0.50),
    "ITER":   dict(R0=6.20, a=2.00, kappa=1.7, delta=0.33),
}

# Representative d/a per device (LCFS-to-wall, set by vessel
# clearance; conservative defaults consistent with the wall
# placement of free_boundary_gs/sensors.py).
DA = {"MAST-U": 0.20, "DIII-D": 0.25, "ITER": 0.30}

K_PARAM = 4         # dim of the ConstrainPaxisIp parameter vector
ETA     = 1e-2      # relative noise floor; matches sigma_rel in
                    # eq:noise-relative (Section 4.4)


# ── helpers ──────────────────────────────────────────────────────────────

def ellipse_perim(a: float, kappa: float) -> float:
    """Perimeter of an ellipse with semi-axes (a, kappa a).

    L = 4 kappa a E(m) with m = 1 - 1/kappa^2 (scipy parameter).
    Reduces to 2 pi a for kappa=1.
    """
    if kappa <= 1.0:
        return 2.0 * np.pi * a
    m = 1.0 - 1.0 / (kappa * kappa)
    return 4.0 * kappa * a * float(ellipe(m))


def r_geom_circular(d_over_a: float, eta: float) -> int:
    """r_geom (poloidal modes) via eq:geom-rank: log(1/eta)/log(1+d/a)."""
    return int(np.floor(np.log(1.0 / eta) / np.log(1.0 + d_over_a)))


def r_geom_modulus(d_over_a: float, a: float, kappa: float, eta: float) -> int:
    """r_geom under the conformal-modulus refinement (eq:rate-modulus).

    Per-mode rate is 2 pi d / L_perim with L_perim the elliptical
    perimeter; r_geom = log(1/eta) / (2 pi d / L_perim).
    """
    d = d_over_a * a
    L = ellipse_perim(a, kappa)
    modulus = 2.0 * np.pi * d / L
    return int(np.floor(np.log(1.0 / eta) / modulus))


# ── output ───────────────────────────────────────────────────────────────

def main():
    print("=" * 78)
    print(" Chapter 5  --  Cramer-Rao floors and the two-ceiling structure")
    print("=" * 78)
    print(f"  Prior:   c_0 = 0.3 * theta_ref per parameter (Section 7)")
    print(f"  Noise:   sigma_rel = {ETA:.2e} (eq:noise-relative)")
    print()

    # ── CR floors on stiff modes ──────────────────────────────────────
    print(" CR standard deviations on stiff Fisher eigendirections")
    print(" (lambda_k^(-1/2) in normalized units; smaller = tighter)")
    print("-" * 78)
    print(f"{'Device':<10}{'lambda_1':>14}{'lambda_2':>14}"
          f"{'sigma_CR(v_1)':>16}{'sigma_CR(v_2)':>16}")
    print("-" * 78)
    for d, f in FISHER.items():
        cr1 = 1.0 / np.sqrt(f['lam1'])
        cr2 = 1.0 / np.sqrt(f['lam2'])
        print(f"{d:<10}{f['lam1']:>14.3e}{f['lam2']:>14.3e}"
              f"{cr1:>16.3e}{cr2:>16.3e}")
    print()

    # ── two ceilings ────────────────────────────────────────────────────
    print(" Two ceilings on Fisher rank at eta = 1% (poloidal-mode count)")
    print("-" * 78)
    print(f"{'Device':<10}{'kappa':>8}{'d/a':>8}"
          f"{'r_geom (circ)':>16}{'r_geom (modulus)':>20}{'bonus':>9}")
    print("-" * 78)
    rows = []
    for d in FISHER:
        g  = GEOM[d]
        da = DA[d]
        r_c = r_geom_circular(da, ETA)
        r_m = r_geom_modulus(da, g['a'], g['kappa'], ETA)
        bonus = (r_m - r_c) / r_c * 100.0
        rows.append((d, g['kappa'], da, r_c, r_m, bonus))
        print(f"{d:<10}{g['kappa']:>8.2f}{da:>8.2f}"
              f"{r_c:>16d}{r_m:>20d}{bonus:>8.0f}%")
    print()

    # ── binding regime ──────────────────────────────────────────────────
    print(f" Binding constraint with K = {K_PARAM} parameterization")
    print("-" * 78)
    for name, kappa, da, r_c, r_m, bonus in rows:
        if K_PARAM < r_m:
            regime = (f"PARAMETERIZATION-bound "
                      f"(K={K_PARAM} << r_geom={r_m})")
        else:
            regime = (f"GEOMETRY-bound "
                      f"(r_geom={r_m} <= K={K_PARAM})")
        print(f"   {name:<10} {regime}")
    print()

    # ── interpretation ─────────────────────────────────────────────────
    print("=" * 78)
    print(" Interpretation")
    print("=" * 78)
    print(" - All three devices have K=4 << r_geom (modulus), so the")
    print("   rank-2 ceiling observed in tab:eigenvalues is set by the")
    print("   PARAMETERIZATION choice, not by the wall geometry.")
    print(" - At a richer parameterization with K of order 20-40, the")
    print("   binding constraint would switch to GEOMETRY-bound, and")
    print("   the rank would saturate at r_geom rather than K.")
    print(" - CR floors on the stiff modes (above) are the tightest")
    print("   posterior standard deviations any estimator (classical or")
    print("   surrogate-based) can achieve.  Surrogates that report")
    print("   tighter posteriors are mis-specified or under-trained.")


if __name__ == "__main__":
    main()
