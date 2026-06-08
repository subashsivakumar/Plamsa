"""phaseB_dshape.py --- D-shaped LCFS extension of the vacuum decay test.

QUESTION
--------
Does the per-SVD-index slope of $\\sigma_k(\\mathcal{T})$ continue to
match $-\\tfrac{1}{2}\\log(1+d/a)$ when the LCFS is non-circular?

The prediction depends on how ``d/a'' is defined for a non-circular
boundary:

  HOMOTHETY offset.  Sensor curve is the LCFS scaled radially from
    the centroid by $(1+d/a)$.  The annular region between LCFS and
    sensor curve is conformally equivalent to a circular annulus of
    ratio $(1+d/a)$, so the conformal modulus is exactly
    $\\log(1+d/a)$ regardless of shape.  Predicted slope: same as
    circular.

  CONSTANT NORMAL offset.  Sensor curve is at distance $d$ measured
    along the outward unit normal at each LCFS point.  For circular
    LCFS this agrees with the homothety case.  For elongated D-shape
    ($\\kappa > 1$ or $\\delta \\ne 0$) it does not.  Any deviation
    from the circular prediction quantifies the shape-dependent
    correction.

We sweep over $\\kappa\\in\\{1.0, 1.3, 1.7, 2.0\\}$ at $\\delta\\!=\\!0$
and over $\\delta\\in\\{0.0, 0.2, 0.4\\}$ at $\\kappa\\!=\\!1.7$, at
device-representative $(R_0, a)$ for ITER.  Result: HOMOTHETY slope
universal across shape; CONSTANT NORMAL offset slope deviates in a
$\\kappa$- and $\\delta$-dependent way, exposing the conformal
modulus of the annular region as the true rate-controlling
quantity.

Outputs go to ``Free Boundary GS Results/phaseB_dshape/``.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "Free Boundary GS Results" / "phaseB_dshape"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phaseB_vacuum_decay import (
    ring_field, fourier_basis, fit_log_slope,
)


# ── D-shape geometry ─────────────────────────────────────────────────────

def dshape_lcfs(R0, a, kappa, delta, M):
    """Standard D-shape parameterisation.

    R(theta) = R0 + a cos(theta + delta sin theta)
    Z(theta) = kappa a sin theta

    Returns (theta, R, Z, ds_dt) with ds_dt the arc-length element per dtheta.
    """
    theta = np.linspace(0.0, 2.0 * np.pi, M, endpoint=False)
    arg = theta + delta * np.sin(theta)
    R = R0 + a * np.cos(arg)
    Z = kappa * a * np.sin(theta)
    dR_dt = -a * np.sin(arg) * (1.0 + delta * np.cos(theta))
    dZ_dt = kappa * a * np.cos(theta)
    ds_dt = np.sqrt(dR_dt * dR_dt + dZ_dt * dZ_dt)
    return theta, R, Z, dR_dt, dZ_dt, ds_dt


def homothety_offset(R0, R_lcfs, Z_lcfs, scale):
    """Sensor curve = LCFS scaled radially from (R0, 0) by `scale`."""
    R_sens = R0 + scale * (R_lcfs - R0)
    Z_sens = scale * Z_lcfs
    return R_sens, Z_sens


def normal_offset(R_lcfs, Z_lcfs, dR_dt, dZ_dt, ds_dt, d):
    """Sensor curve at outward normal distance `d` from LCFS.

    Outward unit normal for counterclockwise parameterisation is
    n = (dZ/dt, -dR/dt) / |dr/dt|.
    """
    nR =  dZ_dt / ds_dt
    nZ = -dR_dt / ds_dt
    return R_lcfs + d * nR, Z_lcfs + d * nZ


# ── Jacobian builder for arbitrary LCFS+sensor curves ───────────────────

def build_jacobian_dshape(R_lcfs, Z_lcfs, ds_dt, theta_lcfs,
                          R_sens, Z_sens, n_modes,
                          sensor_kind="B"):
    """Like build_jacobian() but accepts arbitrary LCFS and sensor curves.

    Each LCFS segment j contributes a unit current ring weighted by
    ds_dt[j] * dtheta (the proper arc-length integration measure).
    """
    M = R_lcfs.size
    dtheta = 2.0 * np.pi / M
    weight = ds_dt * dtheta                       # (M,)

    RR_obs = R_sens[:, None]                       # (n_sens, 1)
    ZZ_obs = Z_sens[:, None]
    RR_src = R_lcfs[None, :]                       # (1, M)
    ZZ_src = Z_lcfs[None, :]

    if sensor_kind == "B":
        B_R, B_Z = ring_field(RR_src, ZZ_src, RR_obs, ZZ_obs)
        G = np.vstack([B_R * weight[None, :], B_Z * weight[None, :]])
    elif sensor_kind == "flux":
        from phaseB_vacuum_decay import ring_psi
        psi = ring_psi(RR_src, ZZ_src, RR_obs, ZZ_obs)
        G = psi * weight[None, :]
    else:
        raise ValueError(sensor_kind)

    Phi, midx = fourier_basis(theta_lcfs, n_modes)
    return G @ Phi, midx


# ── Build sensors as a uniform ring around (R0, 0) at radius a + d ─────

def circular_sensors(R0, r_eff, n_sens):
    theta = np.linspace(0.0, 2.0 * np.pi, n_sens, endpoint=False)
    return R0 + r_eff * np.cos(theta), r_eff * np.sin(theta)


# ── experiment ────────────────────────────────────────────────────────────

# Device-representative geometry (ITER-class):
R0_DEFAULT     = 6.20
A_DEFAULT      = 2.00
D_OVER_A       = 0.20
M_DEFAULT      = 512
N_MODES        = 40
N_SENS_RING    = 96

KAPPA_SWEEP    = [1.0, 1.3, 1.7, 2.0]
DELTA_FIXED    = 0.0
DELTA_SWEEP    = [0.0, 0.2, 0.4]
KAPPA_FIXED    = 1.7


def run_one(R0, a, kappa, delta, d_over_a, offset_type, n_sens=N_SENS_RING):
    """Build LCFS, sensor curve, Jacobian, return measured B-slope."""
    d = d_over_a * a
    theta, R_l, Z_l, dR_dt, dZ_dt, ds_dt = dshape_lcfs(
        R0, a, kappa, delta, M_DEFAULT,
    )
    if offset_type == "homothety":
        R_s_curve, Z_s_curve = homothety_offset(R0, R_l, Z_l, 1.0 + d_over_a)
    elif offset_type == "normal":
        R_s_curve, Z_s_curve = normal_offset(R_l, Z_l, dR_dt, dZ_dt, ds_dt, d)
    else:
        raise ValueError(offset_type)

    # Sample n_sens sensors uniformly in theta along the sensor curve
    idx_sub = np.linspace(0, M_DEFAULT, n_sens, endpoint=False).astype(int)
    R_sens = R_s_curve[idx_sub]
    Z_sens = Z_s_curve[idx_sub]

    J_B, _ = build_jacobian_dshape(R_l, Z_l, ds_dt, theta,
                                    R_sens, Z_sens, N_MODES,
                                    sensor_kind="B")
    sig_B = np.linalg.svd(J_B, compute_uv=False)
    idx_B = np.arange(len(sig_B))
    slope_B, _ = fit_log_slope(idx_B, sig_B)
    return slope_B, sig_B


def main():
    print("=" * 78)
    print(" Phase B'''  ---  D-shape LCFS extension")
    print("=" * 78)
    print(f"  Base geometry: R0={R0_DEFAULT}, a={A_DEFAULT}, d/a={D_OVER_A}")
    print(f"  Sweep 1:  kappa in {KAPPA_SWEEP},  delta = {DELTA_FIXED}")
    print(f"  Sweep 2:  delta in {DELTA_SWEEP},  kappa = {KAPPA_FIXED}")
    print()

    slope_pred = -0.5 * np.log(1.0 + D_OVER_A)
    print(f"  Predicted slope (circular law): {slope_pred:+.4f}")
    print()

    # ── Sweep 1: kappa at delta=0 ──────────────────────────────────────
    print(f"  Sweep 1  --  vary kappa, delta = {DELTA_FIXED}")
    s1 = []
    for kappa in KAPPA_SWEEP:
        t0 = time.perf_counter()
        slp_hom, _ = run_one(R0_DEFAULT, A_DEFAULT, kappa, DELTA_FIXED,
                              D_OVER_A, "homothety")
        slp_nor, _ = run_one(R0_DEFAULT, A_DEFAULT, kappa, DELTA_FIXED,
                              D_OVER_A, "normal")
        dt = time.perf_counter() - t0
        print(f"     kappa={kappa:.2f}  ({dt*1000:.0f} ms):  "
              f"homothety slope = {slp_hom:+.4f} (ratio {slp_hom/slope_pred:.4f})    "
              f"normal slope = {slp_nor:+.4f} (ratio {slp_nor/slope_pred:.4f})")
        s1.append(dict(kappa=kappa, delta=DELTA_FIXED,
                        slope_hom=slp_hom, slope_nor=slp_nor))
    print()

    # ── Sweep 2: delta at kappa=1.7 ────────────────────────────────────
    print(f"  Sweep 2  --  vary delta, kappa = {KAPPA_FIXED}")
    s2 = []
    for delta in DELTA_SWEEP:
        t0 = time.perf_counter()
        slp_hom, _ = run_one(R0_DEFAULT, A_DEFAULT, KAPPA_FIXED, delta,
                              D_OVER_A, "homothety")
        slp_nor, _ = run_one(R0_DEFAULT, A_DEFAULT, KAPPA_FIXED, delta,
                              D_OVER_A, "normal")
        dt = time.perf_counter() - t0
        print(f"     delta={delta:.2f}  ({dt*1000:.0f} ms):  "
              f"homothety slope = {slp_hom:+.4f} (ratio {slp_hom/slope_pred:.4f})    "
              f"normal slope = {slp_nor:+.4f} (ratio {slp_nor/slope_pred:.4f})")
        s2.append(dict(kappa=KAPPA_FIXED, delta=delta,
                        slope_hom=slp_hom, slope_nor=slp_nor))
    print()

    # ── Plot ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

    # Left panel: vary kappa
    ax = axes[0]
    xs = [r["kappa"] for r in s1]
    ys_h = [r["slope_hom"] / slope_pred for r in s1]
    ys_n = [r["slope_nor"] / slope_pred for r in s1]
    ax.axhline(1.0, color="k", linewidth=2, label="circular prediction = 1")
    ax.plot(xs, ys_h, "o-", color="tab:blue", markersize=12,
            markeredgecolor="black", markeredgewidth=0.6,
            label="homothety offset")
    ax.plot(xs, ys_n, "s-", color="tab:red", markersize=12,
            markeredgecolor="black", markeredgewidth=0.6,
            label="constant normal offset")
    ax.set_xlabel(r"elongation $\kappa$")
    ax.set_ylabel("measured slope / predicted slope")
    ax.set_title(fr"Sweep 1: $\kappa$ varied, $\delta={DELTA_FIXED}$")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Right panel: vary delta
    ax = axes[1]
    xs = [r["delta"] for r in s2]
    ys_h = [r["slope_hom"] / slope_pred for r in s2]
    ys_n = [r["slope_nor"] / slope_pred for r in s2]
    ax.axhline(1.0, color="k", linewidth=2, label="circular prediction = 1")
    ax.plot(xs, ys_h, "o-", color="tab:blue", markersize=12,
            markeredgecolor="black", markeredgewidth=0.6,
            label="homothety offset")
    ax.plot(xs, ys_n, "s-", color="tab:red", markersize=12,
            markeredgecolor="black", markeredgewidth=0.6,
            label="constant normal offset")
    ax.set_xlabel(r"triangularity $\delta$")
    ax.set_ylabel("measured slope / predicted slope")
    ax.set_title(fr"Sweep 2: $\delta$ varied, $\kappa={KAPPA_FIXED}$")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        r"Phase B'''   ---   D-shape LCFS rate constant"
        r"   (ITER-class $R_0=6.2,\;a=2.0,\;d/a=0.2$)",
        fontsize=12,
    )
    fig.tight_layout()
    fname = OUT_DIR / "phaseBppp_dshape_sweep.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── Geometry visualisation: show three D-shapes + their normal offsets
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, kappa in zip(axes, [1.0, 1.7, 2.0]):
        theta, R_l, Z_l, dR_dt, dZ_dt, ds_dt = dshape_lcfs(
            R0_DEFAULT, A_DEFAULT, kappa, 0.33, M_DEFAULT,
        )
        R_h, Z_h = homothety_offset(R0_DEFAULT, R_l, Z_l, 1.2)
        R_n, Z_n = normal_offset(R_l, Z_l, dR_dt, dZ_dt, ds_dt, 0.2 * A_DEFAULT)
        ax.plot(np.append(R_l, R_l[0]), np.append(Z_l, Z_l[0]),
                "k-", linewidth=2, label="LCFS")
        ax.plot(np.append(R_h, R_h[0]), np.append(Z_h, Z_h[0]),
                "b--", linewidth=1.4, label="homothety offset")
        ax.plot(np.append(R_n, R_n[0]), np.append(Z_n, Z_n[0]),
                "r:", linewidth=1.6, label="constant normal offset")
        ax.set_aspect("equal")
        ax.set_xlabel("R [m]")
        ax.set_ylabel("Z [m]")
        ax.set_title(fr"$\kappa={kappa:.1f}$, $\delta=0.33$")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        r"D-shape geometry --- LCFS, homothety offset, and constant "
        r"normal offset overlay",
        fontsize=12,
    )
    fig.tight_layout()
    fname = OUT_DIR / "phaseBppp_geometry.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── save raw ──────────────────────────────────────────────────────
    np.savez(
        OUT_DIR / "phaseBppp_results.npz",
        kappa_sweep   = np.array([r["kappa"]      for r in s1]),
        delta_sweep   = np.array([r["delta"]      for r in s2]),
        slope_hom_k   = np.array([r["slope_hom"]  for r in s1]),
        slope_nor_k   = np.array([r["slope_nor"]  for r in s1]),
        slope_hom_d   = np.array([r["slope_hom"]  for r in s2]),
        slope_nor_d   = np.array([r["slope_nor"]  for r in s2]),
        slope_pred    = slope_pred,
        R0=R0_DEFAULT, a=A_DEFAULT, d_over_a=D_OVER_A,
    )
    print(f"  Saved {(OUT_DIR / 'phaseBppp_results.npz').relative_to(ROOT)}")

    # ── verdict ──────────────────────────────────────────────────────
    print()
    print("─" * 78)
    print(" PHASE B''' VERDICT  (D-shape LCFS)")
    print("─" * 78)
    hom_max_dev = max(
        max(abs(r["slope_hom"]/slope_pred - 1) for r in s1),
        max(abs(r["slope_hom"]/slope_pred - 1) for r in s2),
    ) * 100
    nor_max_dev = max(
        max(abs(r["slope_nor"]/slope_pred - 1) for r in s1),
        max(abs(r["slope_nor"]/slope_pred - 1) for r in s2),
    ) * 100
    print(f"   Homothety offset:  max deviation from circular law = "
          f"{hom_max_dev:.2f}%")
    print(f"   Normal    offset:  max deviation from circular law = "
          f"{nor_max_dev:.2f}%")
    print()
    if hom_max_dev < 1.0:
        print("   ✓  Homothety: rate is shape-universal under similarity scaling.")
        print("      Confirms conformal-modulus interpretation: similar")
        print("      shapes share the same modulus log(1+d/a).")
    else:
        print(f"   ⚠  Homothety: {hom_max_dev:.2f}% deviation --- investigate.")
    print()
    if nor_max_dev > 5.0:
        print(f"   FINDING.  Normal offset deviates by up to {nor_max_dev:.1f}%")
        print("      from the circular prediction.  The rate constant for")
        print("      a constant-d sensor wall depends on LCFS shape ---")
        print("      this is the shape-dependent conformal-modulus")
        print("      correction predicted in Chapter 5 of the thesis.")
    elif nor_max_dev > 1.0:
        print(f"   Mild shape dependence under normal offset "
              f"({nor_max_dev:.2f}%).")
    else:
        print("   ✓  Normal offset also gives circular rate within 1% ---")
        print("      shape-universal even for the physically relevant offset.")
    print("─" * 78)


if __name__ == "__main__":
    main()
