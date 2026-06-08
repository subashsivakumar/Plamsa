"""phaseB_multidevice.py --- multi-device extension of the vacuum decay test.

QUESTION
--------
Does the per-SVD-index slope of $\\sigma_k(\\mathcal{T})$ match
$-\\tfrac{1}{2}\\log(1+d/a)$ across machine geometries spanning a
$2.4\\times$ range of aspect ratio $\\varepsilon = a/R_0$?

The prediction (Proposition 9.2 of the progress report) says the slope
depends ONLY on the gap-to-radius ratio $d/a$, with $\\varepsilon$
entering only the slowly-varying prefactor $P(n)$.  This script tests
that claim empirically.

DEVICES TESTED (R_0, a from the existing free_boundary_gs configs)
------------------------------------------------------------------
    MAST-U   R_0=0.85, a=0.65   ->  eps=0.765   (spherical)
    DIII-D   R_0=1.67, a=0.67   ->  eps=0.401   (conventional)
    ITER     R_0=6.20, a=2.00   ->  eps=0.323   (reactor-class)

For each device we run the Phase-B setup at d/a in {0.05, 0.10, 0.20,
0.50}, giving 12 (device, d/a) measurements.  Each measurement reports:
    - measured B-sensor SVD-index slope
    - measured flux-loop SVD-index slope
    - predicted slope -0.5 log(1+d/a)
    - ratio measured/predicted

The headline plot is "slope vs d/a, color-coded by device" --- all 12
points should sit on the predicted black curve.  Universality of the
rate (despite three different aspect ratios) is the claim under test.

Outputs go to ``Free Boundary GS Results/phaseB_multidevice/``.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "Free Boundary GS Results" / "phaseB_multidevice"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Import infrastructure from the single-geometry Phase B script
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phaseB_vacuum_decay import build_jacobian, fit_log_slope


# ── device-representative geometries (R0, a) in meters ────────────────────

DEVICES = [
    ("MAST-U", 0.85, 0.65),   # eps = 0.765 (spherical)
    ("DIII-D", 1.67, 0.67),   # eps = 0.401 (conventional)
    ("ITER",   6.20, 2.00),   # eps = 0.323 (reactor-class)
]
# d/a sweep is capped at 0.20 because MAST-U's tight aspect ratio
# (R0=0.85, a=0.65 => R0-a=0.20m of inboard space) means d/a > ~0.30
# puts the sensor ring beyond the symmetry axis (a+d > R0).  Within
# this restricted sweep, the geometry is physically valid on every
# device, and the slope/log(1+d/a) test is well-conditioned.
DA_RATIOS = [0.05, 0.10, 0.15, 0.20]

M_DEFAULT  = 512
N_MODES    = 40
N_SENS     = 96

COLORS  = {"MAST-U": "tab:red",   "DIII-D": "tab:blue",  "ITER": "tab:green"}
MARKERS = {"MAST-U": "o",         "DIII-D": "s",         "ITER": "^"}


# ── experiment driver ────────────────────────────────────────────────────

def main():
    print("=" * 76)
    print(" Phase B'  ---  Multi-device vacuum decay test")
    print("=" * 76)
    print(f"  Discretisation:  M={M_DEFAULT}, N_modes={N_MODES}, N_sens={N_SENS}")
    print()

    results = []
    for name, R0, a in DEVICES:
        eps = a / R0
        print(f"  [{name}]   R0={R0:.2f} m,  a={a:.2f} m,  "
              f"ε=a/R0={eps:.3f}")
        for da in DA_RATIOS:
            d = da * a
            t0 = time.perf_counter()
            J_B, _ = build_jacobian(R0, a, d, M=M_DEFAULT,
                                    n_modes=N_MODES, n_sens=N_SENS,
                                    sensor_kind="B")
            J_f, _ = build_jacobian(R0, a, d, M=M_DEFAULT,
                                    n_modes=N_MODES, n_sens=N_SENS,
                                    sensor_kind="flux")
            sig_B = np.linalg.svd(J_B, compute_uv=False)
            sig_f = np.linalg.svd(J_f, compute_uv=False)
            dt = time.perf_counter() - t0

            slope_pred_n   = -np.log(1.0 + da)
            slope_pred_svd =  0.5 * slope_pred_n
            idx_B = np.arange(len(sig_B))
            idx_f = np.arange(len(sig_f))
            slp_B, _ = fit_log_slope(idx_B, sig_B)
            slp_f, _ = fit_log_slope(idx_f, sig_f)

            print(f"     d/a={da:.2f}  ({dt*1000:.0f} ms):   "
                  f"B-slope={slp_B:+.4f}  (pred={slope_pred_svd:+.4f}, "
                  f"ratio={slp_B/slope_pred_svd:.4f})   "
                  f"f-slope={slp_f:+.4f}  (ratio={slp_f/slope_pred_svd:.3f})")

            results.append(dict(
                device=name, R0=R0, a=a, eps=eps,
                d_over_a=da,
                slope_pred_n=slope_pred_n,
                slope_pred_svd=slope_pred_svd,
                slope_B=slp_B, slope_f=slp_f,
                sig_B=sig_B, sig_f=sig_f,
            ))
        print()

    # ── Figure 1: slope vs d/a, three devices on each panel ─────────────
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    da_dense  = np.linspace(0.0, 0.6, 200)

    for ax, key, kind in [(axes[0], "slope_B", "B-field sensors"),
                          (axes[1], "slope_f", "Flux loops")]:
        ax.plot(da_dense, -0.5 * np.log(1 + da_dense),
                'k-', linewidth=2.2,
                label=r"predicted: $-0.5\,\log(1+d/a)$", alpha=0.85)
        for name, _, _ in DEVICES:
            xs = [r["d_over_a"] for r in results if r["device"] == name]
            ys = [r[key]        for r in results if r["device"] == name]
            eps_label = next(r["eps"] for r in results if r["device"] == name)
            ax.plot(xs, ys, MARKERS[name], color=COLORS[name],
                    markersize=13,
                    label=fr"{name} ($\varepsilon$={eps_label:.3f})",
                    markeredgecolor="black", markeredgewidth=0.6)
        ax.set_xlabel(r"$d/a$")
        ax.set_ylabel("log-slope per SVD index")
        ax.set_title(kind)
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Phase B'  ---  Multi-device vacuum decay rate "
        "(MAST-U / DIII-D / ITER)",
        fontsize=12,
    )
    fig.tight_layout()
    fname = OUT_DIR / "phaseBprime_slope_multidevice.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── Figure 2: ratio (measured/predicted) vs aspect ratio ────────────
    fig, ax = plt.subplots(1, 1, figsize=(7.5, 5))
    eps_axis = np.array([0.0, 1.0])
    ax.axhline(1.0, color="k", linewidth=2.0,
               label="theorem: ratio = 1")
    for name, _, _ in DEVICES:
        for da in DA_RATIOS:
            r = next(rr for rr in results
                     if rr["device"] == name
                     and np.isclose(rr["d_over_a"], da))
            ax.plot(r["eps"], r["slope_B"]/r["slope_pred_svd"],
                    MARKERS[name], color=COLORS[name],
                    markersize=14, markeredgecolor="black",
                    markeredgewidth=0.6, alpha=0.85)
    # legend entries
    from matplotlib.lines import Line2D
    handles = [Line2D([0],[0], marker=MARKERS[n], color=COLORS[n],
                      linestyle="", markersize=12,
                      markeredgecolor="black", markeredgewidth=0.6,
                      label=fr"{n}  ($\varepsilon$={a/R0:.3f})")
               for n,R0,a in DEVICES]
    handles.append(Line2D([0],[0], color="k", linewidth=2.0,
                          label="theorem: ratio = 1"))
    ax.legend(handles=handles, loc="lower right")
    ax.set_xlim(0.2, 0.85)
    ax.set_ylim(0.97, 1.03)
    ax.set_xlabel(r"aspect ratio  $\varepsilon = a/R_0$")
    ax.set_ylabel("measured B-slope / predicted slope")
    ax.set_title("Phase B'  ---  Universality of the geometric rate constant")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fname = OUT_DIR / "phaseBprime_ratio_vs_eps.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── Figure 3: full spectra at one d/a, three devices superimposed ──
    target_da = 0.20
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    for ax, key, kind in [(axes[0], "sig_B", "B-field sensors"),
                          (axes[1], "sig_f", "Flux loops")]:
        for r in results:
            if not np.isclose(r["d_over_a"], target_da):
                continue
            sig = r[key]
            idx = np.arange(len(sig))
            ax.semilogy(
                idx, sig / sig[0],
                MARKERS[r["device"]] + "-",
                color=COLORS[r["device"]], markersize=4,
                label=fr"{r['device']} ($\varepsilon$={r['eps']:.3f})",
            )
        slope_p = -0.5 * np.log(1 + target_da)
        idx_p   = np.arange(80)
        anchor  = 1
        first   = next(r for r in results
                       if np.isclose(r["d_over_a"], target_da))
        s0      = first[key]
        ax.semilogy(
            idx_p,
            np.exp(slope_p * (idx_p - anchor)) * (s0[anchor]/s0[0]),
            'k--', alpha=0.7, linewidth=1.3, label="predicted",
        )
        ax.set_xlabel("SVD index $k$")
        ax.set_ylabel(r"$\sigma_k / \sigma_0$")
        ax.set_title(fr"{kind}   ($d/a={target_da}$)")
        ax.legend(loc="lower left", fontsize=8)
        ax.grid(True, alpha=0.3, which="both")
        ax.set_ylim(1e-16, 5)

    fig.suptitle(
        f"Phase B'  ---  Singular-value spectra at $d/a={target_da}$, "
        f"three devices",
        fontsize=12,
    )
    fig.tight_layout()
    fname = OUT_DIR / "phaseBprime_spectra_at_da020.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── save raw arrays ────────────────────────────────────────────────
    np.savez(
        OUT_DIR / "phaseBprime_results.npz",
        device     = np.array([r["device"]         for r in results]),
        R0         = np.array([r["R0"]             for r in results]),
        a          = np.array([r["a"]              for r in results]),
        eps        = np.array([r["eps"]            for r in results]),
        d_over_a   = np.array([r["d_over_a"]       for r in results]),
        slope_pred = np.array([r["slope_pred_svd"] for r in results]),
        slope_B    = np.array([r["slope_B"]        for r in results]),
        slope_f    = np.array([r["slope_f"]        for r in results]),
    )
    print(f"  Saved {(OUT_DIR / 'phaseBprime_results.npz').relative_to(ROOT)}")

    # ── verdict ────────────────────────────────────────────────────────
    print()
    print("─" * 76)
    print(" PHASE B' VERDICT  (B-field sensor universality)")
    print("─" * 76)
    for name, _, _ in DEVICES:
        ratios = np.array([
            r["slope_B"] / r["slope_pred_svd"]
            for r in results if r["device"] == name
        ])
        eps    = next(r["eps"] for r in results if r["device"] == name)
        mean_dev = np.abs(ratios - 1).mean() * 100
        max_dev  = np.abs(ratios - 1).max()  * 100
        print(f"   {name:8s}  ε={eps:.3f}    "
              f"ratios = {np.round(ratios, 4)}    "
              f"|mean dev| {mean_dev:.2f}%   max {max_dev:.2f}%")
    all_ratios = np.array([
        r["slope_B"] / r["slope_pred_svd"] for r in results
    ])
    universal_dev = np.abs(all_ratios - 1).max() * 100
    print()
    if universal_dev < 1.0:
        print(f"   ✓  Universal across 2.4× range of aspect ratio: max "
              f"deviation {universal_dev:.2f}%.")
        print("      The geometric rate -0.5 log(1+d/a) holds independently "
              "of ε.")
    else:
        print(f"   ⚠  Max deviation across devices: {universal_dev:.2f}%.")
        print("      Aspect-ratio dependence detected --- inspect figure 2.")
    print("─" * 76)


if __name__ == "__main__":
    main()
