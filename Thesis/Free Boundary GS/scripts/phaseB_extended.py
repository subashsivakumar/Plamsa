"""phaseB_extended.py --- extended d/a sweep on DIII-D and ITER.

The multi-device test of phaseB_multidevice.py was capped at d/a=0.20
because MAST-U's tight aspect ratio (eps=0.765) puts the sensor ring
past the symmetry axis beyond d/a~=0.31.  DIII-D (eps=0.401) and ITER
(eps=0.323) admit valid sensor rings out to d/a~=1.5 and ~=2.1
respectively.  This script extends the test to those two devices at
d/a in {0.30, 0.50, 0.75, 1.00}, providing a stress test of the
geometric rate constant -0.5 log(1+d/a) across an order-of-magnitude
range of gap.

The natural question: does the universality of the rate constant
persist at large d/a, where the leading-order ratio (a/(a+d)) drops
below 1/2 and the sensor ring sits at a substantial fraction of R_0?

Outputs go to ``Free Boundary GS Results/phaseB_extended/``.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "Free Boundary GS Results" / "phaseB_extended"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phaseB_vacuum_decay import build_jacobian, fit_log_slope


# ── extended-sweep configuration ─────────────────────────────────────────

# MAST-U not included: 1/eps - 1 = 0.31, sweep base 0.30 is the boundary.
DEVICES = [
    ("DIII-D", 1.67, 0.67),   # eps = 0.401, valid d/a < 1.49
    ("ITER",   6.20, 2.00),   # eps = 0.323, valid d/a < 2.10
]
DA_BASE     = [0.05, 0.10, 0.15, 0.20]              # from Phase B'
DA_EXTENDED = [0.30, 0.50, 0.75, 1.00]              # new in Phase B''
DA_ALL      = DA_BASE + DA_EXTENDED                  # combined sweep

M_DEFAULT = 512
N_MODES   = 40
N_SENS    = 96

COLORS  = {"DIII-D": "tab:blue", "ITER": "tab:green"}
MARKERS = {"DIII-D": "s",        "ITER": "^"}


def main():
    print("=" * 78)
    print(" Phase B''  ---  Extended d/a sweep on DIII-D and ITER")
    print("=" * 78)
    print(f"  Discretisation:  M={M_DEFAULT}, N_modes={N_MODES}, "
          f"N_sens={N_SENS}")
    print(f"  Base sweep (Phase B'):     d/a in {DA_BASE}")
    print(f"  Extended sweep (Phase B''): d/a in {DA_EXTENDED}")
    print()

    results = []
    for name, R0, a in DEVICES:
        eps = a / R0
        da_max = 1.0 / eps - 1.0
        print(f"  [{name}]   R0={R0:.2f} m,  a={a:.2f} m,  "
              f"ε={eps:.3f},  geometric d/a limit ≈ {da_max:.2f}")
        for da in DA_ALL:
            if da >= 0.95 * da_max:
                print(f"     d/a={da:.2f}: SKIP (>={0.95*da_max:.2f}, "
                      f"sensor ring would cross symmetry axis)")
                continue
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

            slope_pred_svd = -0.5 * np.log(1.0 + da)
            idx_B = np.arange(len(sig_B))
            idx_f = np.arange(len(sig_f))
            slp_B, _ = fit_log_slope(idx_B, sig_B)
            slp_f, _ = fit_log_slope(idx_f, sig_f)

            tag = "(ext)" if da in DA_EXTENDED else "(base)"
            print(f"     d/a={da:.2f} {tag}  ({dt*1000:.0f} ms):   "
                  f"B-slope={slp_B:+.4f}  (pred={slope_pred_svd:+.4f}, "
                  f"ratio={slp_B/slope_pred_svd:.4f})   "
                  f"f-slope={slp_f:+.4f}  "
                  f"(ratio={slp_f/slope_pred_svd:.3f})")

            results.append(dict(
                device=name, R0=R0, a=a, eps=eps,
                d_over_a=da, slope_pred_svd=slope_pred_svd,
                slope_B=slp_B, slope_f=slp_f,
                sig_B=sig_B, sig_f=sig_f,
                regime="extended" if da in DA_EXTENDED else "base",
            ))
        print()

    # ── Figure 1: slope vs d/a, extended range ──────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    da_dense = np.linspace(0.0, 1.10, 400)

    for ax, key, kind in [(axes[0], "slope_B", "B-field sensors"),
                          (axes[1], "slope_f", "Flux loops")]:
        ax.plot(da_dense, -0.5 * np.log(1 + da_dense),
                'k-', linewidth=2.2,
                label=r"predicted: $-0.5\,\log(1+d/a)$", alpha=0.85)
        for name, _, _ in DEVICES:
            xs_b = [r["d_over_a"] for r in results
                    if r["device"] == name and r["regime"] == "base"]
            ys_b = [r[key]        for r in results
                    if r["device"] == name and r["regime"] == "base"]
            xs_e = [r["d_over_a"] for r in results
                    if r["device"] == name and r["regime"] == "extended"]
            ys_e = [r[key]        for r in results
                    if r["device"] == name and r["regime"] == "extended"]
            eps_label = next(r["eps"] for r in results
                             if r["device"] == name)
            ax.plot(xs_b, ys_b, MARKERS[name], color=COLORS[name],
                    markersize=12, markeredgecolor="black",
                    markeredgewidth=0.5, alpha=0.55,
                    label=fr"{name} ($\varepsilon$={eps_label:.3f}) — base")
            ax.plot(xs_e, ys_e, MARKERS[name], color=COLORS[name],
                    markersize=14, markeredgecolor="black",
                    markeredgewidth=0.8,
                    label=fr"{name} ($\varepsilon$={eps_label:.3f}) — extended")
        ax.set_xlabel(r"$d/a$")
        ax.set_ylabel("log-slope per SVD index")
        ax.set_title(kind)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        r"Phase B''   ---   Extended $d/a$ sweep "
        r"(DIII-D and ITER only)",
        fontsize=12,
    )
    fig.tight_layout()
    fname = OUT_DIR / "phaseBpp_slope_extended.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── Figure 2: ratio vs d/a, extended range ──────────────────────────
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5.2))
    ax.axhline(1.0, color="k", linewidth=2.0, label="theorem: ratio = 1")
    for name, _, _ in DEVICES:
        xs = [r["d_over_a"]                 for r in results if r["device"] == name]
        ys = [r["slope_B"]/r["slope_pred_svd"]
              for r in results if r["device"] == name]
        eps_label = next(r["eps"] for r in results if r["device"] == name)
        ax.plot(xs, ys, MARKERS[name] + "-", color=COLORS[name],
                markersize=12, linewidth=1.0,
                markeredgecolor="black", markeredgewidth=0.6,
                label=fr"{name} ($\varepsilon$={eps_label:.3f})")
    ax.set_xlabel(r"$d/a$")
    ax.set_ylabel("measured B-slope / predicted slope")
    ax.set_title(
        r"Phase B''   ---   universality at large gap"
        r"   ($d/a$ up to 1)",
    )
    ax.set_ylim(0.97, 1.03)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fname = OUT_DIR / "phaseBpp_ratio_extended.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── Figure 3: spectra at d/a=1.0 (the deepest extension) ────────────
    target_da = 1.00
    fig, ax = plt.subplots(1, 1, figsize=(9, 5.2))
    for r in results:
        if not np.isclose(r["d_over_a"], target_da):
            continue
        sig = r["sig_B"]
        idx = np.arange(len(sig))
        ax.semilogy(idx, sig / sig[0],
                    MARKERS[r["device"]] + "-",
                    color=COLORS[r["device"]], markersize=4,
                    label=fr"{r['device']} ($\varepsilon$={r['eps']:.3f})")
    slope_p = -0.5 * np.log(1 + target_da)
    idx_p   = np.arange(80)
    anchor  = 1
    first   = next(r for r in results
                   if np.isclose(r["d_over_a"], target_da))
    s0      = first["sig_B"]
    ax.semilogy(
        idx_p,
        np.exp(slope_p * (idx_p - anchor)) * (s0[anchor]/s0[0]),
        'k--', alpha=0.7, linewidth=1.3, label="predicted",
    )
    ax.set_xlabel("SVD index $k$")
    ax.set_ylabel(r"$\sigma_k / \sigma_0$")
    ax.set_title(fr"B-field sensors at $d/a={target_da}$ (deepest extension)")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3, which="both")
    ax.set_ylim(1e-16, 5)
    fig.tight_layout()
    fname = OUT_DIR / "phaseBpp_spectra_at_da100.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── save raw arrays ────────────────────────────────────────────────
    np.savez(
        OUT_DIR / "phaseBpp_results.npz",
        device     = np.array([r["device"]         for r in results]),
        R0         = np.array([r["R0"]             for r in results]),
        a          = np.array([r["a"]              for r in results]),
        eps        = np.array([r["eps"]            for r in results]),
        d_over_a   = np.array([r["d_over_a"]       for r in results]),
        slope_pred = np.array([r["slope_pred_svd"] for r in results]),
        slope_B    = np.array([r["slope_B"]        for r in results]),
        slope_f    = np.array([r["slope_f"]        for r in results]),
        regime     = np.array([r["regime"]         for r in results]),
    )
    print(f"  Saved {(OUT_DIR / 'phaseBpp_results.npz').relative_to(ROOT)}")

    # ── verdict ────────────────────────────────────────────────────────
    print()
    print("─" * 78)
    print(" PHASE B'' VERDICT  (B-field universality at large gap)")
    print("─" * 78)
    for name, _, _ in DEVICES:
        ratios = np.array([
            r["slope_B"] / r["slope_pred_svd"]
            for r in results if r["device"] == name
        ])
        d_over_a_vals = np.array([
            r["d_over_a"] for r in results if r["device"] == name
        ])
        eps  = next(r["eps"] for r in results if r["device"] == name)
        mean_dev = np.abs(ratios - 1).mean() * 100
        max_dev  = np.abs(ratios - 1).max()  * 100
        print(f"   {name:8s}  ε={eps:.3f}  d/a={list(d_over_a_vals)}")
        print(f"             ratios = {np.round(ratios, 4)}")
        print(f"             |mean dev| {mean_dev:.2f}%   max {max_dev:.2f}%")
    print()
    all_ratios = np.array([
        r["slope_B"] / r["slope_pred_svd"] for r in results
    ])
    universal_dev = np.abs(all_ratios - 1).max() * 100
    print(f"   Aggregate max deviation across all 16 measurements: "
          f"{universal_dev:.2f}%")
    if universal_dev < 1.0:
        print("   ✓  Universal at large gap: rate constant -0.5 log(1+d/a)")
        print("      holds across d/a in [0.05, 1.00] (20× range).")
    else:
        print("   ⚠  Discrepancy > 1% --- inspect figure 2 for d/a "
              "where the law starts to break.")
    print("─" * 78)


if __name__ == "__main__":
    main()
