"""cr_floor_multidevice.py — Multi-device CR-floor at fixed K=20.

Tests whether the σ_CR(k) curve shape is universal across devices, or
device-dependent through the vacuum-decay rate −log(1+d/a) predicted
by Proposition 9.2 (Phase B' multi-device universality).

For each device in {MAST-U, DIII-D, ITER, JET}:
  - build DeviceContext with shape control (frozen coil currents);
  - place a fixed-density wall sensor layout (128 scalar readings);
  - compute J ∈ R^(128×20) via central FD on KShapeProfile coefs;
  - compute Fisher I = JᵀΣ⁻¹J with 1% relative noise;
  - record eigenvalues λ_k and CR floor σ_CR(k) = 1/√λ_k;
  - extract a per-device geometric gap d/a from the wall–LCFS distance.

The headline figure overlays σ_CR(k) on a single semi-log plot and
compares the measured slope per device against the Phase B' analytic
prediction.

Outputs under ``Plots, Graphs, Results/cr_floor_multidevice/``.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from freegs import boundary, equilibrium, picard

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Free Boundary GS"))

from free_boundary_gs.device_configs import (
    mastu_config, diiid_config, iter_lit_config, jet_config,
)
from free_boundary_gs.solver import DeviceContext
from free_boundary_gs.sensors import wall_sensors
from free_boundary_gs.forward import observe
from free_boundary_gs.identifiability import (
    relative_noise, fisher_information, eigenanalysis,
    outboard_midplane_gap, rank_at_sigma_threshold,
)
from free_boundary_gs.profile_kshape import KShapeProfile, ref_coefs

OUT_DIR = ROOT / "Plots, Graphs, Results" / "cr_floor_multidevice"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICES = [
    ("MAST-U", mastu_config(), "tab:red",   "o"),
    ("DIII-D", diiid_config(), "tab:blue",  "s"),
    ("ITER",   iter_lit_config(), "tab:green", "^"),
    ("JET",    jet_config(),  "tab:purple", "D"),
]

K            = 20
N_BPROBES    = 48          # 48 BR + 48 BZ + 32 flux = 128 raw
N_FLUX_LOOPS = 32
NOISE_REL    = 0.01
EPS_REL      = 1e-3
EPS_ABS      = 1e-3
COIL_DIST_FRAC = 0.30      # drop sensors within (this × a) metres of any coil
SIGMA_CR_THRESH = 1.0      # rank = # modes with σ_CR(k) < this (Legendre-coef
                           # scale).  Cross-device meaningful (unlike ε_rel
                           # × λ_max which depends on the leading-mode magnitude).


# ── per-device solvers (reuses KShapeProfile) ────────────────────────────

def solve_kshape(ctx, paxis, Ip, fvac, coefs):
    eq = equilibrium.Equilibrium(
        tokamak=ctx.tokamak,
        Rmin=ctx.device.R_min, Rmax=ctx.device.R_max,
        Zmin=ctx.device.Z_min, Zmax=ctx.device.Z_max,
        nx=ctx.nx, ny=ctx.ny,
        psi=ctx._psi_warm.copy() if ctx._psi_warm is not None else None,
        boundary=boundary.freeBoundary,
    )
    prof = KShapeProfile(eq, paxis, Ip, fvac, coefs=coefs)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            picard.solve(eq, prof, maxits=ctx.maxits, rtol=ctx.rtol)
    except Exception:
        return None
    if eq.psi_axis is None or not np.all(np.isfinite(eq.psi())):
        return None
    return eq


def forward(ctx, paxis, Ip, fvac, coefs, layout):
    eq = solve_kshape(ctx, paxis, Ip, fvac, coefs)
    if eq is None:
        return np.full(layout.m, np.nan)
    return observe(eq, layout)


def jacobian_K20(ctx, paxis, Ip, fvac, coefs_ref, layout):
    K_, m_ = coefs_ref.size, layout.m
    J = np.empty((m_, K_), dtype=float)
    for k in range(K_):
        h = EPS_REL * max(abs(coefs_ref[k]), EPS_ABS)
        cp = coefs_ref.copy(); cp[k] += h
        cm = coefs_ref.copy(); cm[k] -= h
        yp = forward(ctx, paxis, Ip, fvac, cp, layout)
        ym = forward(ctx, paxis, Ip, fvac, cm, layout)
        if not (np.all(np.isfinite(yp)) and np.all(np.isfinite(ym))):
            J[:, k] = np.nan
        else:
            J[:, k] = (yp - ym) / (2.0 * h)
    return J


def fit_log_slope(idx: np.ndarray, vals: np.ndarray,
                  i_lo: int = 1, i_hi: int = None) -> tuple[float, float]:
    """Linear fit log(vals) vs idx on [i_lo, i_hi).  Returns (slope, intercept)."""
    vals = np.asarray(vals, dtype=float)
    idx = np.asarray(idx, dtype=float)
    if i_hi is None:
        i_hi = len(vals)
    mask = (idx >= i_lo) & (idx < i_hi) & (vals > 0) & np.isfinite(vals)
    if mask.sum() < 2:
        return float("nan"), float("nan")
    x = idx[mask]; y = np.log(vals[mask])
    A = np.vstack([x, np.ones_like(x)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(slope), float(intercept)


# ── main ─────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 78)
    print(" Multi-device Cramér–Rao floor sweep at fixed K=20")
    print("=" * 78)
    print(f"  Sensors per device: m = {2*N_BPROBES + N_FLUX_LOOPS}  "
          f"({N_BPROBES} BR + {N_BPROBES} BZ + {N_FLUX_LOOPS} flux)")
    print(f"  Profile-shape DOFs: K = {K}")
    print(f"  Noise: σ = {NOISE_REL*100:.1f}% relative per channel")
    print()

    results = []
    for name, cfg, color, marker in DEVICES:
        print(f"  [{name:8s}]  R0={cfg.R0:.2f} m  a={cfg.a:.2f} m  "
              f"κ={cfg.kappa:.2f}  δ={cfg.delta:.2f}  "
              f"Ip={cfg.shape_control_Ip:.2e} A")
        t0 = time.perf_counter()
        ctx = DeviceContext(cfg, nx=65, ny=65, rtol=5e-3, maxits=200)
        # Sensors: arc-uniform on wall, then drop those too close to coils
        coil_d = COIL_DIST_FRAC * cfg.a
        layout = wall_sensors(ctx, n_bprobes=N_BPROBES,
                              n_flux_loops=N_FLUX_LOOPS,
                              min_coil_dist=coil_d)
        d_over_a = outboard_midplane_gap(ctx, cfg)
        print(f"     sensors: m={layout.m} (after coil-distance filter "
              f"≥ {coil_d:.2f} m); d/a (outboard) = {d_over_a:.3f}")
        coefs0 = ref_coefs(K)
        y_ref = forward(ctx, cfg.shape_control_paxis,
                        cfg.shape_control_Ip, cfg.fvac, coefs0, layout)
        if not np.all(np.isfinite(y_ref)):
            print(f"     ⚠  Reference solve failed; skipping {name}.")
            continue
        sigma = relative_noise(y_ref, layout, noise_level=NOISE_REL,
                               floor_frac=1e-3)
        J = jacobian_K20(ctx, cfg.shape_control_paxis,
                         cfg.shape_control_Ip, cfg.fvac, coefs0, layout)
        if not np.all(np.isfinite(J)):
            bad = (~np.isfinite(J)).sum()
            print(f"     ⚠  Jacobian has {bad} non-finite entries on {name}; "
                  "masking bad columns.")
            bad_cols = np.any(~np.isfinite(J), axis=0)
            J = J[:, ~bad_cols]
        I_K = fisher_information(J, sigma)
        spec = eigenanalysis(I_K, eps_rel=1e-6)
        lam = spec.eigenvalues
        sig_cr = np.where(lam > 0, 1.0 / np.sqrt(np.maximum(lam, 1e-300)),
                          np.inf)
        # Physical rank: # modes with σ_CR(k) < SIGMA_CR_THRESH (Legendre-coef
        # scale).  Cross-device meaningful and decoupled from λ_max magnitude.
        rank_phys = rank_at_sigma_threshold(spec, SIGMA_CR_THRESH)
        # Phase B' slope prediction (envelope, not direct Fisher prediction)
        slope_pred = 0.5 * np.log1p(d_over_a)
        idx_modes = np.arange(1, len(sig_cr) + 1)
        i_hi_fit = max(rank_phys, 3)
        slope_meas, _ = fit_log_slope(idx_modes, sig_cr,
                                       i_lo=2, i_hi=i_hi_fit + 1)
        dt = time.perf_counter() - t0
        results.append(dict(
            name=name, cfg=cfg, color=color, marker=marker,
            ctx=ctx, layout=layout,
            lam=lam, sig_cr=sig_cr, spec=spec,
            d_over_a=d_over_a,
            rank_phys=rank_phys,
            slope_pred=slope_pred, slope_meas=slope_meas,
            dt=dt,
        ))
        print(f"     λ_max = {lam[0]:.2e},  λ_min(identifiable) = "
              f"{lam[rank_phys-1] if rank_phys>0 else float('nan'):.2e}")
        print(f"     rank (σ_CR < {SIGMA_CR_THRESH}) = {rank_phys}/{K};  "
              f"rank (ε_rel=1e-6) = {spec.rank_eps}/{K}")
        print(f"     σ_CR per mode (first 6): "
              + "  ".join(f"{x:.2e}" for x in sig_cr[:6]))
        print(f"     Phase B' pred slope = {slope_pred:+.4f}, "
              f"measured = {slope_meas:+.4f}  (basis-mismatch caveat applies)")
        print(f"     wall-clock: {dt:.1f} s")
        print()

    # Save raw arrays
    npz_path = OUT_DIR / "cr_floor_multidevice.npz"
    save_dict = {
        "K": K,
        "n_bprobes": N_BPROBES, "n_flux_loops": N_FLUX_LOOPS,
        "noise_rel": NOISE_REL,
        "coil_dist_frac": COIL_DIST_FRAC,
        "sigma_cr_thresh": SIGMA_CR_THRESH,
        "device_names": np.array([r["name"] for r in results]),
        "m_after_filter": np.array([r["layout"].m for r in results]),
        "d_over_a":    np.array([r["d_over_a"]    for r in results]),
        "slope_pred":  np.array([r["slope_pred"]  for r in results]),
        "slope_meas":  np.array([r["slope_meas"]  for r in results]),
        "rank_phys":   np.array([r["rank_phys"]   for r in results]),
        "rank_relative":np.array([r["spec"].rank_eps for r in results]),
    }
    for r in results:
        n = r["name"].replace("-", "")
        save_dict[f"{n}_eigenvalues"] = r["lam"]
        save_dict[f"{n}_sigma_cr"]    = r["sig_cr"]
        save_dict[f"{n}_sensor_R"]    = r["layout"].R
        save_dict[f"{n}_sensor_Z"]    = r["layout"].Z
    np.savez(npz_path, **save_dict)
    print(f"  Saved {npz_path.relative_to(ROOT)}")

    # ── Figure 1: σ_CR(k) overlay across devices (no artificial cap) ──
    fig, ax = plt.subplots(1, 1, figsize=(11, 6.5))
    for r in results:
        idx = np.arange(1, len(r["sig_cr"]) + 1)
        rank_p = r["rank_phys"]
        # No visualization cap — full σ_CR curve including the prior-dominated
        # tail.  Eigenvalues at the FD noise floor (≲1e-9) get σ_CR ≳ 3e4
        # which renders fine on log scale.
        sc = np.where(np.isfinite(r["sig_cr"]), r["sig_cr"], np.nan)
        ax.semilogy(idx, sc, r["marker"] + "-",
                    color=r["color"], markersize=8, linewidth=1.6,
                    label=fr"{r['name']}  ($d/a$={r['d_over_a']:.2f}, "
                          fr"m={r['layout'].m}, rank$_\sigma$={rank_p})")
    # Horizontal physical threshold line
    ax.axhline(SIGMA_CR_THRESH, color="black", linestyle=":",
               alpha=0.5,
               label=fr"σ$_\mathrm{{CR}}$ threshold = {SIGMA_CR_THRESH:.1f} "
                     r"(Legendre-coef scale)")
    ax.set_xlabel("eigenvalue index $k$")
    ax.set_ylabel(r"Cramér–Rao floor $\sigma_\mathrm{CR}(k) = 1/\sqrt{\lambda_k}$")
    ax.set_title(
        rf"Multi-device CR-floor at fixed $K\!=\!{K}$, "
        rf"raw m={2*N_BPROBES + N_FLUX_LOOPS} (after $\geq {COIL_DIST_FRAC}\,a$ "
        rf"coil-distance filter), $\sigma\!=\!{NOISE_REL*100:.0f}\%$"
    )
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fname = OUT_DIR / "cr_floor_multidevice_sigma.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── Figure 2: rank_σ and σ_CR(1) vs d/a ───────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    doas  = np.array([r["d_over_a"] for r in results])
    ranks = np.array([r["rank_phys"] for r in results])
    s_stiff = np.array([r["sig_cr"][0] for r in results])

    ax = axes[0]
    for r, doa, rk in zip(results, doas, ranks):
        ax.plot(doa, rk, r["marker"], color=r["color"], markersize=14,
                markeredgecolor="black", markeredgewidth=0.6,
                label=r["name"])
    ax.set_xlabel(r"outboard-midplane gap-to-radius ratio  $d/a$")
    ax.set_ylabel(
        fr"# identifiable modes  (σ$_\mathrm{{CR}}$ < {SIGMA_CR_THRESH})"
    )
    ax.set_xscale("log")
    ax.set_xlim(min(doas)*0.5, max(doas)*2)
    ax.set_ylim(0, K + 2)
    ax.set_title("(a) Identifiability count vs geometry gap")
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, alpha=0.3, which="both")

    ax = axes[1]
    for r, doa, ss in zip(results, doas, s_stiff):
        ax.loglog(doa, ss, r["marker"], color=r["color"], markersize=14,
                  markeredgecolor="black", markeredgewidth=0.6,
                  label=r["name"])
    ax.set_xlabel(r"$d/a$")
    ax.set_ylabel(r"$\sigma_\mathrm{CR}(1)$  (stiff-mode floor, log-coef units)")
    ax.set_title("(b) Stiff-mode CR floor vs geometry gap")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3, which="both")

    fig.suptitle("Multi-device CR-floor scalings vs outboard gap d/a",
                 fontsize=12)
    fig.tight_layout()
    fname2 = OUT_DIR / "cr_floor_multidevice_scaling.png"
    fig.savefig(fname2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname2.relative_to(ROOT)}")

    # ── Headline summary ──────────────────────────────────────────────
    print()
    print("─" * 78)
    print(" MULTI-DEVICE HEADLINE  (physical σ_CR threshold)")
    print("─" * 78)
    print(f"   {'device':10s}  {'m_filt':>6s}  {'d/a':>6s}  "
          f"{'λ_max':>11s}  {'σ_CR(1)':>10s}  "
          f"{'rank_σ':>6s}  {'rank_ε':>6s}")
    for r in results:
        rs = r["sig_cr"][0] if np.isfinite(r["sig_cr"][0]) else float("nan")
        print(f"   {r['name']:10s}  {r['layout'].m:>6d}  "
              f"{r['d_over_a']:>6.3f}  {r['lam'][0]:>11.2e}  "
              f"{rs:>10.2e}  {r['rank_phys']:>6d}  {r['spec'].rank_eps:>6d}")
    print()
    print(f"   rank_σ = # modes with σ_CR(k) < {SIGMA_CR_THRESH} "
          "(physical: parameter determined to better than its own scale)")
    print(f"   rank_ε = # modes with λ_k > 1e-6·λ_max "
          "(relative; depends on λ_max magnitude)")
    print("─" * 78)


if __name__ == "__main__":
    main()
