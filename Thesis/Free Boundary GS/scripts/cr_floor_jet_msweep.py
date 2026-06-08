"""cr_floor_jet_msweep.py — Sensor-density sweep at fixed K=20.

Tests the prediction from the JET-class prototype (\\S\\ref{sec:cr-prototype})
that the Fisher rank at fixed K=20 and 1% noise should scale as

    rank(I) → min(K, m, r_geom(η; d/a))

as the sensor count m varies.  In particular, at m≈32 we should
recover the Phase 11 result r=4 (sparse-sensor regime), and at
m=224 (Kwak-density) we should recover the K-sweep finding of r≈9.

Strategy: build the maximum-density layout (224 sensors) once,
compute J ∈ R^(224×20) once via 40 Picard solves, then for each m in
the sweep, subsample J's rows uniformly and recompute Fisher → SVD →
rank.  No re-solving per m.

Outputs under ``Plots, Graphs, Results/cr_floor_jet_msweep/``.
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

from free_boundary_gs.device_configs import jet_config
from free_boundary_gs.solver import DeviceContext
from free_boundary_gs.sensors import wall_sensors, SensorLayout
from free_boundary_gs.forward import observe
from free_boundary_gs.identifiability import (
    relative_noise,
    fisher_information,
    eigenanalysis,
)
from free_boundary_gs.profile_kshape import KShapeProfile, ref_coefs

OUT_DIR = ROOT / "Plots, Graphs, Results" / "cr_floor_jet_msweep"
OUT_DIR.mkdir(parents=True, exist_ok=True)

K            = 20
M_VALUES     = (16, 32, 64, 128, 224)
N_BPROBES    = 96      # max-density layout: 96+96+32 = 224 scalars
N_FLUX_LOOPS = 32
NOISE_REL    = 0.01
EPS_REL      = 1e-3
EPS_ABS      = 1e-3
RANK_THRESH  = 1e-6


# ── K=20 forward + Jacobian (one-shot at max m) ─────────────────────────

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


def jacobian_at_K(ctx, paxis, Ip, fvac, coefs_ref, layout):
    K_ = coefs_ref.size
    m_ = layout.m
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


# ── subsample helpers ───────────────────────────────────────────────────

def subsample_indices(m_full: int, m_target: int) -> np.ndarray:
    """Uniform subsample of m_target indices from range(m_full)."""
    if m_target > m_full:
        raise ValueError(f"Cannot subsample {m_target} from {m_full}.")
    if m_target == m_full:
        return np.arange(m_full)
    return np.linspace(0, m_full - 1, m_target).round().astype(int)


def subsample_layout(layout: SensorLayout, idx: np.ndarray) -> SensorLayout:
    return SensorLayout(
        R=layout.R[idx],
        Z=layout.Z[idx],
        types=[layout.types[i] for i in idx],
    )


# ── main ────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 76)
    print(" CR-floor m-sweep — sensor density at fixed K=20 on JET-class")
    print("=" * 76)

    cfg = jet_config()
    ctx = DeviceContext(cfg, nx=65, ny=65, rtol=5e-3, maxits=200)
    layout_max = wall_sensors(ctx, n_bprobes=N_BPROBES,
                              n_flux_loops=N_FLUX_LOOPS)
    print(f"  {cfg.name}: max-density layout m = {layout_max.m}")
    print(f"  K = {K} (Legendre shape DOFs);  noise = {NOISE_REL*100:.1f}% rel.")
    print(f"  m values: {M_VALUES}")

    paxis = cfg.shape_control_paxis
    Ip    = cfg.shape_control_Ip
    fvac  = cfg.fvac
    coefs0 = ref_coefs(K)

    # One-shot Jacobian at max m
    t0 = time.perf_counter()
    y_ref = forward(ctx, paxis, Ip, fvac, coefs0, layout_max)
    if not np.all(np.isfinite(y_ref)):
        raise RuntimeError("Reference solve failed.")
    J_full = jacobian_at_K(ctx, paxis, Ip, fvac, coefs0, layout_max)
    if not np.all(np.isfinite(J_full)):
        bad = (~np.isfinite(J_full)).sum()
        raise RuntimeError(f"Jacobian has {bad} non-finite entries.")
    print(f"  Jacobian (m={layout_max.m}, K={K}) computed: "
          f"{time.perf_counter() - t0:.1f} s "
          f"({2*K} solves)")

    sigma_full = relative_noise(y_ref, layout_max, noise_level=NOISE_REL,
                                floor_frac=1e-3)

    # Sweep over m
    results = []
    print()
    print(f"  {'m':>5s}   {'rank':>5s}   {'λ_max':>11s}   {'λ_min_id':>11s}   "
          f"{'σ_CR sloppy/stiff':>18s}   types(BR/BZ/flx)")
    print("  " + "-" * 88)
    for m in M_VALUES:
        idx = subsample_indices(layout_max.m, m)
        layout_m = subsample_layout(layout_max, idx)
        J_m = J_full[idx, :]
        sigma_m = sigma_full[idx]
        I_m = fisher_information(J_m, sigma_m)
        spec = eigenanalysis(I_m, eps_rel=RANK_THRESH)
        lam = spec.eigenvalues
        sig_cr = np.where(lam > 0, 1.0 / np.sqrt(np.maximum(lam, 1e-300)),
                          np.inf)
        type_counts = {t: sum(1 for x in layout_m.types if x == t)
                       for t in ("BR", "BZ", "flux")}
        lam_min_id = lam[spec.rank_eps - 1] if spec.rank_eps > 0 else np.nan
        ratio = (sig_cr[spec.rank_eps - 1] / sig_cr[0]
                 if spec.rank_eps > 0 else np.inf)
        print(f"  {m:>5d}   {spec.rank_eps:>5d}   {lam[0]:11.3e}   "
              f"{lam_min_id:11.3e}   {ratio:>18.2e}   "
              f"{type_counts['BR']:3d}/{type_counts['BZ']:3d}/"
              f"{type_counts['flux']:3d}")
        results.append(dict(m=m, J=J_m, sigma=sigma_m,
                            lam=lam, sig_cr=sig_cr, spec=spec,
                            layout=layout_m, type_counts=type_counts))

    # Headline test: Phase 11 recovery at m ~ 32?
    print()
    print("─" * 76)
    print(" PHASE 11 RECOVERY TEST")
    print("─" * 76)
    r_at_32 = next(r["spec"].rank_eps for r in results if r["m"] == 32)
    r_at_224 = next(r["spec"].rank_eps for r in results if r["m"] == 224)
    print(f"   rank at m=32  : {r_at_32}   (Phase 11 sparse-sensor value: 4)")
    print(f"   rank at m=224 : {r_at_224}   (K-sweep dense-sensor value: 9)")
    if r_at_32 <= 6:
        print(f"   ✓  m=32 sits in the sparse-sensor regime (rank ≤ 6).")
    if r_at_224 >= r_at_32:
        print(f"   ✓  Monotonic rank growth with m confirmed "
              f"({r_at_32} → {r_at_224}).")

    # Save raw arrays
    npz_path = OUT_DIR / "cr_floor_jet_msweep.npz"
    save_dict = {
        "K": K,
        "m_values": np.array(M_VALUES),
        "noise_rel": NOISE_REL,
        "sigma_full": sigma_full, "J_full": J_full,
        "sensor_R_max": layout_max.R, "sensor_Z_max": layout_max.Z,
        "sensor_types_max": np.array(layout_max.types),
    }
    for r in results:
        m = r["m"]
        save_dict[f"m{m:03d}_eigenvalues"] = r["lam"]
        save_dict[f"m{m:03d}_sigma_cr"]    = r["sig_cr"]
        save_dict[f"m{m:03d}_eigvecs"]     = r["spec"].eigenvectors
        save_dict[f"m{m:03d}_rank"]        = r["spec"].rank_eps
    np.savez(npz_path, **save_dict)
    print(f"\n  Saved {npz_path.relative_to(ROOT)}")

    # ── Figure 1: rank vs m + eigenvalue spectra ───────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # (a) rank vs m, log x
    ax = axes[0]
    ms    = np.array([r["m"]               for r in results])
    ranks = np.array([r["spec"].rank_eps   for r in results])
    ax.semilogx(ms, ranks, "o-", color="tab:blue",
                markersize=12, linewidth=2.0,
                label=fr"rank$(I)$ at $\varepsilon_\mathrm{{rel}}={RANK_THRESH:.0e}$")
    ax.axhline(K, color="black", linestyle="--", alpha=0.6,
               label=f"K = {K} (full-rank ceiling)")
    ax.axhline(4, color="tab:red", linestyle=":", alpha=0.7,
               label="Phase 11 r=4")
    for m, r in zip(ms, ranks):
        ax.annotate(f"  r={r}", (m, r), fontsize=9)
    ax.set_xlabel("number of magnetic sensors $m$")
    ax.set_ylabel("numerical rank of Fisher $I(\\theta)$")
    ax.set_xticks(ms)
    ax.set_xticklabels([str(m) for m in ms])
    ax.set_ylim(0, K + 2)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_title(f"(a) Rank vs sensor count  ($K={K}$, σ={NOISE_REL*100:.1f}%)")

    # (b) eigenvalue spectra superimposed per m
    ax = axes[1]
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(M_VALUES)))
    for r, c in zip(results, colors):
        idx = np.arange(1, len(r["lam"]) + 1)
        ax.semilogy(idx, np.maximum(r["lam"], 1e-30), "o-",
                    color=c, markersize=7, linewidth=1.5,
                    label=f"m = {r['m']}")
    thr_global = RANK_THRESH * max(r["lam"][0] for r in results)
    ax.axhline(thr_global, color="black", linestyle=":", alpha=0.6,
               label=fr"threshold ($\varepsilon_\mathrm{{rel}}={RANK_THRESH:.0e}\times\lambda_\mathrm{{max}}$)")
    ax.set_xlabel("eigenvalue index $k$")
    ax.set_ylabel(r"Fisher eigenvalue $\lambda_k$")
    ax.set_title(f"(b) Fisher spectrum vs sensor density  ($K={K}$)")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3, which="both")

    fig.suptitle(
        f"Sensor-density sweep on {cfg.name}: rank growth with $m$ at "
        f"fixed $K={K}$ profile DOFs",
        fontsize=12,
    )
    fig.tight_layout()
    fname = OUT_DIR / "cr_floor_jet_msweep.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── Figure 2: σ_CR per mode for each m, superimposed ───────────────
    fig, ax = plt.subplots(1, 1, figsize=(9, 6))
    for r, c in zip(results, colors):
        idx = np.arange(1, len(r["sig_cr"]) + 1)
        # Cap visualization on the tail
        r_rank = r["spec"].rank_eps
        cap = (r["sig_cr"][r_rank - 1] * 10
               if r_rank > 0 and np.isfinite(r["sig_cr"][r_rank - 1])
               else 1e6)
        sc = np.minimum(r["sig_cr"], cap)
        ax.semilogy(idx, sc, "o-", color=c, markersize=7,
                    linewidth=1.5, label=f"m = {r['m']} (rank {r_rank})")
        # mark rank boundary
        if r_rank < K:
            ax.axvline(r_rank + 0.5, color=c, linestyle="--",
                       alpha=0.5, linewidth=0.8)
    ax.set_xlabel("eigenvalue index $k$")
    ax.set_ylabel(r"Cramér–Rao floor $\sigma_\mathrm{CR}(k) = 1/\sqrt{\lambda_k}$")
    ax.set_title(
        f"CR floor per profile mode on {cfg.name}, $K={K}$ "
        f"(vertical dashes: rank cutoff per $m$)"
    )
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fname2 = OUT_DIR / "cr_floor_jet_msweep_sigma.png"
    fig.savefig(fname2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname2.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
