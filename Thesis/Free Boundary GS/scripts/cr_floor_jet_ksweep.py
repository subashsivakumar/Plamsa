"""cr_floor_jet_ksweep.py — Rank saturation of the Fisher matrix on JET-class
geometry as the profile-shape parameterization is refined.

Sweeps K ∈ {6, 8, 10, 20} Legendre coefficients on the j_tor shape via
``KShapeProfile``, holding paxis and Ip at the JET reference values.
For each K, computes the m×K Jacobian J(θ) at θ_ref = ref_coefs(K), then
the Fisher information I = Jᵀ Σ⁻¹ J and its eigenspectrum.

Hypothesis (from thesis Phase 11 fixed-boundary result):
    rank(I) saturates at some r < K as K grows; the saturation rank r is
    the number of functionally identifiable profile-shape DOFs from the
    given external magnetic sensors at this noise level.

For Phase 11 on a fixed-boundary D-shape with 32 sensors, r = 4.  On JET
with a Kwak-like 224-sensor layout we expect r to be similar or modestly
larger (more sensors → more linear-projection capacity, but the same
inverse-vacuum-decay sets the underlying bound).

Outputs to ``Plots, Graphs, Results/cr_floor_jet_ksweep/``.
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
from free_boundary_gs.solver import DeviceContext, Theta
from free_boundary_gs.sensors import wall_sensors
from free_boundary_gs.forward import observe
from free_boundary_gs.identifiability import (
    relative_noise,
    fisher_information,
    eigenanalysis,
)
from free_boundary_gs.profile_kshape import KShapeProfile, ref_coefs

OUT_DIR = ROOT / "Plots, Graphs, Results" / "cr_floor_jet_ksweep"
OUT_DIR.mkdir(parents=True, exist_ok=True)

K_VALUES     = (6, 8, 10, 20)
N_BPROBES    = 96
N_FLUX_LOOPS = 32
NOISE_REL    = 0.01
EPS_REL      = 1e-3
EPS_ABS      = 1e-3   # absolute step for zero-valued coefficients


# ── K-spline forward map ─────────────────────────────────────────────────

def solve_kshape(ctx, paxis, Ip, fvac, coefs):
    """Free-boundary solve with KShapeProfile.  Returns Equilibrium or None."""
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


def forward_kshape(ctx, paxis, Ip, fvac, coefs, layout):
    """θ_K → y observation vector."""
    eq = solve_kshape(ctx, paxis, Ip, fvac, coefs)
    if eq is None:
        return np.full(layout.m, np.nan)
    return observe(eq, layout)


def jacobian_kshape(ctx, paxis, Ip, fvac, coefs_ref, layout):
    """Central-difference J[i, k] = ∂G_i/∂c_k.  Cost: 2K solves."""
    K = coefs_ref.size
    m = layout.m
    J = np.empty((m, K), dtype=float)
    for k in range(K):
        h = EPS_REL * max(abs(coefs_ref[k]), EPS_ABS)
        cp = coefs_ref.copy(); cp[k] += h
        cm = coefs_ref.copy(); cm[k] -= h
        yp = forward_kshape(ctx, paxis, Ip, fvac, cp, layout)
        ym = forward_kshape(ctx, paxis, Ip, fvac, cm, layout)
        if not (np.all(np.isfinite(yp)) and np.all(np.isfinite(ym))):
            J[:, k] = np.nan
        else:
            J[:, k] = (yp - ym) / (2.0 * h)
    return J


# ── main ─────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 76)
    print(" CR-floor K-sweep — JET-class rank-saturation test")
    print("=" * 76)

    cfg = jet_config()
    ctx = DeviceContext(cfg, nx=65, ny=65, rtol=5e-3, maxits=200)
    layout = wall_sensors(ctx, n_bprobes=N_BPROBES,
                          n_flux_loops=N_FLUX_LOOPS)
    print(f"  {cfg.name}: {layout.m} sensors  "
          f"({N_BPROBES} B-probes×2 + {N_FLUX_LOOPS} flux loops)")
    print(f"  Noise: σ = {NOISE_REL*100:.1f}% relative per channel")
    print(f"  K values: {K_VALUES}")

    # Compute reference y at K=2 baseline (same as 4-param demo) for the σ
    # normalization — keep σ identical across K so spectra are comparable.
    paxis = cfg.shape_control_paxis
    Ip    = cfg.shape_control_Ip
    fvac  = cfg.fvac
    y_ref = forward_kshape(ctx, paxis, Ip, fvac, ref_coefs(2), layout)
    if not np.all(np.isfinite(y_ref)):
        raise RuntimeError("Reference solve failed.")
    sigma = relative_noise(y_ref, layout, noise_level=NOISE_REL,
                           floor_frac=1e-3)
    print(f"  Reference solve OK; σ range "
          f"[{sigma.min():.2e}, {sigma.max():.2e}]")

    # Sweep over K
    results = []
    for K in K_VALUES:
        t0 = time.perf_counter()
        coefs0 = ref_coefs(K)
        J = jacobian_kshape(ctx, paxis, Ip, fvac, coefs0, layout)
        if not np.all(np.isfinite(J)):
            bad = (~np.isfinite(J)).sum()
            print(f"\n  K={K}: WARNING — {bad}/{J.size} non-finite J entries; "
                  f"masking columns")
            bad_cols = np.any(~np.isfinite(J), axis=0)
            J = J[:, ~bad_cols]
        I_K = fisher_information(J, sigma)
        spec = eigenanalysis(I_K, eps_rel=1e-6)
        lam = spec.eigenvalues
        sig_cr = np.where(lam > 0, 1.0 / np.sqrt(np.maximum(lam, 1e-300)),
                          np.inf)
        dt = time.perf_counter() - t0
        results.append(dict(K=K, J=J, lam=lam, sig_cr=sig_cr,
                            spec=spec, dt=dt))
        print(f"  K={K:2d}: {dt:.1f} s   "
              f"λ_max={lam[0]:.2e}   λ_min={lam[-1]:.2e}   "
              f"κ={spec.condition:.2e}   "
              f"rank(ε_rel=1e-6) = {spec.rank_eps}/{K}")

    # Headline: rank vs K
    print()
    print("─" * 76)
    print(" RANK SATURATION (ε_rel = 1e-6)")
    print("─" * 76)
    for r in results:
        print(f"   K={r['K']:2d}   rank = {r['spec'].rank_eps:2d}   "
              f"effective σ_CR ratio (sloppy/stiff): "
              f"{r['sig_cr'][r['spec'].rank_eps-1]/r['sig_cr'][0]:.2e}")
    ranks = [r["spec"].rank_eps for r in results]
    if len(set(ranks)) == 1:
        print(f"\n   ✓  Saturation confirmed: rank = {ranks[0]} for all "
              f"K ∈ {list(K_VALUES)}.")
        print(f"      r = {ranks[0]} is the # of functionally identifiable "
              "profile DOFs.")
    elif ranks == sorted(ranks):
        print(f"\n   ⚠  Rank still climbing: {ranks}.  Try larger K or "
              "tighter eps_rel.")
    else:
        print(f"\n   ⚠  Non-monotonic ranks: {ranks}.  Probably FD noise — "
              "tighten EPS_REL.")
    print("─" * 76)

    # Save raw arrays
    npz_path = OUT_DIR / "cr_floor_jet_ksweep.npz"
    save_dict = {
        "K_values": np.array(K_VALUES),
        "n_sensors": layout.m,
        "noise_rel": NOISE_REL,
        "sensor_R": layout.R, "sensor_Z": layout.Z,
        "sensor_types": np.array(layout.types),
        "y_ref": y_ref, "sigma": sigma,
    }
    for r in results:
        K = r["K"]
        save_dict[f"K{K:02d}_eigenvalues"] = r["lam"]
        save_dict[f"K{K:02d}_sigma_cr"] = r["sig_cr"]
        save_dict[f"K{K:02d}_eigenvectors"] = r["spec"].eigenvectors
    np.savez(npz_path, **save_dict)
    print(f"\n  Saved {npz_path.relative_to(ROOT)}")

    # ── Figure 1: superimposed eigenvalue spectra ──────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    colors = {6: "tab:blue", 8: "tab:orange", 10: "tab:green", 20: "tab:red"}
    markers = {6: "o", 8: "s", 10: "^", 20: "D"}

    ax = axes[0]
    for r in results:
        K = r["K"]
        idx = np.arange(1, len(r["lam"]) + 1)
        ax.semilogy(idx, np.maximum(r["lam"], 1e-30),
                    color=colors[K], marker=markers[K], markersize=8,
                    linewidth=1.5, label=f"K = {K}")
    # Horizontal threshold line
    if results:
        thr = 1e-6 * max(r["lam"][0] for r in results)
        ax.axhline(thr, color="black", linestyle=":", alpha=0.6,
                   label=r"rank threshold (1e-6 × $\lambda_\mathrm{max}$)")
    ax.set_xlabel("eigenvalue index $k$")
    ax.set_ylabel(r"Fisher eigenvalue $\lambda_k$")
    ax.set_title("(a) Fisher eigenvalue spectrum across K")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3, which="both")

    # σ_CR(k) per K
    ax = axes[1]
    for r in results:
        K = r["K"]
        idx = np.arange(1, len(r["sig_cr"]) + 1)
        cap = r["sig_cr"][min(r["spec"].rank_eps, len(r["sig_cr"]) - 1)]
        # Cap visualization to avoid log-axis blow-up on the tail
        sc = np.minimum(r["sig_cr"], 10 * cap if np.isfinite(cap) else 1e6)
        ax.semilogy(idx, sc,
                    color=colors[K], marker=markers[K], markersize=8,
                    linewidth=1.5, label=f"K = {K}")
        # Mark rank cutoff
        r_idx = r["spec"].rank_eps
        if r_idx < len(idx):
            ax.axvline(r_idx + 0.5, color=colors[K],
                       linestyle="--", alpha=0.4, linewidth=1.0)
    ax.set_xlabel("eigenvalue index $k$")
    ax.set_ylabel(r"Cramér–Rao floor $\sigma_\mathrm{CR}(k) = 1/\sqrt{\lambda_k}$")
    ax.set_title("(b) CR floor per mode  (vertical dashes: rank cutoff)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3, which="both")

    fig.suptitle(
        f"Rank saturation on {cfg.name}: do extra spline DOFs add identifiable "
        "directions?",
        fontsize=12,
    )
    fig.tight_layout()
    fname = OUT_DIR / "cr_floor_jet_ksweep.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── Figure 2: rank vs K + condition number vs K ─────────────────────
    fig, ax = plt.subplots(1, 1, figsize=(8, 5.5))
    Ks   = np.array([r["K"]                     for r in results])
    ranks = np.array([r["spec"].rank_eps         for r in results])
    conds = np.array([r["spec"].condition        for r in results])

    ax.plot(Ks, ranks, "o-", color="tab:blue", markersize=11,
            linewidth=2.0, label=r"rank$(I)$ at $\varepsilon_\mathrm{rel}=10^{-6}$")
    ax.plot(Ks, Ks, "k--", linewidth=1.2, alpha=0.6,
            label="full-rank reference (rank = K)")
    ax.set_xlabel("number of profile-shape DOFs $K$")
    ax.set_ylabel("numerical rank of $I(\\theta)$")
    ax.set_xticks(Ks)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.set_title(
        f"Rank saturation on {cfg.name} with {layout.m} external "
        f"magnetic sensors (σ = {NOISE_REL*100:.1f}%)"
    )

    # Annotate the saturation value
    if len(set(ranks)) == 1:
        ax.annotate(
            f"r = {ranks[0]}\n(identifiable profile DOFs)",
            xy=(Ks[-1], ranks[-1]),
            xytext=(0.55, 0.4), textcoords="axes fraction",
            fontsize=12,
            arrowprops=dict(arrowstyle="->", color="black"),
        )

    fig.tight_layout()
    fname2 = OUT_DIR / "cr_floor_jet_ksweep_rank.png"
    fig.savefig(fname2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname2.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
