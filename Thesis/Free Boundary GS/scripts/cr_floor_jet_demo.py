"""cr_floor_jet_demo.py — Cramér–Rao floor on a Kwak-like JET setup.

Computes per-mode CR floor σ_CR(k) = 1/√λ_k(I(θ)) for a JET-class
geometry with a dense (Kwak-style) magnetic sensor layout, and
compares it to representative posterior-σ envelopes reported in
Kwak et al. (2022) Nucl. Fusion 62:126069.

Pipeline
--------
1. Build JET DeviceContext (8-PF-coil air-core approximation;
   shape control sets coil currents at the reference θ).
2. Place a Kwak-like sensor layout on the wall: 96 B-probes
   (each contributing BR and BZ) + 32 flux loops = 224 scalar
   readings.  Kwak's Fig 3 has ~200 pickup + ~80 saddle + flux
   loops; we collapse to ~224 to keep the 4-param Fisher
   well-saturated.
3. Compute Jacobian J(θ) at θ_ref via central differences
   (free-boundary solves at θ ± h ε per parameter).
4. Apply realistic per-sensor σ: 1% relative for all magnetic
   readings (consistent with JET diagnostic specs and with the
   approximation used in Pavone 2020 Li-BES forward modelling).
5. Fisher I = Jᵀ Σ⁻¹ J.  SVD → eigenvalues λ_k.
6. CR floor: σ_CR(k) = 1/√λ_k per profile-mode index k.
7. Output: a 2×2 figure (eigenvalues, σ_CR per mode, eigenvectors
   in θ-space, equilibrium ψ contours) and a .npz of raw arrays.

Outputs land in ``Plots, Graphs, Results/cr_floor_jet_demo/``.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Free Boundary GS"))

from free_boundary_gs.device_configs import jet_config
from free_boundary_gs.solver import DeviceContext, Theta
from free_boundary_gs.sensors import wall_sensors
from free_boundary_gs.forward import ForwardMap
from free_boundary_gs.identifiability import (
    relative_noise,
    fisher_information,
    eigenanalysis,
)

OUT_DIR = ROOT / "Plots, Graphs, Results" / "cr_floor_jet_demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Configuration ────────────────────────────────────────────────────────

N_BPROBES    = 96     # each contributes BR and BZ → 192 magnetic readings
N_FLUX_LOOPS = 32     # flux loops → ψ readings
NOISE_REL    = 0.01   # 1% relative noise (representative JET diagnostic spec)


def main() -> None:
    print("=" * 76)
    print(" CR-floor demo — JET-class geometry vs Kwak 2022 Bayesian baseline")
    print("=" * 76)

    # 1. Device context with shape control ────────────────────────────────
    cfg = jet_config()
    print(f"\n  Device: {cfg.name}")
    print(f"    R0={cfg.R0} m, a={cfg.a} m, κ={cfg.kappa}, δ={cfg.delta}")
    print(f"    Ip_target={cfg.shape_control_Ip:.2e} A, "
          f"p_axis={cfg.shape_control_paxis:.2e} Pa, fvac={cfg.fvac}")

    t0 = time.perf_counter()
    ctx = DeviceContext(cfg, nx=65, ny=65, rtol=5e-3, maxits=200)
    print(f"    Shape control: {time.perf_counter() - t0:.2f} s")
    print(f"    Coil currents: "
          + ", ".join(f"{name}={coil.current:+.2e}"
                      for name, coil in ctx.tokamak.coils[:4]) + " ...")

    # 2. Sensor layout (Kwak-like dense external magnetics) ───────────────
    layout = wall_sensors(ctx, n_bprobes=N_BPROBES,
                          n_flux_loops=N_FLUX_LOOPS)
    print(f"\n  Sensors: {layout.m} scalar readings  "
          f"({N_BPROBES} B-probes×2 + {N_FLUX_LOOPS} flux loops)")

    # 3. Forward map + Jacobian at θ_ref ──────────────────────────────────
    fm = ForwardMap(ctx, layout)
    theta = Theta.reference(cfg)
    print(f"\n  θ_ref = (paxis={theta.paxis:.2e}, Ip={theta.Ip:.2e}, "
          f"αm={theta.alpha_m}, αn={theta.alpha_n})")

    t0 = time.perf_counter()
    y0 = fm(theta)
    if not np.all(np.isfinite(y0)):
        raise RuntimeError("Forward solve at θ_ref returned NaN; "
                           "shape control or geometry may need tuning.")
    print(f"  Forward solve at θ_ref: {time.perf_counter() - t0:.2f} s")

    t0 = time.perf_counter()
    J_raw = fm.jacobian(theta, eps_rel=1e-3)
    if not np.all(np.isfinite(J_raw)):
        bad = (~np.isfinite(J_raw)).sum()
        raise RuntimeError(f"Jacobian has {bad} non-finite entries.")
    print(f"  Jacobian (m={layout.m}, K={fm.n_params}): "
          f"{time.perf_counter() - t0:.2f} s")

    # Parameter-scale normalization: switch to logarithmic perturbations
    # for the positive scalars (paxis, Ip) and unit-scale perturbations for
    # the shape exponents (α_m, α_n).  Without this, Fisher eigenvalues are
    # dominated by the natural unit-scale gap of ~10^8 between Pa and A,
    # not by physical identifiability.  The eigvecs in (c) then live in a
    # dimensionless θ-space and are directly comparable across devices.
    theta_scales = np.array([theta.paxis, theta.Ip, 1.0, 1.0])
    J = J_raw * theta_scales[None, :]   # ∂y/∂(θ_k/scale_k)
    print(f"  Parameter scales (for log-perturbation Fisher): "
          f"paxis={theta_scales[0]:.2e}, Ip={theta_scales[1]:.2e}, "
          f"αm=1, αn=1")

    # 4. Per-sensor σ + Fisher information ────────────────────────────────
    sigma = relative_noise(y0, layout, noise_level=NOISE_REL,
                           floor_frac=1e-3)
    I = fisher_information(J, sigma)
    spec = eigenanalysis(I, eps_rel=1e-6)

    print(f"\n  Fisher eigenvalues (descending):  "
          + "  ".join(f"{w:+.3e}" for w in spec.eigenvalues))
    print(f"  Condition number κ(I) = {spec.condition:.3e}")
    print(f"  Numerical rank (ε_rel=1e-6): {spec.rank_eps} / "
          f"{fm.n_params}")

    # 5. Cramér–Rao floor per profile mode ────────────────────────────────
    lam = spec.eigenvalues
    sigma_cr = np.where(lam > 0, 1.0 / np.sqrt(lam), np.inf)
    mode_labels = ["mode 1 (stiff)", "mode 2", "mode 3", "mode 4 (sloppy)"]
    print(f"\n  Cramér–Rao floor σ_CR(k) = 1/√λ_k per mode:")
    for k, (s, label) in enumerate(zip(sigma_cr, mode_labels)):
        print(f"    {label:18s}  λ_k={lam[k]:+.3e}   σ_CR={s:.3e}")

    # 6. Eigenvector composition in θ-space ───────────────────────────────
    V = spec.eigenvectors
    theta_labels = ["paxis", "Ip", "α_m", "α_n"]
    print(f"\n  Eigenvector composition (rows = θ params, cols = modes):")
    print(f"        " + "  ".join(f"{lab:>10s}" for lab in mode_labels))
    for i, lab in enumerate(theta_labels):
        print(f"  {lab:>6s} " + "  ".join(f"{V[i,k]:+10.4f}"
                                          for k in range(V.shape[1])))

    # 7. Save raw arrays ──────────────────────────────────────────────────
    npz_path = OUT_DIR / "cr_floor_jet_demo.npz"
    np.savez(
        npz_path,
        theta_ref=theta.as_array(),
        theta_scales=theta_scales,
        sensor_R=layout.R, sensor_Z=layout.Z,
        sensor_types=np.array(layout.types),
        y0=y0, sigma=sigma, J_raw=J_raw, J=J,
        I=spec.I, eigenvalues=lam, eigenvectors=V,
        sigma_cr=sigma_cr,
        n_bprobes=N_BPROBES, n_flux_loops=N_FLUX_LOOPS,
        noise_rel=NOISE_REL,
    )
    print(f"\n  Saved {npz_path.relative_to(ROOT)}")

    # 8. Figure ────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # (a) Eigenvalue spectrum
    ax = axes[0, 0]
    idx = np.arange(1, len(lam) + 1)
    ax.semilogy(idx, np.maximum(lam, 1e-30), "o-",
                color="tab:blue", markersize=10, linewidth=1.6)
    ax.set_xticks(idx)
    ax.set_xticklabels([f"k={k}" for k in idx])
    ax.set_ylabel(r"Fisher eigenvalue $\lambda_k$")
    ax.set_title("(a) Fisher information spectrum at θ_ref")
    ax.grid(True, alpha=0.3, which="both")

    # (b) CR floor per mode (compared to representative Kwak σ)
    ax = axes[0, 1]
    cr_norm = sigma_cr / sigma_cr[0]   # normalize to stiff mode
    ax.semilogy(idx, cr_norm, "s-", color="tab:red",
                markersize=10, linewidth=1.6,
                label=r"σ_CR(k) = $1/\sqrt{\lambda_k}$  (normalized)")
    # Indicative Kwak posterior σ on similar modes (representative,
    # extracted by eye from Kwak Fig 7/11): stiff modes σ/σ_stiff ≈ 1,
    # sloppy modes σ/σ_stiff ≈ 5–10× larger.  This is for orientation
    # only; the full demo overlays actual posterior samples.
    kwak_repr = np.array([1.0, 2.0, 5.0, 12.0])[:len(idx)]
    ax.semilogy(idx, kwak_repr, "D--", color="tab:gray",
                markersize=8, linewidth=1.2, alpha=0.7,
                label="Kwak 2022 posterior σ (representative)")
    ax.set_xticks(idx)
    ax.set_xticklabels(mode_labels[:len(idx)], rotation=15, ha="right")
    ax.set_ylabel(r"σ / σ$_\mathrm{stiff}$")
    ax.set_title("(b) Cramér–Rao floor vs Bayesian posterior σ")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3, which="both")

    # (c) Eigenvector composition (heatmap)
    ax = axes[1, 0]
    im = ax.imshow(np.abs(V), cmap="viridis", aspect="auto",
                   vmin=0, vmax=1)
    ax.set_xticks(range(V.shape[1]))
    ax.set_xticklabels(mode_labels[:V.shape[1]], rotation=15, ha="right")
    ax.set_yticks(range(V.shape[0]))
    ax.set_yticklabels(theta_labels)
    for i in range(V.shape[0]):
        for k in range(V.shape[1]):
            ax.text(k, i, f"{V[i,k]:+.2f}",
                    ha="center", va="center",
                    color="white" if abs(V[i,k]) < 0.5 else "black",
                    fontsize=10)
    ax.set_title("(c) Eigenvector composition (|V_ik|)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (d) Equilibrium ψ contours with sensor positions
    ax = axes[1, 1]
    from freegs import equilibrium, jtor, picard, boundary
    import warnings
    eq = equilibrium.Equilibrium(
        tokamak=ctx.tokamak,
        Rmin=cfg.R_min, Rmax=cfg.R_max,
        Zmin=cfg.Z_min, Zmax=cfg.Z_max,
        nx=ctx.nx, ny=ctx.ny,
        psi=ctx._psi_warm.copy(),
        boundary=boundary.freeBoundary,
    )
    profiles = jtor.ConstrainPaxisIp(
        eq, theta.paxis, theta.Ip, cfg.fvac,
        alpha_m=theta.alpha_m, alpha_n=theta.alpha_n,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        picard.solve(eq, profiles, maxits=ctx.maxits, rtol=ctx.rtol)
    R = eq.R; Z = eq.Z; psi = eq.psi()
    cs = ax.contour(R, Z, psi, levels=24, colors="navy",
                    linewidths=0.6, alpha=0.7)
    # LCFS
    try:
        psi_b = eq.psi_bndry
        ax.contour(R, Z, psi, levels=[psi_b], colors="red",
                   linewidths=1.6)
    except Exception:
        pass
    # Wall
    ax.plot(np.append(ctx.tokamak.wall.R, ctx.tokamak.wall.R[0]),
            np.append(ctx.tokamak.wall.Z, ctx.tokamak.wall.Z[0]),
            "k-", linewidth=1.4, alpha=0.6)
    # Sensors
    types = np.asarray(layout.types)
    for t, c, m in [("BR", "tab:blue", "o"),
                    ("BZ", "tab:green", "s"),
                    ("flux", "tab:orange", "^")]:
        msk = types == t
        if msk.any():
            ax.plot(layout.R[msk], layout.Z[msk], m,
                    color=c, markersize=4, alpha=0.7, label=f"{t} ({msk.sum()})")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    ax.set_title("(d) JET-class equilibrium + sensors")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"Cramér–Rao floor on JET-class geometry  "
        f"({layout.m} sensors, σ={NOISE_REL*100:.1f}% rel.)",
        fontsize=13,
    )
    fig.tight_layout()
    fname = OUT_DIR / "cr_floor_jet_demo.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── Headline numbers ─────────────────────────────────────────────────
    print()
    print("─" * 76)
    print(" CR-FLOOR HEADLINE  (JET-class, 4-param θ, Kwak-like sensor density)")
    print("─" * 76)
    ratio_stiff_to_sloppy = sigma_cr[-1] / sigma_cr[0]
    print(f"   σ_CR(stiff)  = {sigma_cr[0]:.3e}")
    print(f"   σ_CR(sloppy) = {sigma_cr[-1]:.3e}")
    print(f"   Sloppy/stiff CR ratio: {ratio_stiff_to_sloppy:.1f}×")
    print(f"   Fisher condition κ(I) = {spec.condition:.2e}")
    print()
    if spec.rank_eps < fm.n_params:
        print(f"   Rank deficient: {spec.rank_eps}/{fm.n_params} modes "
              f"identifiable.  Remaining {fm.n_params - spec.rank_eps} "
              "mode(s) are at the prior-dominated regime; their σ_CR → ∞.")
    else:
        print(f"   Full rank ({spec.rank_eps}/{fm.n_params}).  All modes "
              f"identifiable; the sloppy mode has σ_CR {ratio_stiff_to_sloppy:.0f}× "
              "larger than the stiff one — this is the CR ceiling on the "
              "sloppy direction (where prior-driven shrinkage will dominate).")
    print("─" * 76)


if __name__ == "__main__":
    main()
