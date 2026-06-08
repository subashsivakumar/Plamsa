"""demo_multi_device.py — visualize free-boundary equilibria on MAST-U,
DIII-D, and ITER side by side.

Builds a DeviceContext + wall sensor layout for each, evaluates the
ForwardMap at the reference θ, and produces:

  - free_boundary_gs_multidevice_equilibria.png — 1×3 panel of ψ
    contours with LCFS, magnetic axis, coils, and wall sensors
    overlaid for each device

  - free_boundary_gs_multidevice_sensors.png — sensor observation
    vectors per device, plotted as bar plots (B_R, B_Z, ψ)

Outputs go to ``Free Boundary GS Results/``.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Free Boundary GS"))

from freegs import critical
from free_boundary_gs import (
    mastu_config, diiid_config, iter_lit_config,
    DeviceContext, wall_sensors, ForwardMap, Theta, solve_equilibrium,
)


DEVICES = [
    ("MAST-U",  mastu_config),
    ("DIII-D",  diiid_config),
    ("ITER",    iter_lit_config),
]

N_BPROBES    = 24
N_FLUX_LOOPS = 16


def main():
    print("=" * 70)
    print("Multi-device free-boundary demo (MAST-U / DIII-D / ITER)")
    print("=" * 70)

    out_dir = ROOT / "Free Boundary GS Results"
    out_dir.mkdir(exist_ok=True)

    # ── Build all three contexts + reference equilibria ──────────────
    payload = []
    for name, fac in DEVICES:
        dev = fac()
        print(f"\n[{name}] setup …")
        t0 = time.perf_counter()
        ctx = DeviceContext(dev)
        layout = wall_sensors(ctx, n_bprobes=N_BPROBES, n_flux_loops=N_FLUX_LOOPS)
        fm = ForwardMap(ctx, layout)
        th = Theta.reference(dev)
        eq = solve_equilibrium(ctx, th)
        y = fm(th)
        t_dev = time.perf_counter() - t0
        print(f"  setup + ref solve: {t_dev:.2f}s")
        print(f"  I_p = {eq.plasmaCurrent()/1e6:.2f} MA  | "
              f"axis = ({eq.psi_axis:.2f} Wb/rad)  | "
              f"sensors m = {layout.m}")
        payload.append(dict(
            name=name, dev=dev, ctx=ctx, layout=layout, fm=fm,
            theta=th, eq=eq, y=y,
        ))

    # ── Figure 1: equilibrium overlays per device ─────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    for ax, p in zip(axes, payload):
        eq, dev, ctx = p["eq"], p["dev"], p["ctx"]
        RR, ZZ = np.meshgrid(eq.R[:, 0], eq.Z[0, :], indexing="xy")
        psi = np.asarray(eq.psi()).T

        # Filled ψ contours
        cf = ax.contourf(RR, ZZ, psi, levels=25, cmap="viridis", alpha=0.85)
        plt.colorbar(cf, ax=ax, shrink=0.7, label=r"$\psi$ [Wb/rad]")

        # Find correct plasma axis among the multiple O-points
        opt, xpt = critical.find_critical(eq.R, eq.Z, np.asarray(eq.psi()))
        tgt = float(eq.psi_axis)
        axis_o = min(opt, key=lambda o: abs(float(o[2]) - tgt))
        R_ax, Z_ax = float(axis_o[0]), float(axis_o[1])

        # ψ_norm contours (need recomputed normalised flux)
        if eq.psi_bndry is not None:
            pn = (np.asarray(eq.psi()) - tgt) / (eq.psi_bndry - tgt)
            pn = np.clip(pn, 0, 1.5).T
            ax.contour(RR, ZZ, pn, levels=[0.5, 0.7, 0.85, 0.95],
                       colors="white", linewidths=0.7, alpha=0.85)
            ax.contour(RR, ZZ, pn, levels=[1.0 - 1e-3],
                       colors="red", linewidths=2.0)

        # Magnetic axis
        ax.plot(R_ax, Z_ax, "x", color="yellow", markersize=12, mew=2.5)

        # Coils
        for cname, coil in ctx.tokamak.coils:
            if hasattr(coil, "R") and not hasattr(coil.R, "__len__"):
                Rc, Zc = float(coil.R), float(coil.Z)
                col = "tab:red" if coil.current > 0 else "tab:blue"
                ax.scatter([Rc], [Zc], marker="s", s=70, c=col,
                           edgecolor="black", linewidth=0.6, zorder=10)
            elif hasattr(coil, "R"):
                Rc = np.asarray(coil.R, dtype=float)
                Zc = np.asarray(coil.Z, dtype=float)
                col = "tab:red" if coil.current > 0 else "tab:blue"
                ax.scatter(Rc, Zc, marker="s", s=15, c=col,
                           edgecolor="black", linewidth=0.3, zorder=10, alpha=0.6)

        # Wall
        if ctx.tokamak.wall is not None:
            wR = np.asarray(ctx.tokamak.wall.R)
            wZ = np.asarray(ctx.tokamak.wall.Z)
            ax.plot(np.append(wR, wR[0]), np.append(wZ, wZ[0]),
                    color="white", linestyle="--", lw=1.0, alpha=0.85, label="wall")

        # Sensors
        layout = p["layout"]
        types = np.asarray(layout.types)
        for mk, t in [("o", "BR"), ("^", "BZ"), ("D", "flux")]:
            mask = types == t
            if mask.any():
                ax.scatter(layout.R[mask], layout.Z[mask],
                           marker=mk, s=14, c="black",
                           edgecolor="white", linewidth=0.2, zorder=11)

        ax.set_xlim(dev.R_min, dev.R_max)
        ax.set_ylim(dev.Z_min, dev.Z_max)
        ax.set_aspect("equal")
        ax.set_xlabel("R [m]")
        ax.set_ylabel("Z [m]")
        ax.set_title(f"{p['name']}  |  $I_p$ = {eq.plasmaCurrent()/1e6:.2f} MA")
        ax.grid(True, alpha=0.3, linewidth=0.4)

    fig.suptitle("Free-boundary equilibria at θ_ref across three tokamaks",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    f1 = out_dir / "free_boundary_gs_multidevice_equilibria.png"
    fig.savefig(f1, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {f1.name}")

    # ── Figure 2: observation vectors per device ──────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=False)
    for ax, p in zip(axes, payload):
        y = p["y"]
        types = np.asarray(p["layout"].types)
        idx = np.arange(len(y))
        colors = ["tab:blue" if t == "BR"
                  else "tab:orange" if t == "BZ"
                  else "tab:green" for t in types]
        ax.bar(idx, y, color=colors, edgecolor="black", linewidth=0.3)
        ax.set_title(f"{p['name']}  --  sensor observations y = G(θ_ref)  (m = {len(y)})")
        ax.set_xlabel("sensor index")
        ax.set_ylabel("y_i")
        ax.grid(True, axis="y", alpha=0.3)
        # Legend (one-time per panel)
        from matplotlib.patches import Patch
        ax.legend(handles=[
            Patch(facecolor="tab:blue",   label="B_R"),
            Patch(facecolor="tab:orange", label="B_Z"),
            Patch(facecolor="tab:green",  label="ψ (flux loop)"),
        ], loc="upper right", fontsize=8)

    fig.tight_layout()
    f2 = out_dir / "free_boundary_gs_multidevice_sensors.png"
    fig.savefig(f2, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {f2.name}")

    print("\n" + "=" * 70)
    print("Done.  Figures in Free Boundary GS Results/")
    print("=" * 70)


if __name__ == "__main__":
    main()
