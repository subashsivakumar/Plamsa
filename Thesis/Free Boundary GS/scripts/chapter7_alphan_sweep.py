"""chapter7_alphan_sweep.py --- third scout, sweep along a STIFF direction.

The first two scouts (multi-start at theta_ref, paxis sweep) both
came back single-attractor.  Paxis is the universal sloppy direction
from Section 7, so sweeping it does not move the equilibrium much ---
it is the wrong test for bifurcations.  The stiff directions
(alpha_m, alpha_n) are where parameter changes actually reshape the
profile and the LCFS, so any fold bifurcation should be detectable
there.

This third scout sweeps alpha_n from 0.5 to 5.0 (default 2.0,
giving a >2x range in each direction from the default) with the
same forward/backward continuation as the paxis sweep, and reports
hysteresis at each point.

Three negative scouts (multi-start, sloppy sweep, stiff sweep) would
justify pivoting to the finite-amplitude-sloppy-pair fallback for
Chapter 7 with high confidence.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Free Boundary GS"))
OUT_DIR = ROOT / "Free Boundary GS Results" / "chapter7_alphan_sweep"
OUT_DIR.mkdir(parents=True, exist_ok=True)

from freegs import boundary, critical, equilibrium, jtor, picard
from free_boundary_gs import mastu_config, DeviceContext, Theta, wall_sensors
from free_boundary_gs.forward import observe


ALPHAN_RANGE = (0.5, 5.0)
N_POINTS = 20


def solve_at(ctx, theta, psi_init):
    eq = equilibrium.Equilibrium(
        tokamak=ctx.tokamak,
        Rmin=ctx.device.R_min, Rmax=ctx.device.R_max,
        Zmin=ctx.device.Z_min, Zmax=ctx.device.Z_max,
        nx=ctx.nx, ny=ctx.ny,
        psi=None if psi_init is None else psi_init.copy(),
        boundary=boundary.freeBoundary,
    )
    profiles = jtor.ConstrainPaxisIp(
        eq, theta.paxis, theta.Ip, ctx.device.fvac,
        alpha_m=theta.alpha_m, alpha_n=theta.alpha_n,
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            picard.solve(eq, profiles, maxits=300, rtol=5e-3)
    except Exception:
        return None
    if eq.psi_axis is None or not np.all(np.isfinite(np.asarray(eq.psi()))):
        return None
    return eq


def extract_state(eq, layout):
    psi = np.asarray(eq.psi()).copy()
    try:
        opts, _ = critical.find_critical(eq.R, eq.Z, psi)
        tgt = float(eq.psi_axis) if eq.psi_axis is not None else 0.0
        axis_o = min(opts, key=lambda o: abs(float(o[2]) - tgt))
        R_ax, Z_ax = float(axis_o[0]), float(axis_o[1])
    except Exception:
        R_ax, Z_ax = float("nan"), float("nan")
    return dict(
        psi=psi,
        R_ax=R_ax, Z_ax=Z_ax,
        psi_axis=float(eq.psi_axis) if eq.psi_axis is not None else float("nan"),
        Ip=float(eq.plasmaCurrent()),
        y=observe(eq, layout),
    )


def main():
    print("=" * 80)
    print(" Chapter 7 scout #3  --  alpha_n sweep (stiff direction) on MAST-U")
    print("=" * 80)

    cfg = mastu_config()
    paxis_ref = cfg.shape_control_paxis
    Ip_ref    = cfg.shape_control_Ip

    print(f"  Building DeviceContext (one shape-control solve) ...")
    t0 = time.perf_counter()
    ctx = DeviceContext(cfg)
    layout = wall_sensors(ctx, n_bprobes=24, n_flux_loops=16)
    print(f"  done in {time.perf_counter()-t0:.1f} s.  sensors m = {layout.m}")
    print()

    alphan_vals = np.linspace(ALPHAN_RANGE[0], ALPHAN_RANGE[1], N_POINTS)
    print(f"  alpha_n range:  {ALPHAN_RANGE[0]} -- {ALPHAN_RANGE[1]}  "
          f"(default 2.0)")
    print(f"  N_points:       {N_POINTS}")
    print(f"  Other params:   paxis={paxis_ref:.2e} Pa, "
          f"Ip={Ip_ref:.2e} A, alpha_m=1.0")
    print()

    # ── forward sweep ───────────────────────────────────────────────────
    print(" Forward sweep (small -> large alpha_n, warm-start continuation):")
    print("-" * 80)
    forward, t_total = [], 0.0
    psi_init = ctx._psi_warm.copy()
    for a in alphan_vals:
        theta = Theta(paxis=paxis_ref, Ip=Ip_ref, alpha_m=1.0,
                      alpha_n=float(a))
        t0 = time.perf_counter()
        eq = solve_at(ctx, theta, psi_init)
        dt = time.perf_counter() - t0
        t_total += dt
        if eq is None:
            print(f"   alpha_n={a:.3f}  FAILED ({dt*1000:.0f} ms)")
            forward.append(None)
            continue
        rec = extract_state(eq, layout)
        rec["alpha_n"] = float(a)
        forward.append(rec)
        psi_init = rec["psi"]
        print(f"   alpha_n={a:.3f}  psi_ax={rec['psi_axis']:+.3f}  "
              f"R_ax={rec['R_ax']:.3f}  Z_ax={rec['Z_ax']:+.3f}  "
              f"({dt*1000:.0f} ms)")
    print(f"  forward total: {t_total:.1f} s")
    print()

    # ── backward sweep ─────────────────────────────────────────────────
    print(" Backward sweep (large -> small alpha_n, warm-start continuation):")
    print("-" * 80)
    last_ok = next((r for r in reversed(forward) if r is not None), None)
    if last_ok is None:
        print(" Forward sweep failed entirely; aborting.")
        return
    psi_init = last_ok["psi"].copy()
    backward_rev, t_total = [], 0.0
    for a in alphan_vals[::-1]:
        theta = Theta(paxis=paxis_ref, Ip=Ip_ref, alpha_m=1.0,
                      alpha_n=float(a))
        t0 = time.perf_counter()
        eq = solve_at(ctx, theta, psi_init)
        dt = time.perf_counter() - t0
        t_total += dt
        if eq is None:
            print(f"   alpha_n={a:.3f}  FAILED ({dt*1000:.0f} ms)")
            backward_rev.append(None)
            continue
        rec = extract_state(eq, layout)
        rec["alpha_n"] = float(a)
        backward_rev.append(rec)
        psi_init = rec["psi"]
        print(f"   alpha_n={a:.3f}  psi_ax={rec['psi_axis']:+.3f}  "
              f"R_ax={rec['R_ax']:.3f}  Z_ax={rec['Z_ax']:+.3f}  "
              f"({dt*1000:.0f} ms)")
    backward = backward_rev[::-1]
    print(f"  backward total: {t_total:.1f} s")
    print()

    # ── hysteresis ─────────────────────────────────────────────────────
    print(" Forward vs backward at each alpha_n (hysteresis check):")
    print("-" * 80)
    print(f"   {'alpha_n':>10s}  {'d_psi_ax':>10s}  {'d_psi_field':>13s}  "
          f"{'d_y':>10s}  verdict")
    print("-" * 80)
    hp = []
    for f, b in zip(forward, backward):
        if f is None or b is None:
            continue
        d_axis  = abs(f["psi_axis"] - b["psi_axis"]) / max(abs(f["psi_axis"]), 1e-12)
        d_field = float(np.linalg.norm(f["psi"] - b["psi"]) /
                        max(np.linalg.norm(f["psi"]), 1e-12))
        d_y     = float(np.linalg.norm(f["y"] - b["y"]) /
                        max(np.linalg.norm(f["y"]), 1e-12))
        if d_field > 0.05:
            tag = "HYSTERESIS"
        elif d_field > 0.01:
            tag = "marginal"
        else:
            tag = "consistent"
        hp.append(dict(alpha_n=f["alpha_n"], d_axis=d_axis,
                        d_field=d_field, d_y=d_y, tag=tag))
        print(f"   {f['alpha_n']:>10.3f}  {d_axis:>10.4f}  "
              f"{d_field:>13.5f}  {d_y:>10.5f}  {tag}")
    print()

    # ── plot ────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    a_f   = np.array([f["alpha_n"]  for f in forward if f is not None])
    a_b   = np.array([b["alpha_n"]  for b in backward if b is not None])
    pa_f  = np.array([f["psi_axis"] for f in forward if f is not None])
    pa_b  = np.array([b["psi_axis"] for b in backward if b is not None])
    R_f   = np.array([f["R_ax"]     for f in forward if f is not None])
    R_b   = np.array([b["R_ax"]     for b in backward if b is not None])
    Z_f   = np.array([f["Z_ax"]     for f in forward if f is not None])
    Z_b   = np.array([b["Z_ax"]     for b in backward if b is not None])

    ax = axes[0, 0]
    ax.plot(a_f, pa_f, "o-", color="tab:blue", label="forward",
            markersize=7)
    ax.plot(a_b, pa_b, "s--", color="tab:red", label="backward",
            markersize=7, alpha=0.7)
    ax.axvline(2.0, color="k", linestyle=":", alpha=0.5,
               label=r"$\alpha_n=2$ (default)")
    ax.set_xlabel(r"$\alpha_n$")
    ax.set_ylabel(r"$\psi_{\rm ax}$ [Wb/rad]")
    ax.set_title(r"$\psi_{\rm ax}$ vs $\alpha_n$")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(a_f, R_f, "o-", color="tab:blue", label="R_ax fwd",
            markersize=7)
    ax.plot(a_b, R_b, "s--", color="tab:red", label="R_ax bwd",
            markersize=7, alpha=0.7)
    ax.axvline(2.0, color="k", linestyle=":", alpha=0.5)
    ax.set_xlabel(r"$\alpha_n$")
    ax.set_ylabel(r"$R_{\rm ax}$ [m]")
    ax.set_title(r"$R_{\rm ax}$ vs $\alpha_n$")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(a_f, Z_f, "o-", color="tab:blue", label="Z_ax fwd",
            markersize=7)
    ax.plot(a_b, Z_b, "s--", color="tab:red", label="Z_ax bwd",
            markersize=7, alpha=0.7)
    ax.axvline(2.0, color="k", linestyle=":", alpha=0.5)
    ax.set_xlabel(r"$\alpha_n$")
    ax.set_ylabel(r"$Z_{\rm ax}$ [m]")
    ax.set_title(r"$Z_{\rm ax}$ vs $\alpha_n$")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ans  = np.array([h["alpha_n"]  for h in hp])
    dfs  = np.array([h["d_field"]  for h in hp])
    ax.semilogy(ans, np.maximum(dfs, 1e-7), "o-",
                color="tab:purple", markersize=7)
    ax.axhline(0.05, color="red", linestyle="--", label="5% threshold")
    ax.axhline(0.01, color="green", linestyle="--", label="1% threshold")
    ax.axvline(2.0, color="k", linestyle=":", alpha=0.5,
               label=r"$\alpha_n=2$")
    ax.set_xlabel(r"$\alpha_n$")
    ax.set_ylabel(r"$\|\psi_{\rm fwd}-\psi_{\rm bwd}\|/\|\psi_{\rm fwd}\|$")
    ax.set_title("Hysteresis (forward vs backward field distance)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which="both")

    fig.suptitle(
        rf"Chapter 7 scout #3 --- $\alpha_n$ sweep on MAST-U "
        rf"({N_POINTS} points, range [{ALPHAN_RANGE[0]}, {ALPHAN_RANGE[1]}])",
        fontsize=12,
    )
    fig.tight_layout()
    fname = OUT_DIR / "chapter7_alphan_sweep.png"
    fig.savefig(fname, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    np.savez(
        OUT_DIR / "chapter7_alphan_sweep_results.npz",
        alphan_vals=alphan_vals,
        psi_ax_fwd=pa_f, psi_ax_bwd=pa_b,
        R_ax_fwd=R_f, R_ax_bwd=R_b,
        Z_ax_fwd=Z_f, Z_ax_bwd=Z_b,
    )
    print(f"  Saved {(OUT_DIR/'chapter7_alphan_sweep_results.npz').relative_to(ROOT)}")

    # ── verdict ────────────────────────────────────────────────────────
    print()
    print("─" * 80)
    print(" SCOUT #3 VERDICT  --  alpha_n (stiff) sweep")
    print("─" * 80)
    n_hyst = sum(1 for h in hp if h["d_field"] > 0.05)
    n_marg = sum(1 for h in hp if 0.01 < h["d_field"] <= 0.05)
    print(f"   Out of {len(hp)} alpha_n values:")
    print(f"     hysteresis (d_field > 5%): {n_hyst}")
    print(f"     marginal   (1-5%):         {n_marg}")
    print(f"     consistent (< 1%):         {len(hp)-n_hyst-n_marg}")
    print()
    if n_hyst == 0 and n_marg == 0:
        print("   NO FOLD BIFURCATIONS detected along the alpha_n stiff direction.")
        print(f"   Three independent scouts (multi-start, paxis, alpha_n) all")
        print(f"   single-attractor on MAST-U.")
        print()
        print("   --> Free-boundary GS at typical MAST-U operating points is")
        print("       a unique-equilibrium regime under shape-controlled coils.")
        print("       The bifurcation-multimodality story (Chapter 7) needs")
        print("       either a more exotic regime (free coils, X-point near")
        print("       vessel) or a pivot to the finite-amplitude-sloppy-pair")
        print("       fallback.")
    elif n_hyst > 0:
        print(f"   {n_hyst} alpha_n point(s) show hysteresis > 5%.")
        print("   --> Possible fold bifurcation; investigate with multi-start")
        print("       at the suspected fold.")
    else:
        print(f"   {n_marg} marginal point(s) (1-5% hysteresis).")
        print("   --> Refine the sweep around marginal values to confirm.")
    print("─" * 80)


if __name__ == "__main__":
    main()
