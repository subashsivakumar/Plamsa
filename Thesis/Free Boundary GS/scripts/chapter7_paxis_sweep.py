"""chapter7_paxis_sweep.py --- second multimodality scout (parameter sweep).

The first scout (chapter7_scout.py + chapter7_followup.py) established
that MAST-U at theta_ref has a SINGLE converged equilibrium under
shape-controlled coils.  This second scout tests whether
\emph{some} parameter value within the physical operating range admits
multiple equilibria, using forward-backward continuation to look for
hysteresis (the signature of a fold bifurcation).

METHOD
------
We sweep paxis (the universal sloppy direction from Section 7) over a
0.2x to 3.0x range around the reference value, doing two passes:

  - Forward pass: small paxis -> large paxis, using the previous
    converged psi as warm-start at each step.
  - Backward pass: large paxis -> small paxis, same continuation.

At each paxis we record psi_axis, magnetic-axis position (R_ax, Z_ax),
the full psi field, and the sensor reading vector y.

After both passes we compute at each paxis the field-level distance
between the forward and backward solutions:

    d_psi_field(p) = ||psi_fwd(p) - psi_bwd(p)|| / ||psi_fwd(p)||

A fold bifurcation between paxis_a and paxis_b would force the
continuation to ``jump'' onto a different branch when sweeping in one
direction; the other direction stays on its own branch.  This produces
hysteresis: d_psi_field substantially > 0 over an interval of paxis.

VERDICT
-------
  - "no hysteresis" everywhere: single-attractor over the swept range.
  - "hysteresis" in some interval: candidate fold bifurcation; report
    the interval and the magnitude of the field difference.

Output: ``Free Boundary GS Results/chapter7_paxis_sweep/``.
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
OUT_DIR = ROOT / "Free Boundary GS Results" / "chapter7_paxis_sweep"
OUT_DIR.mkdir(parents=True, exist_ok=True)

from freegs import boundary, critical, equilibrium, jtor, picard
from free_boundary_gs import (
    mastu_config, DeviceContext, Theta, wall_sensors,
)
from free_boundary_gs.forward import observe


PAXIS_RANGE_FACTOR = (0.2, 3.0)
N_POINTS = 20


# ── solver helper ────────────────────────────────────────────────────────

def solve_at(ctx: DeviceContext, theta: Theta, psi_init):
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
    """Pack a converged Equilibrium into a record dict."""
    psi = np.asarray(eq.psi()).copy()
    try:
        opts, _ = critical.find_critical(eq.R, eq.Z, psi)
        tgt = float(eq.psi_axis) if eq.psi_axis is not None else 0.0
        axis_o = min(opts, key=lambda o: abs(float(o[2]) - tgt))
        R_ax, Z_ax = float(axis_o[0]), float(axis_o[1])
    except Exception:
        R_ax, Z_ax = float("nan"), float("nan")
    psi_ax = float(eq.psi_axis) if eq.psi_axis is not None else float("nan")
    psi_bn = float(eq.psi_bndry) if eq.psi_bndry is not None else float("nan")
    Ip     = float(eq.plasmaCurrent())
    y      = observe(eq, layout)
    return dict(
        psi=psi, R_ax=R_ax, Z_ax=Z_ax,
        psi_axis=psi_ax, psi_bnd=psi_bn, Ip=Ip, y=y,
    )


# ── experiment ──────────────────────────────────────────────────────────

def main():
    print("=" * 80)
    print(" Chapter 7 scout #2  --  paxis sweep for fold bifurcations (MAST-U)")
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

    paxis_lo = PAXIS_RANGE_FACTOR[0] * paxis_ref
    paxis_hi = PAXIS_RANGE_FACTOR[1] * paxis_ref
    paxis_vals = np.geomspace(paxis_lo, paxis_hi, N_POINTS)

    print(f"  paxis range:   {paxis_lo:.2e} - {paxis_hi:.2e} Pa  "
          f"({PAXIS_RANGE_FACTOR[0]}x - {PAXIS_RANGE_FACTOR[1]}x of "
          f"paxis_ref={paxis_ref:.2e})")
    print(f"  N_points:      {N_POINTS}")
    print(f"  Ip fixed at:   {Ip_ref:.2e} A")
    print()

    # ── forward sweep ───────────────────────────────────────────────────
    print(" Forward sweep (small -> large paxis, warm-start continuation):")
    print("-" * 80)
    forward, t_total = [], 0.0
    psi_init = ctx._psi_warm.copy()
    for p in paxis_vals:
        theta = Theta(paxis=float(p), Ip=Ip_ref, alpha_m=1.0, alpha_n=2.0)
        t0 = time.perf_counter()
        eq = solve_at(ctx, theta, psi_init)
        dt = time.perf_counter() - t0
        t_total += dt
        if eq is None:
            print(f"   paxis={p:.2e}  FAILED  ({dt*1000:.0f} ms)")
            forward.append(None)
            continue
        rec = extract_state(eq, layout)
        rec["paxis"] = float(p)
        forward.append(rec)
        psi_init = rec["psi"]
        print(f"   paxis={p:.2e}  psi_ax={rec['psi_axis']:+.3f}  "
              f"R_ax={rec['R_ax']:.3f}  Z_ax={rec['Z_ax']:+.3f}  "
              f"({dt*1000:.0f} ms)")
    print(f"  forward total: {t_total:.1f} s")
    print()

    # ── backward sweep ──────────────────────────────────────────────────
    print(" Backward sweep (large -> small paxis, warm-start continuation):")
    print("-" * 80)
    # find last successful forward record to start from
    last_ok = next((r for r in reversed(forward) if r is not None), None)
    if last_ok is None:
        print(" Forward sweep failed entirely; aborting.")
        return
    psi_init = last_ok["psi"].copy()
    backward_rev, t_total = [], 0.0
    for p in paxis_vals[::-1]:
        theta = Theta(paxis=float(p), Ip=Ip_ref, alpha_m=1.0, alpha_n=2.0)
        t0 = time.perf_counter()
        eq = solve_at(ctx, theta, psi_init)
        dt = time.perf_counter() - t0
        t_total += dt
        if eq is None:
            print(f"   paxis={p:.2e}  FAILED  ({dt*1000:.0f} ms)")
            backward_rev.append(None)
            continue
        rec = extract_state(eq, layout)
        rec["paxis"] = float(p)
        backward_rev.append(rec)
        psi_init = rec["psi"]
        print(f"   paxis={p:.2e}  psi_ax={rec['psi_axis']:+.3f}  "
              f"R_ax={rec['R_ax']:.3f}  Z_ax={rec['Z_ax']:+.3f}  "
              f"({dt*1000:.0f} ms)")
    backward = backward_rev[::-1]
    print(f"  backward total: {t_total:.1f} s")
    print()

    # ── hysteresis analysis ─────────────────────────────────────────────
    print(" Forward vs backward at each paxis (hysteresis check):")
    print("-" * 80)
    print(f"   {'paxis':>10s}  {'d_psi_ax':>10s}  {'d_psi_field':>13s}  "
          f"{'d_y':>10s}  verdict")
    print("-" * 80)
    hyst = []
    for f, b in zip(forward, backward):
        if f is None or b is None:
            hyst.append(None)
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
        hyst.append(dict(paxis=f["paxis"], d_axis=d_axis,
                          d_field=d_field, d_y=d_y, tag=tag))
        print(f"   {f['paxis']:>10.3e}  {d_axis:>10.4f}  "
              f"{d_field:>13.5f}  {d_y:>10.5f}  {tag}")
    print()

    # ── plots ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    paxes_f = np.array([f["paxis"] for f in forward if f is not None])
    paxes_b = np.array([b["paxis"] for b in backward if b is not None])
    psi_ax_f = np.array([f["psi_axis"] for f in forward if f is not None])
    psi_ax_b = np.array([b["psi_axis"] for b in backward if b is not None])
    R_ax_f   = np.array([f["R_ax"]    for f in forward if f is not None])
    R_ax_b   = np.array([b["R_ax"]    for b in backward if b is not None])
    Z_ax_f   = np.array([f["Z_ax"]    for f in forward if f is not None])
    Z_ax_b   = np.array([b["Z_ax"]    for b in backward if b is not None])

    ax = axes[0, 0]
    ax.semilogx(paxes_f, psi_ax_f, "o-", color="tab:blue",
                label="forward", markersize=7)
    ax.semilogx(paxes_b, psi_ax_b, "s--", color="tab:red",
                label="backward", markersize=7, alpha=0.7)
    ax.axvline(paxis_ref, color="k", linestyle=":", alpha=0.5, label="paxis_ref")
    ax.set_xlabel("paxis [Pa]")
    ax.set_ylabel(r"$\psi_{\rm ax}$ [Wb/rad]")
    ax.set_title(r"$\psi_{\rm ax}$ vs paxis")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which="both")

    ax = axes[0, 1]
    ax.semilogx(paxes_f, R_ax_f, "o-", color="tab:blue",
                label="R_ax fwd", markersize=7)
    ax.semilogx(paxes_b, R_ax_b, "s--", color="tab:red",
                label="R_ax bwd", markersize=7, alpha=0.7)
    ax.axvline(paxis_ref, color="k", linestyle=":", alpha=0.5)
    ax.set_xlabel("paxis [Pa]")
    ax.set_ylabel(r"$R_{\rm ax}$ [m]")
    ax.set_title(r"$R_{\rm ax}$ vs paxis")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which="both")

    ax = axes[1, 0]
    ax.semilogx(paxes_f, Z_ax_f, "o-", color="tab:blue",
                label="Z_ax fwd", markersize=7)
    ax.semilogx(paxes_b, Z_ax_b, "s--", color="tab:red",
                label="Z_ax bwd", markersize=7, alpha=0.7)
    ax.axvline(paxis_ref, color="k", linestyle=":", alpha=0.5)
    ax.set_xlabel("paxis [Pa]")
    ax.set_ylabel(r"$Z_{\rm ax}$ [m]")
    ax.set_title(r"$Z_{\rm ax}$ vs paxis")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which="both")

    ax = axes[1, 1]
    hp = [h for h in hyst if h is not None]
    paxes_h = np.array([h["paxis"]   for h in hp])
    df_vals = np.array([h["d_field"] for h in hp])
    ax.loglog(paxes_h, df_vals, "o-", color="tab:purple",
              markersize=7)
    ax.axhline(0.05, color="red", linestyle="--", label="5% threshold")
    ax.axhline(0.01, color="green", linestyle="--", label="1% threshold")
    ax.axvline(paxis_ref, color="k", linestyle=":", alpha=0.5,
               label="paxis_ref")
    ax.set_xlabel("paxis [Pa]")
    ax.set_ylabel(r"$\|\psi_{\rm fwd} - \psi_{\rm bwd}\| / \|\psi_{\rm fwd}\|$")
    ax.set_title("Hysteresis: forward vs backward $\\psi$-field distance")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which="both")

    fig.suptitle(
        f"Chapter 7 scout #2 --- paxis sweep on MAST-U ({N_POINTS} points, "
        f"{PAXIS_RANGE_FACTOR[0]}x--{PAXIS_RANGE_FACTOR[1]}x range)",
        fontsize=12,
    )
    fig.tight_layout()
    fname = OUT_DIR / "chapter7_paxis_sweep.png"
    fig.savefig(fname, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── save raw ────────────────────────────────────────────────────────
    np.savez(
        OUT_DIR / "chapter7_paxis_sweep_results.npz",
        paxis_vals=paxis_vals,
        psi_ax_fwd=psi_ax_f, psi_ax_bwd=psi_ax_b,
        R_ax_fwd=R_ax_f, R_ax_bwd=R_ax_b,
        Z_ax_fwd=Z_ax_f, Z_ax_bwd=Z_ax_b,
        psi_fwd=np.stack([f["psi"] for f in forward if f is not None]),
        psi_bwd=np.stack([b["psi"] for b in backward if b is not None]),
        y_fwd=np.stack([f["y"] for f in forward if f is not None]),
        y_bwd=np.stack([b["y"] for b in backward if b is not None]),
    )
    print(f"  Saved {(OUT_DIR/'chapter7_paxis_sweep_results.npz').relative_to(ROOT)}")

    # ── verdict ────────────────────────────────────────────────────────
    print()
    print("─" * 80)
    print(" SCOUT #2 VERDICT  --  paxis sweep")
    print("─" * 80)
    n_hyst = sum(1 for h in hp if h["d_field"] > 0.05)
    n_marg = sum(1 for h in hp if 0.01 < h["d_field"] <= 0.05)
    print(f"   Out of {len(hp)} paxis values:")
    print(f"     hysteresis (d_field > 5%): {n_hyst}")
    print(f"     marginal   (1-5%):         {n_marg}")
    print(f"     consistent (< 1%):         {len(hp) - n_hyst - n_marg}")
    print()
    if n_hyst == 0 and n_marg == 0:
        print("   NO FOLD BIFURCATIONS detected in paxis.")
        print(f"   Forward and backward sweeps agree to <1% in psi-field across")
        print(f"   the full {PAXIS_RANGE_FACTOR[0]}x to {PAXIS_RANGE_FACTOR[1]}x"
              f" range.")
        print("   --> Free-boundary GS on MAST-U is single-attractor in paxis")
        print("       within physical operating limits.  Chapter 7 should")
        print("       either sweep different parameters (alpha_n, Ip), use")
        print("       deflation, or pivot to the finite-amplitude-sloppy-pair")
        print("       fallback story.")
    elif n_hyst > 0:
        print(f"   {n_hyst} paxis point(s) show hysteresis > 5%.")
        print("   --> Possible fold bifurcation; investigate with multi-start")
        print("       at the suspected fold.")
    else:
        print(f"   {n_marg} marginal point(s) with hysteresis 1-5%.")
        print("   --> Inconclusive; refine the sweep around marginal values.")
    print("─" * 80)


if __name__ == "__main__":
    main()
