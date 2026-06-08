"""chapter7_scout.py --- first multimodality scout for Chapter 7.

QUESTION
--------
At a fixed plasma state theta on MAST-U, does the free-boundary GS
problem admit multiple converged equilibria distinguishable in their
poloidal flux structure but indistinguishable (or nearly so) in the
external sensor signals?  If yes, Chapter 7 of the thesis (global
multimodality) has empirical traction.  If no, Chapter 7 either
needs a more exotic regime or the thesis pivots to deepening
Chapters 5--6.

METHOD
------
For fixed theta = Theta.reference(mastu_config()), we run the FreeGS
Picard iteration from a battery of distinct initial conditions
(warm-start, zero, vertically reflected warm-start, several random
perturbations of the warm-start, and vertically shifted warm-start).
Each converged equilibrium is characterised by:
  - magnetic-axis position (R_ax, Z_ax)
  - psi at axis and boundary
  - plasma current I_p (verified by surface integral)
  - external sensor reading vector y

Pairwise distances in axis position, psi values, and y vector tell us
whether the runs converged to the same equilibrium or to distinct
branches.  The multimodality signature is large interior distance
(d_axis, d_psi) with small sensor distance (d_y).

VERDICT
-------
  - "single attractor": every non-failing initial condition lands on
    the same equilibrium; Chapter 7 needs a different scout regime
    (parameter sweep across known-fragile structures).
  - "multiple branches": at least one pair of converged equilibria
    differs interior-wise; if their sensor signatures also differ
    proportionally, the inverse problem is identifiable per branch
    but Chapter 7 needs to demonstrate sensor-confusable branches.
  - "MULTIMODAL": at least one pair differs interior-wise but has
    nearly identical sensor signatures.  This is the multimodality
    signature Chapter 7 hunts for; if found, commit to Chapters 7-9.

Outputs go to ``Free Boundary GS Results/chapter7_scout/``.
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
OUT_DIR = ROOT / "Free Boundary GS Results" / "chapter7_scout"
OUT_DIR.mkdir(parents=True, exist_ok=True)

from freegs import boundary, critical, equilibrium, jtor, picard
from free_boundary_gs import (
    mastu_config, DeviceContext, Theta, wall_sensors, ForwardMap,
)
from free_boundary_gs.forward import observe


# ── custom solver that takes psi_init explicitly ──────────────────────────

def solve_from_psi(ctx: DeviceContext, theta: Theta, psi_init,
                   rtol: float = 5e-3, maxits: int = 300):
    """FreeGS solve from a specified psi initial condition.
    Returns the converged Equilibrium or None on failure.
    """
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
            picard.solve(eq, profiles, maxits=maxits, rtol=rtol)
    except Exception:
        return None
    if eq.psi_axis is None or not np.all(np.isfinite(np.asarray(eq.psi()))):
        return None
    return eq


# ── magnetic-axis extractor matching demo_multi_device.py convention ──────

def find_axis(eq):
    """Returns (R_ax, Z_ax, psi_ax) for the dominant O-point."""
    try:
        opts, _xpts = critical.find_critical(
            eq.R, eq.Z, np.asarray(eq.psi()),
        )
    except Exception:
        return float("nan"), float("nan"), float("nan")
    if not opts:
        return float("nan"), float("nan"), float("nan")
    tgt = float(eq.psi_axis) if eq.psi_axis is not None else 0.0
    axis_o = min(opts, key=lambda o: abs(float(o[2]) - tgt))
    return float(axis_o[0]), float(axis_o[1]), float(axis_o[2])


# ── initial-condition battery ─────────────────────────────────────────────

def make_initial_conditions(psi_warm):
    nx, ny = psi_warm.shape
    scale  = float(np.max(np.abs(psi_warm)))
    rng    = np.random.default_rng(2026)
    inits  = [
        ("warm",            psi_warm.copy()),
        ("zero",            np.zeros_like(psi_warm)),
        ("z_flip",          psi_warm[:, ::-1].copy()),
        ("z_shift_up",      np.roll(psi_warm, +3, axis=1)),
        ("z_shift_dn",      np.roll(psi_warm, -3, axis=1)),
        ("rand_0.05_a",     psi_warm + 0.05 * scale * rng.standard_normal((nx, ny))),
        ("rand_0.10_a",     psi_warm + 0.10 * scale * rng.standard_normal((nx, ny))),
        ("rand_0.10_b",     psi_warm + 0.10 * scale * rng.standard_normal((nx, ny))),
        ("rand_0.20",       psi_warm + 0.20 * scale * rng.standard_normal((nx, ny))),
        ("rand_0.50",       psi_warm + 0.50 * scale * rng.standard_normal((nx, ny))),
    ]
    return inits


# ── experiment ────────────────────────────────────────────────────────────

THRESHOLDS = dict(
    axis_pos_m   = 0.01,    # 1 cm = different magnetic-axis location
    psi_rel      = 0.05,    # 5% relative diff in psi_axis = different branch
    y_rel        = 0.01,    # 1% rel diff in y = sensor-distinguishable
)

def pairwise_compare(r1, r2):
    d_pos = float(np.hypot(r1["R_axis"] - r2["R_axis"],
                            r1["Z_axis"] - r2["Z_axis"]))
    psi_scale = max(abs(r1["psi_axis"]), abs(r2["psi_axis"]), 1e-12)
    d_psi = abs(r1["psi_axis"] - r2["psi_axis"]) / psi_scale
    y_scale = max(np.linalg.norm(r1["y"]), np.linalg.norm(r2["y"]), 1e-12)
    d_y   = float(np.linalg.norm(r1["y"] - r2["y"]) / y_scale)
    same_interior = d_pos < THRESHOLDS["axis_pos_m"] and d_psi < THRESHOLDS["psi_rel"]
    same_sensors  = d_y < THRESHOLDS["y_rel"]
    return d_pos, d_psi, d_y, same_interior, same_sensors


def main():
    print("=" * 80)
    print(" Chapter 7 scout  ---  MAST-U multi-start at theta_ref")
    print("=" * 80)
    print(f"  Thresholds: axis_pos < {THRESHOLDS['axis_pos_m']*100:.1f} cm, "
          f"psi_rel < {THRESHOLDS['psi_rel']*100:.1f}%, "
          f"y_rel < {THRESHOLDS['y_rel']*100:.1f}%")
    print()

    # ── build MAST-U context once ────────────────────────────────────────
    print(" Building MAST-U DeviceContext (shape control) ...")
    t0 = time.perf_counter()
    ctx = DeviceContext(mastu_config())
    layout = wall_sensors(ctx, n_bprobes=24, n_flux_loops=16)
    fm = ForwardMap(ctx, layout)
    theta = Theta.reference(mastu_config())
    print(f"  context built in {time.perf_counter()-t0:.1f} s.  "
          f"sensors m = {layout.m}")
    print()

    inits = make_initial_conditions(ctx._psi_warm)

    # ── run each initial condition ───────────────────────────────────────
    print(" Running each initial condition through Picard:")
    print("-" * 80)
    results = []
    for name, psi_init in inits:
        t0 = time.perf_counter()
        eq = solve_from_psi(ctx, theta, psi_init)
        dt = time.perf_counter() - t0
        if eq is None:
            print(f"   [{name:<14s}]  FAILED  ({dt*1000:.0f} ms)")
            continue
        R_ax, Z_ax, psi_ax = find_axis(eq)
        psi_bnd = float(eq.psi_bndry) if eq.psi_bndry is not None else float("nan")
        Ip = float(eq.plasmaCurrent())
        y = observe(eq, layout)
        print(f"   [{name:<14s}]  ({dt*1000:.0f} ms)   "
              f"R_ax={R_ax:6.3f}  Z_ax={Z_ax:+6.3f}  "
              f"psi_ax={psi_ax:+7.3f}  Ip={Ip/1e6:5.2f} MA")
        results.append(dict(
            name=name,
            psi=np.asarray(eq.psi()).copy(),
            R_axis=R_ax, Z_axis=Z_ax,
            psi_axis=psi_ax, psi_bnd=psi_bnd,
            Ip=Ip, y=y,
        ))
    print()
    n_ok = len(results)
    print(f"  {n_ok}/{len(inits)} initial conditions converged.")
    print()

    # ── pairwise comparison ──────────────────────────────────────────────
    print(" Pairwise comparison:")
    print("-" * 80)
    print(f"   {'A':>14s}  {'B':<14s}  "
          f"{'d_pos[m]':>10s}  {'d_psi':>9s}  {'d_y':>9s}  verdict")
    print("-" * 80)
    multimodal_pairs = []
    for i, r1 in enumerate(results):
        for r2 in results[i+1:]:
            d_pos, d_psi, d_y, same_int, same_y = pairwise_compare(r1, r2)
            if same_int and same_y:
                tag = "same equilibrium"
            elif same_int and not same_y:
                tag = "same eq, jitter y"
            elif (not same_int) and same_y:
                tag = "MULTIMODAL"
                multimodal_pairs.append((r1, r2, d_pos, d_psi, d_y))
            else:
                tag = "different + visible"
            print(f"   {r1['name']:>14s}  {r2['name']:<14s}  "
                  f"{d_pos:>10.4f}  {d_psi:>9.4f}  {d_y:>9.4f}  {tag}")
    print()

    # ── visualise a representative grid ──────────────────────────────────
    n_plot = min(len(results), 10)
    rows = 2
    cols = (n_plot + 1) // rows
    fig, axes = plt.subplots(rows, cols, figsize=(3.5*cols, 7))
    R_grid = ctx.tokamak.R if hasattr(ctx.tokamak, "R") else None
    Z_grid = ctx.tokamak.Z if hasattr(ctx.tokamak, "Z") else None
    for ax, r in zip(axes.flat if rows > 1 else [axes], results[:n_plot]):
        psi = r["psi"].T
        cf = ax.contourf(psi, levels=25, cmap="RdBu_r")
        plt.colorbar(cf, ax=ax, shrink=0.7)
        ax.set_title(f"{r['name']}\n"
                     f"$\\psi_{{ax}}$={r['psi_axis']:.2f}  "
                     f"$Z_{{ax}}$={r['Z_axis']:.2f}m",
                     fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.flat[n_plot:]:
        ax.set_visible(False)
    fig.suptitle("Chapter 7 scout: converged $\\psi$ across initial conditions "
                 f"(MAST-U, $\\theta=\\theta^{{ref}}$)", fontsize=11)
    fig.tight_layout()
    fname = OUT_DIR / "chapter7_scout_psi_grid.png"
    fig.savefig(fname, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── save raw arrays ──────────────────────────────────────────────────
    np.savez(
        OUT_DIR / "chapter7_scout_results.npz",
        names    = np.array([r["name"]      for r in results]),
        R_axis   = np.array([r["R_axis"]    for r in results]),
        Z_axis   = np.array([r["Z_axis"]    for r in results]),
        psi_axis = np.array([r["psi_axis"]  for r in results]),
        psi_bnd  = np.array([r["psi_bnd"]   for r in results]),
        Ip       = np.array([r["Ip"]        for r in results]),
        y        = np.stack([r["y"]         for r in results]),
        psi      = np.stack([r["psi"]       for r in results]),
    )
    print(f"  Saved {(OUT_DIR / 'chapter7_scout_results.npz').relative_to(ROOT)}")

    # ── verdict ──────────────────────────────────────────────────────────
    print()
    print("─" * 80)
    print(" CHAPTER 7 SCOUT VERDICT")
    print("─" * 80)
    if multimodal_pairs:
        print(f"   MULTIMODAL: {len(multimodal_pairs)} pair(s) found with")
        print("   distinguishable interior but indistinguishable sensors.")
        print("   --> Chapter 7 has empirical traction; commit to 7-9.")
        for r1, r2, d_pos, d_psi, d_y in multimodal_pairs[:3]:
            print(f"      ({r1['name']}, {r2['name']}): d_pos={d_pos:.3f} m, "
                  f"d_psi={d_psi:.3f}, d_y={d_y:.4f}")
    else:
        # Check whether any two-pair was "different + visible"
        any_diff = False
        for i, r1 in enumerate(results):
            for r2 in results[i+1:]:
                d_pos, d_psi, d_y, same_int, _ = pairwise_compare(r1, r2)
                if not same_int:
                    any_diff = True
                    break
            if any_diff:
                break
        if not any_diff:
            print("   SINGLE ATTRACTOR: all initial conditions converge to the")
            print("   same equilibrium.  At theta_ref, no multimodality.")
            print("   --> Chapter 7 needs parameter-sweep / deflation scout.")
        else:
            print("   DIFFERENT BRANCHES FOUND, but sensors distinguish them.")
            print("   --> Chapter 7 needs a regime where sensors are degenerate.")
    print("─" * 80)


if __name__ == "__main__":
    main()
