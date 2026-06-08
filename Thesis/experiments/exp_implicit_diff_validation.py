"""exp_implicit_diff_validation — validate implicit-diff Jacobians against FD.

Compares the implicit-function-theorem Jacobian ``dy/dtheta`` (one FreeGS solve +
matrix-free sensitivity; :mod:`thesis_gs.solver.implicit_diff`) against the
central-difference reference ``ForwardMap.jacobian`` (``2*d`` full solves) on real
ITER free-boundary equilibria.

For each sampled theta it records wall-clock timings (forward solve, implicit
Jacobian, FD Jacobian), the relative Jacobian error, and conditioning diagnostics
(Picard-map spectral radius, sensitivity iterations). Accuracy is solver-tolerance
limited (error ~ a few hundred x rtol), so run tight (``--rtol 1e-8``) to test the
``< 1e-5`` accuracy goal; run loose (``--rtol 5e-3``) to see the production regime.

Run:
    python experiments/exp_implicit_diff_validation.py --n-samples 8 \
        --rtol 1e-8 --out-dir runs/implicit_diff_validation

Outputs under ``<out-dir>/<timestamp>/``:
    results.json          per-sample table + summary stats
    timing_comparison.png  scatter of t_implicit vs t_fd with 1:1 line
    manifest.json          provenance (git SHA, config hash, seed, versions)
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# free_boundary_gs and thesis_gs both live in the repo but off the default path.
_THESIS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_THESIS / "Free Boundary GS"))
sys.path.insert(0, str(_THESIS / "src"))

from free_boundary_gs import DeviceContext, ForwardMap, get_device, wall_sensors  # noqa: E402
from free_boundary_gs.solver import Theta, solve_equilibrium  # noqa: E402

from thesis_gs.solver.implicit_diff import THETA_LABELS, implicit_jacobian  # noqa: E402
from thesis_gs.utils.io import save_json, write_manifest  # noqa: E402
from thesis_gs.utils.logging import get_logger  # noqa: E402

log = get_logger("exp_implicit_diff")

# Same sampling box as the ITER dataset (kept near the reference so frozen-coil
# free-boundary solves converge).
THETA_RANGES = {
    "paxis": (6.0e4, 1.4e5),
    "Ip": (1.30e7, 1.60e7),
    "alpha_m": (0.7, 1.6),
    "alpha_n": (1.3, 2.8),
}


def _sample_theta(rng: np.random.Generator, n: int) -> np.ndarray:
    lo = np.array([THETA_RANGES[k][0] for k in THETA_LABELS])
    hi = np.array([THETA_RANGES[k][1] for k in THETA_LABELS])
    return rng.uniform(lo, hi, size=(n, 4))


def _col_rel_errors(J_imp: np.ndarray, J_fd: np.ndarray) -> dict[str, float]:
    out = {}
    for k, name in enumerate(THETA_LABELS):
        cn = float(np.linalg.norm(J_fd[:, k]))
        ce = float(np.linalg.norm(J_imp[:, k] - J_fd[:, k]))
        out[name] = ce / (cn + 1e-30)
    return out


def run(args: argparse.Namespace) -> Path:
    rng = np.random.default_rng(args.seed)
    device = get_device(args.device)
    log.info("building %s device context (rtol=%.1e) ...", device.name, args.rtol)
    ctx = DeviceContext(device, nx=args.grid, ny=args.grid, rtol=args.rtol, maxits=args.maxits)
    layout = wall_sensors(ctx, n_bprobes=args.n_bprobes, n_flux_loops=args.n_flux_loops)
    fm = ForwardMap(ctx, layout, rtol=args.rtol)
    log.info("%s: m=%d sensors, %dx%d grid", device.name, layout.m, args.grid, args.grid)

    thetas = _sample_theta(rng, args.n_samples)

    # Warm-up: one of each so the first timed sample is not penalised by first-call
    # overhead (page-ins, allocator warmup).
    log.info("warm-up solve + jacobians ...")
    _ = solve_equilibrium(ctx, Theta(*thetas[0]), rtol=args.rtol, maxits=args.maxits)
    _ = implicit_jacobian(thetas[0], fm, rtol_solve=args.rtol, return_info=True)
    _ = fm.jacobian(Theta(*thetas[0]), eps_rel=args.eps_theta_fd)

    rows: list[dict] = []
    for i in range(args.n_samples):
        th = thetas[i]

        t0 = time.perf_counter()
        eq = solve_equilibrium(ctx, Theta(*th), rtol=args.rtol, maxits=args.maxits)
        t_forward = time.perf_counter() - t0
        if eq is None:
            log.warning("sample %d: forward solve failed; skipping", i)
            continue

        t0 = time.perf_counter()
        J_imp, info = implicit_jacobian(th, fm, rtol_solve=args.rtol, return_info=True)
        t_implicit = time.perf_counter() - t0

        t0 = time.perf_counter()
        J_fd = fm.jacobian(Theta(*th), eps_rel=args.eps_theta_fd)
        t_fd = time.perf_counter() - t0

        if not (np.all(np.isfinite(J_imp)) and np.all(np.isfinite(J_fd))):
            log.warning("sample %d: non-finite Jacobian; skipping", i)
            continue

        fro = float(np.linalg.norm(J_imp - J_fd) / (np.linalg.norm(J_fd) + 1e-30))
        t_marginal = max(t_implicit - t_forward, 0.0)
        row = {
            "idx": i,
            "theta": th.tolist(),
            "t_forward": t_forward,
            "t_implicit": t_implicit,
            "t_implicit_marginal": t_marginal,
            "t_fd": t_fd,
            "ratio_total": t_implicit / t_fd,
            "ratio_marginal": t_marginal / t_fd,
            "J_frobenius_relerr": fro,
            "col_relerr": _col_rel_errors(J_imp, J_fd),
            "rho": info.rho,
            "cond_estimate": info.cond_estimate,
            "fp_residual": info.fp_residual,
            "sens_iters": info.sens_iters,
            "sens_converged": info.sens_converged,
            "n_picard_steps": info.n_picard_steps,
        }
        rows.append(row)
        log.info(
            "  [%2d] err=%.2e  t_imp=%5.2fs (marg %5.2fs)  t_fd=%5.2fs  ratio=%.3f "
            "(marg %.3f)  rho=%.3f cond=%.2f sens_it=%d",
            i, fro, t_implicit, t_marginal, t_fd, row["ratio_total"],
            row["ratio_marginal"], info.rho, info.cond_estimate, info.sens_iters,
        )

    if not rows:
        raise RuntimeError("no samples produced a finite Jacobian; check rtol/ranges.")

    errs = np.array([r["J_frobenius_relerr"] for r in rows])
    ratios_t = np.array([r["ratio_total"] for r in rows])
    ratios_m = np.array([r["ratio_marginal"] for r in rows])
    conds = np.array([r["cond_estimate"] for r in rows])
    rhos = np.array([r["rho"] for r in rows])

    warnings: list[str] = []
    if np.median(errs) >= 1e-5:
        warnings.append(
            f"median Jacobian error {np.median(errs):.2e} >= 1e-5 (expected at rtol={args.rtol:.0e}; "
            "accuracy is ~a few hundred x rtol — tighten rtol to meet the target)"
        )
    if np.any(conds > 1e4):
        warnings.append(f"max cond(I - dM/dpsi) = {np.max(conds):.2e} > 1e4 (ill-conditioned)")
    if np.any(rhos >= 1.0):
        warnings.append(f"max rho(dM/dpsi) = {np.max(rhos):.3f} >= 1 (Picard map not contractive)")

    summary = {
        "n_samples_requested": args.n_samples,
        "n_samples_used": len(rows),
        "rtol": args.rtol,
        "median_J_frobenius_relerr": float(np.median(errs)),
        "max_J_frobenius_relerr": float(np.max(errs)),
        "median_ratio_total": float(np.median(ratios_t)),
        "median_ratio_marginal": float(np.median(ratios_m)),
        "median_speedup_total": float(1.0 / np.median(ratios_t)),
        "median_cond_estimate": float(np.median(conds)),
        "median_rho": float(np.median(rhos)),
        "median_sens_iters": float(np.median([r["sens_iters"] for r in rows])),
        "accuracy_target_1e-5_met": bool(np.median(errs) < 1e-5),
        "speedup_target_30pct_met": bool(np.median(ratios_t) < 0.30),
        "warnings": warnings,
    }
    log.info("SUMMARY: median err=%.2e | median ratio total=%.3f marginal=%.3f | "
             "median cond=%.2f | acc<1e-5: %s | ratio<0.3: %s",
             summary["median_J_frobenius_relerr"], summary["median_ratio_total"],
             summary["median_ratio_marginal"], summary["median_cond_estimate"],
             summary["accuracy_target_1e-5_met"], summary["speedup_target_30pct_met"])
    for w in warnings:
        log.warning("  ! %s", w)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = Path(args.out_dir) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    save_json(out_dir / "results.json", {"rows": rows, "summary": summary})

    # Scatter: implicit vs FD wall-clock with a 1:1 reference line.
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    t_imp = np.array([r["t_implicit"] for r in rows])
    t_fd = np.array([r["t_fd"] for r in rows])
    lo = 0.0
    hi = float(max(t_imp.max(), t_fd.max())) * 1.1
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="1:1 (no speedup)")
    ax.scatter(t_fd, t_imp, c="C0", s=40, zorder=3, label="samples (incl. forward solve)")
    ax.scatter(t_fd, np.array([r["t_implicit_marginal"] for r in rows]), c="C1",
               s=30, marker="^", zorder=3, label="marginal (Jacobian only)")
    ax.set_xlabel("FD Jacobian wall-clock  [s]  (2K full solves)")
    ax.set_ylabel("Implicit-diff Jacobian wall-clock  [s]")
    ax.set_title(f"ITER {layout.m}-sensor Jacobian: implicit-diff vs FD\n"
                 f"rtol={args.rtol:.0e}, median err={summary['median_J_frobenius_relerr']:.1e}")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out_dir / "timing_comparison.png", dpi=130)
    plt.close(fig)

    config = {
        "device": device.name,
        "grid": args.grid,
        "rtol": args.rtol,
        "maxits": args.maxits,
        "n_samples": args.n_samples,
        "n_bprobes": args.n_bprobes,
        "n_flux_loops": args.n_flux_loops,
        "eps_theta_fd": args.eps_theta_fd,
        "m_sensors": layout.m,
        "theta_ranges": THETA_RANGES,
        "theta_order": list(THETA_LABELS),
    }
    write_manifest(out_dir, config=config, seed=args.seed, extra={"summary": summary})

    log.info("wrote results to %s", out_dir)
    print(str(out_dir))  # last line: path, for chaining
    return out_dir


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=str, default="runs/implicit_diff_validation")
    p.add_argument("--device", type=str, default="iter")
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--rtol", type=float, default=1e-8, help="forward-solve relative tolerance")
    p.add_argument("--maxits", type=int, default=300)
    p.add_argument("--grid", type=int, default=65, help="FreeGS grid (2^k+1)")
    p.add_argument("--n-bprobes", type=int, default=24)
    p.add_argument("--n-flux-loops", type=int, default=16)
    p.add_argument("--eps-theta-fd", type=float, default=1e-4,
                   help="relative step for the FD reference jacobian")
    return p.parse_args()


if __name__ == "__main__":
    run(_parse_args())
