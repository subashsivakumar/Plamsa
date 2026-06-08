"""exp_iter_dataset — generate a real free-boundary GS dataset on ITER via FreeGS.

Samples the 4-parameter plasma state theta = (paxis, Ip, alpha_m, alpha_n) around
the ITER reference, solves the free-boundary Grad-Shafranov equation with FreeGS
(frozen shape-controlled coils), and stores, per converged sample, the sensor
vector y and the full poloidal flux field psi(R, Z).

This is the *real* solver data the DIFNO trains on (replacing the toy demo). It uses
the validated free-boundary wrapper in ``Thesis/Free Boundary GS/free_boundary_gs``
(FreeGS 0.8.2 with the critical.py patch).

Run:
    python experiments/exp_iter_dataset.py --seed 0 --n 700 \
        --out-dir data/processed/iter_freegs

Output: ``<out-dir>/<timestamp>/dataset.npz`` + ``manifest.json``.
Each solve ~0.4 s, so n=700 takes ~5 min.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# The FreeGS wrapper and thesis_gs both live in the repo but off the default path.
_THESIS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_THESIS / "Free Boundary GS"))
sys.path.insert(0, str(_THESIS / "src"))

from free_boundary_gs import (  # noqa: E402
    DeviceContext,
    get_device,
    observe,
    wall_sensors,
)
from free_boundary_gs.solver import Theta, solve_equilibrium  # noqa: E402

from thesis_gs.utils.io import save_json, save_npz  # noqa: E402
from thesis_gs.utils.logging import get_logger  # noqa: E402

log = get_logger("exp_iter_dataset")


# Sampling ranges around the ITER reference (paxis=1e5 Pa, Ip=15 MA, a_m=1, a_n=2).
# Kept near the reference so the frozen-coil free-boundary solves converge.
THETA_RANGES = {
    "paxis": (6.0e4, 1.4e5),
    "Ip": (1.30e7, 1.60e7),
    "alpha_m": (0.7, 1.6),
    "alpha_n": (1.3, 2.8),
}


def _sample_theta(rng: np.random.Generator, n: int) -> np.ndarray:
    lo = np.array([THETA_RANGES[k][0] for k in ("paxis", "Ip", "alpha_m", "alpha_n")])
    hi = np.array([THETA_RANGES[k][1] for k in ("paxis", "Ip", "alpha_m", "alpha_n")])
    return rng.uniform(lo, hi, size=(n, 4))


def generate(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    device = get_device(args.device)
    log.info("building %s device context (shape control) ...", device.name)
    ctx = DeviceContext(device, nx=args.grid, ny=args.grid)
    layout = wall_sensors(ctx, n_bprobes=args.n_bprobes, n_flux_loops=args.n_flux_loops)
    m = layout.m
    log.info("%s: %d sensors, %dx%d grid", device.name, m, args.grid, args.grid)

    thetas = _sample_theta(rng, args.n)
    eq_ref = solve_equilibrium(ctx, Theta.reference(device))
    R_1d = np.asarray(eq_ref.R, dtype=float)[:, 0].copy()
    Z_1d = np.asarray(eq_ref.Z, dtype=float)[0, :].copy()

    ys, psis, th_ok, psi_axis, psi_bndry = [], [], [], [], []
    n_fail = 0
    t0 = time.time()
    for i in range(args.n):
        th = Theta(*thetas[i])
        eq = solve_equilibrium(ctx, th)
        if eq is None:
            n_fail += 1
            continue
        psi = np.asarray(eq.psi(), dtype=float)
        y = observe(eq, layout)
        if not (np.all(np.isfinite(psi)) and np.all(np.isfinite(y))):
            n_fail += 1
            continue
        ys.append(y)
        psis.append(psi)
        th_ok.append(thetas[i])
        psi_axis.append(float(eq.psi_axis))
        psi_bndry.append(float(eq.psi_bndry))
        if (i + 1) % 50 == 0:
            rate = (i + 1) / (time.time() - t0)
            log.info("  %4d/%d solved (%d fail) | %.1f solves/s", i + 1, args.n, n_fail, rate)

    ys = np.asarray(ys)
    psis = np.asarray(psis)
    th_ok = np.asarray(th_ok)
    n_ok = ys.shape[0]
    log.info("done: %d converged, %d failed (%.1f%% yield) in %.1fs",
             n_ok, n_fail, 100 * n_ok / args.n, time.time() - t0)
    if n_ok < 20:
        raise RuntimeError(f"only {n_ok} equilibria converged; check theta ranges.")

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = Path(args.out_dir) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    save_npz(
        out_dir / "dataset.npz",
        y=ys,
        psi=psis,
        theta=th_ok,
        psi_axis=np.asarray(psi_axis),
        psi_bndry=np.asarray(psi_bndry),
        R_1d=R_1d,
        Z_1d=Z_1d,
        sensor_R=np.asarray(layout.R),
        sensor_Z=np.asarray(layout.Z),
        sensor_types=np.asarray(layout.types),
    )
    save_json(
        out_dir / "manifest.json",
        {
            "timestamp": stamp,
            "device": device.name,
            "seed": args.seed,
            "n_requested": args.n,
            "n_converged": int(n_ok),
            "n_failed": int(n_fail),
            "m_sensors": int(m),
            "grid": args.grid,
            "theta_ranges": THETA_RANGES,
            "theta_order": ["paxis", "Ip", "alpha_m", "alpha_n"],
            "note": "Real FreeGS free-boundary equilibria; frozen shape-controlled coils.",
        },
    )
    log.info("wrote dataset (%d samples) to %s", n_ok, out_dir)
    print(str(out_dir))  # last line: path, for chaining into the trainer


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=str, default="data/processed/iter_freegs")
    p.add_argument("--device", type=str, default="iter")
    p.add_argument("--n", type=int, default=700, help="number of theta draws (solve attempts)")
    p.add_argument("--grid", type=int, default=65, help="FreeGS grid (must be 2^k+1)")
    p.add_argument("--n-bprobes", type=int, default=24)
    p.add_argument("--n-flux-loops", type=int, default=16)
    return p.parse_args()


if __name__ == "__main__":
    generate(_parse_args())
