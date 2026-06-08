"""DIFNO demo — full-field flux reconstruction from sparse sensor diagnostics.

Trains a DIFNO (Fourier neural operator inverse map) to recover psi(R, Z) from a
sensor vector y, end to end, and reports the L2 field error plus a reconstruction
figure.

IMPORTANT — this runs on a *toy* analytic flux family, NOT the GS solver. The GS
forward path (solver / observables / Solov'ev) is a Gate-G0 deliverable and is
still stubbed, so there is no real (y, psi) data yet. This script stands in a
smooth Gaussian-blob flux family sampled at the real MAST-U sensor geometry so the
inverse operator can be exercised today. When G0 lands, swap ``_toy_dataset`` for
the real dataset loader; the DIFNO and training loop are unchanged.

Run:
    PYTHONPATH=src python experiments/exp_difno_demo.py --seed 0 --out-dir runs/difno_demo

Reproducibility (CLAUDE.md §7.3): writes manifest.json; never overwrites a run dir.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from thesis_gs.forward.noise import NoiseModel, sample_noise
from thesis_gs.geometry.machines import get_machine
from thesis_gs.geometry.sensors import SensorSet, default_sensor_set
from thesis_gs.models.difno import DIFNO, field_mse_loss, predict, relative_l2
from thesis_gs.utils.io import save_npz, write_manifest
from thesis_gs.utils.logging import get_logger

log = get_logger("exp_difno")


# --------------------------------------------------------------------------- #
# Toy forward model (placeholder for the Gate-G0 GS solver + observables).
# --------------------------------------------------------------------------- #
def _bilinear(
    field: jax.Array, R: jax.Array, Z: jax.Array, qr: jax.Array, qz: jax.Array
) -> jax.Array:
    """Bilinear-interpolate ``field`` (axis order (R, Z)) at query points ``(qr, qz)``."""
    fr = jnp.clip((qr - R[0]) / (R[-1] - R[0]) * (R.shape[0] - 1), 0.0, R.shape[0] - 1.001)
    fz = jnp.clip((qz - Z[0]) / (Z[-1] - Z[0]) * (Z.shape[0] - 1), 0.0, Z.shape[0] - 1.001)
    i0, j0 = jnp.floor(fr).astype(int), jnp.floor(fz).astype(int)
    di, dj = fr - i0, fz - j0
    f00 = field[i0, j0]
    f10 = field[i0 + 1, j0]
    f01 = field[i0, j0 + 1]
    f11 = field[i0 + 1, j0 + 1]
    return (
        f00 * (1 - di) * (1 - dj)
        + f10 * di * (1 - dj)
        + f01 * (1 - di) * dj
        + f11 * di * dj
    )


def _toy_observe(
    psi: jax.Array, R: jax.Array, Z: jax.Array, sensors: SensorSet
) -> jax.Array:
    """Toy observation operator: flux loops, projected B-probes, Rogowski proxy.

    Mirrors the *structure* of the real H(psi) (THESIS_SPEC_v4 §3.1) without the GS
    physics: flux loops read psi, B-probes read the projected poloidal field
    B = (-d_Z psi / R, d_R psi / R), and the Rogowski channel uses a flux-integral
    proxy for I_p. Replace with thesis_gs.forward.observe at Gate G0.
    """
    fl_R = jnp.asarray(sensors.flux_loops_R)
    fl_Z = jnp.asarray(sensors.flux_loops_Z)
    bp_R = jnp.asarray(sensors.b_probes_R)
    bp_Z = jnp.asarray(sensors.b_probes_Z)
    bp_ang = jnp.asarray(sensors.b_probes_angle)

    y_fl = _bilinear(psi, R, Z, fl_R, fl_Z)

    dpsi_dR = jnp.gradient(psi, R, axis=0)
    dpsi_dZ = jnp.gradient(psi, Z, axis=1)
    RR = R[:, None]
    B_R = -dpsi_dZ / RR
    B_Z = dpsi_dR / RR
    bR = _bilinear(B_R, R, Z, bp_R, bp_Z)
    bZ = _bilinear(B_Z, R, Z, bp_R, bp_Z)
    y_bp = bR * jnp.cos(bp_ang) + bZ * jnp.sin(bp_ang)

    parts = [y_fl, y_bp]
    if sensors.rogowski:
        parts.append(jnp.atleast_1d(jnp.mean(psi)))  # I_p proxy
    return jnp.concatenate(parts)


def _toy_fields(key: jax.Array, n: int, R: jax.Array, Z: jax.Array) -> jax.Array:
    """``n`` smooth Gaussian-blob flux fields on the (R, Z) grid, peaked near the axis."""
    rr, zz = jnp.meshgrid(R, Z, indexing="ij")
    R0 = 0.5 * (R[0] + R[-1])
    span_r = R[-1] - R[0]
    span_z = Z[-1] - Z[0]
    p = jax.random.uniform(key, (n, 5))
    amp = 0.5 + p[:, 0]
    r0 = R0 + 0.10 * span_r * (p[:, 1] - 0.5)
    z0 = 0.10 * span_z * (p[:, 2] - 0.5)
    wr = (0.15 + 0.12 * p[:, 3]) * span_r
    wz = (0.18 + 0.15 * p[:, 4]) * span_z

    def one(amp_i, r0_i, z0_i, wr_i, wz_i):
        return amp_i * jnp.exp(
            -(((rr - r0_i) ** 2) / (2 * wr_i**2) + ((zz - z0_i) ** 2) / (2 * wz_i**2))
        )

    return jax.vmap(one)(amp, r0, z0, wr, wz)


def _toy_dataset(key: jax.Array, n: int, machine: str, grid: int):
    """Generate ``(ys, psis, R, Z, sensors)`` for the toy reconstruction problem."""
    tmpl = get_machine(machine)
    R = jnp.linspace(tmpl.r_bounds[0], tmpl.r_bounds[1], grid)
    Z = jnp.linspace(tmpl.z_bounds[0], tmpl.z_bounds[1], grid)
    sensors = default_sensor_set(tmpl)

    k_fields, k_noise = jax.random.split(key)
    psis = _toy_fields(k_fields, n, R, Z)
    y_clean = jax.vmap(lambda p: _toy_observe(p, R, Z, sensors))(psis)
    noise = NoiseModel(sigma_rel=0.02, sigma_abs=1e-4)
    noise_keys = jax.random.split(k_noise, n)
    ys = jax.vmap(lambda k, y: sample_noise(k, y, noise))(noise_keys, y_clean)
    return ys, psis, R, Z, sensors


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(args: argparse.Namespace) -> None:
    key = jax.random.PRNGKey(args.seed)
    k_data, k_model, k_train = jax.random.split(key, 3)

    ys, psis, R, Z, sensors = _toy_dataset(k_data, args.n, args.machine, args.grid)
    n_test = max(1, int(0.2 * args.n))
    ys_tr, ys_te = ys[:-n_test], ys[-n_test:]
    psis_tr, psis_te = psis[:-n_test], psis[-n_test:]

    # Standardize inputs; scale fields by a single global constant (relative-L2 invariant).
    mu_y, sd_y = ys_tr.mean(0), ys_tr.std(0) + 1e-8
    psi_scale = psis_tr.std() + 1e-8
    ys_tr_n, ys_te_n = (ys_tr - mu_y) / sd_y, (ys_te - mu_y) / sd_y
    psis_tr_n, psis_te_n = psis_tr / psi_scale, psis_te / psi_scale

    m = ys.shape[1]
    log.info("toy dataset: N=%d (test %d), m=%d sensors, grid=%dx%d", args.n, n_test, m, args.grid, args.grid)

    model = DIFNO(
        in_dim=m,
        n_r=args.grid,
        n_z=args.grid,
        width=args.width,
        depth=args.depth,
        modes_r=args.modes,
        modes_z=args.modes,
        key=k_model,
    )

    # Train in float32 by default: x64 is on globally for the GS physics (package
    # __init__), but it makes the FFTs ~10x slower here for no accuracy benefit to the
    # surrogate. Cast model params + data at the NN boundary, as the spec prescribes.
    dtype = jnp.float32 if args.precision == "float32" else jnp.float64
    if dtype == jnp.float32:
        model = jax.tree_util.tree_map(
            lambda x: x.astype(jnp.float32) if eqx.is_inexact_array(x) else x, model
        )
    ys_tr_n = ys_tr_n.astype(dtype)
    ys_te_n = ys_te_n.astype(dtype)
    psis_tr_n = psis_tr_n.astype(dtype)
    psis_te_n = psis_te_n.astype(dtype)

    opt = optax.adamw(args.lr, weight_decay=args.weight_decay)
    opt_state = opt.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_jit
    def step(model, opt_state, yb, pb):
        loss, grads = eqx.filter_value_and_grad(field_mse_loss)(model, yb, pb)
        updates, opt_state = opt.update(
            grads, opt_state, eqx.filter(model, eqx.is_inexact_array)
        )
        return eqx.apply_updates(model, updates), opt_state, loss

    n_tr = ys_tr_n.shape[0]
    bs = min(args.batch_size, n_tr)
    for epoch in range(args.epochs):
        k_train, k_perm = jax.random.split(k_train)
        perm = jax.random.permutation(k_perm, n_tr)
        for i in range(0, n_tr, bs):
            b = perm[i : i + bs]
            model, opt_state, loss = step(model, opt_state, ys_tr_n[b], psis_tr_n[b])
        if epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs - 1:
            te_rel = float(jnp.mean(relative_l2(predict(model, ys_te_n), psis_te_n)))
            log.info("epoch %4d | train mse %.4e | test rel-L2 %.4f", epoch, float(loss), te_rel)

    tr_rel = float(jnp.mean(relative_l2(predict(model, ys_tr_n), psis_tr_n)))
    te_rel = float(jnp.mean(relative_l2(predict(model, ys_te_n), psis_te_n)))
    log.info("FINAL  train rel-L2 %.4f | test rel-L2 %.4f", tr_rel, te_rel)

    # --- Outputs --------------------------------------------------------------
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = Path(args.out_dir) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "model": "difno",
        "machine": args.machine,
        "grid": args.grid,
        "n": args.n,
        "width": args.width,
        "depth": args.depth,
        "modes": args.modes,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "precision": args.precision,
        "note": "TOY analytic flux family — placeholder for the Gate-G0 GS dataset.",
    }
    write_manifest(
        out_dir,
        config=cfg,
        seed=args.seed,
        extra={"train_rel_l2": tr_rel, "test_rel_l2": te_rel, "m_sensors": int(m)},
    )

    preds_te = predict(model, ys_te_n) * psi_scale
    save_npz(
        out_dir / "predictions.npz",
        R=np.asarray(R),
        Z=np.asarray(Z),
        psi_true=np.asarray(psis_te),
        psi_pred=np.asarray(preds_te),
        y_test=np.asarray(ys_te),
    )
    eqx.tree_serialise_leaves(out_dir / "difno.eqx", model)
    _save_figure(out_dir / "reconstruction.png", R, Z, psis_te, preds_te)
    log.info("wrote outputs to %s", out_dir)


def _save_figure(path: Path, R, Z, psi_true, psi_pred) -> None:
    """Save a true / predicted / error panel for up to 3 test samples."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib unavailable; skipping figure")
        return

    R = np.asarray(R)
    Z = np.asarray(Z)
    extent = [Z[0], Z[-1], R[0], R[-1]]  # imshow axes: cols=Z, rows=R
    n = min(3, psi_true.shape[0])
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
    for k in range(n):
        pt = np.asarray(psi_true[k])
        pp = np.asarray(psi_pred[k])
        err = pp - pt
        vmax = float(np.max(np.abs(pt)))
        for ax, img, title, cmap, lim in (
            (axes[k, 0], pt, "true psi", "viridis", (None, None)),
            (axes[k, 1], pp, "DIFNO psi", "viridis", (None, None)),
            (axes[k, 2], err, "error", "RdBu_r", (-0.1 * vmax, 0.1 * vmax)),
        ):
            im = ax.imshow(
                img, origin="lower", extent=extent, aspect="auto", cmap=cmap,
                vmin=lim[0], vmax=lim[1],
            )
            ax.set_title(f"sample {k}: {title}")
            ax.set_xlabel("Z (m)")
            ax.set_ylabel("R (m)")
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=str, default="runs/difno_demo")
    p.add_argument("--machine", type=str, default="mastu")
    p.add_argument("--grid", type=int, default=49, help="square (n_r=n_z) output grid")
    p.add_argument("--n", type=int, default=400, help="number of toy equilibria")
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--modes", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument(
        "--precision",
        type=str,
        default="float32",
        choices=["float32", "float64"],
        help="surrogate training precision; float32 is much faster under global x64",
    )
    return p.parse_args()


if __name__ == "__main__":
    train(_parse_args())
