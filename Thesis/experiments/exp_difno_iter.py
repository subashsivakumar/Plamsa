"""exp_difno_iter — train DIFNO on real ITER FreeGS data; reconstruct psi from sensors.

Loads an ITER free-boundary dataset (from exp_iter_dataset.py), trains a DIFNO to
map the 64 magnetic-sensor readings y -> full poloidal flux psi(R, Z) on the 65x65
grid, and reports L2 field error.

Per the request: with K training samples, while training, it plots the reconstructed
field — in the style of free_boundary_gs_multidevice_equilibria.png (filled psi
contours + red LCFS + sensor dots) — for 10 evenly-spaced samples drawn from the K
training samples, saving a snapshot every ``--plot-every`` epochs so you can watch the
reconstruction sharpen.

Run (auto-picks the latest dataset under data/processed/iter_freegs):
    PYTHONPATH=src python experiments/exp_difno_iter.py --seed 0 --epochs 120
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

_THESIS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_THESIS / "src"))

from thesis_gs.models.difno import DIFNO, field_mse_loss, predict, relative_l2  # noqa: E402
from thesis_gs.utils.io import load_npz, save_json  # noqa: E402
from thesis_gs.utils.logging import get_logger  # noqa: E402

log = get_logger("exp_difno_iter")


def _latest_dataset(root: Path) -> Path:
    cands = sorted(p for p in root.glob("*/dataset.npz"))
    if not cands:
        raise FileNotFoundError(f"no dataset.npz under {root}; run exp_iter_dataset.py first")
    return cands[-1]


def train(args: argparse.Namespace) -> None:
    data_path = Path(args.data) if args.data else _latest_dataset(Path(args.data_root))
    log.info("loading dataset: %s", data_path)
    d = load_npz(data_path)
    y_all = jnp.asarray(d["y"], dtype=jnp.float32)        # (N, m)
    psi_all = jnp.asarray(d["psi"], dtype=jnp.float32)    # (N, 65, 65)
    R_1d, Z_1d = np.asarray(d["R_1d"]), np.asarray(d["Z_1d"])
    psi_bndry = np.asarray(d["psi_bndry"])
    sensor_R, sensor_Z = np.asarray(d["sensor_R"]), np.asarray(d["sensor_Z"])
    N, m = y_all.shape
    n_r, n_z = psi_all.shape[1], psi_all.shape[2]

    # Shuffle once, then split.
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(N)
    y_all, psi_all, psi_bndry = y_all[perm], psi_all[perm], psi_bndry[perm]
    n_test = max(1, int(args.test_frac * N))
    y_tr, y_te = y_all[:-n_test], y_all[-n_test:]
    psi_tr, psi_te = psi_all[:-n_test], psi_all[-n_test:]
    psi_bndry_tr = psi_bndry[:-n_test]
    K = y_tr.shape[0]
    log.info("N=%d -> K=%d train, %d test | m=%d sensors | grid %dx%d", N, K, n_test, m, n_r, n_z)

    # Standardize inputs (per channel) and outputs (global scalar offset+scale).
    mu_y, sd_y = y_tr.mean(0), y_tr.std(0) + 1e-8
    psi_mean, psi_std = psi_tr.mean(), psi_tr.std() + 1e-8
    y_tr_n, y_te_n = (y_tr - mu_y) / sd_y, (y_te - mu_y) / sd_y
    psi_tr_n, psi_te_n = (psi_tr - psi_mean) / psi_std, (psi_te - psi_mean) / psi_std

    def to_phys(psi_norm: jnp.ndarray) -> jnp.ndarray:
        return psi_norm * psi_std + psi_mean

    def rel_shape(pred_phys: jnp.ndarray, true: jnp.ndarray) -> jnp.ndarray:
        """Rel-L2 after removing each field's spatial mean.

        ITER psi sits on a large ~70 Wb/rad DC offset, so plain rel-L2 is
        dominated by the offset and looks small even for a poor field. This
        measures how well the field *structure* (axis peak, gradients) is recovered.
        """
        pm = pred_phys - pred_phys.mean(axis=(-2, -1), keepdims=True)
        tm = true - true.mean(axis=(-2, -1), keepdims=True)
        return relative_l2(pm, tm)

    # 10 evenly-spaced TRAIN samples for the live reconstruction plot.
    plot_idx = np.linspace(0, K - 1, 10).astype(int)

    k_model = jax.random.PRNGKey(args.seed)
    model = DIFNO(
        in_dim=m, n_r=n_r, n_z=n_z,
        width=args.width, depth=args.depth, modes_r=args.modes, modes_z=args.modes,
        key=k_model,
    )
    model = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float32) if eqx.is_inexact_array(x) else x, model
    )
    opt = optax.adamw(args.lr, weight_decay=args.weight_decay)
    opt_state = opt.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_jit
    def step(model, opt_state, yb, pb):
        loss, grads = eqx.filter_value_and_grad(field_mse_loss)(model, yb, pb)
        updates, opt_state = opt.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
        return eqx.apply_updates(model, updates), opt_state, loss

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = Path(args.out_dir) / stamp
    plots_dir = out_dir / "train_fields"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Ground-truth reference panel for the 10 chosen samples.
    _plot_fields(
        plots_dir / "truth.png", R_1d, Z_1d,
        np.asarray(psi_tr[plot_idx]), psi_bndry_tr[plot_idx],
        sensor_R, sensor_Z, title="ITER FreeGS ground truth (10 training samples)",
        rel=None,
    )

    bs = min(args.batch_size, K)
    k_perm = jax.random.PRNGKey(args.seed + 1)
    for epoch in range(args.epochs):
        k_perm, ks = jax.random.split(k_perm)
        order = jax.random.permutation(ks, K)
        for i in range(0, K, bs):
            b = order[i : i + bs]
            model, opt_state, loss = step(model, opt_state, y_tr_n[b], psi_tr_n[b])

        if epoch % args.plot_every == 0 or epoch == args.epochs - 1:
            preds_n = predict(model, y_tr_n[plot_idx])
            preds_phys = np.asarray(to_phys(preds_n))
            rel = np.asarray(relative_l2(to_phys(preds_n), psi_tr[plot_idx]))
            _plot_fields(
                plots_dir / f"epoch_{epoch:04d}.png", R_1d, Z_1d,
                preds_phys, psi_bndry_tr[plot_idx], sensor_R, sensor_Z,
                title=f"ITER DIFNO reconstruction — epoch {epoch} (10 training samples)",
                rel=rel,
            )
            pred_te = to_phys(predict(model, y_te_n))
            te_rel = float(jnp.mean(relative_l2(pred_te, psi_te)))
            te_shape = float(jnp.mean(rel_shape(pred_te, psi_te)))
            log.info("epoch %4d | train mse(norm) %.4e | test rel-L2 %.4f | shape %.4f | plotted",
                     epoch, float(loss), te_rel, te_shape)

    pred_tr = to_phys(predict(model, y_tr_n))
    pred_te = to_phys(predict(model, y_te_n))
    tr_rel = float(jnp.mean(relative_l2(pred_tr, psi_tr)))
    te_rel = float(jnp.mean(relative_l2(pred_te, psi_te)))
    tr_shape = float(jnp.mean(rel_shape(pred_tr, psi_tr)))
    te_shape = float(jnp.mean(rel_shape(pred_te, psi_te)))
    log.info("FINAL  rel-L2  train %.4f / test %.4f  |  shape rel-L2  train %.4f / test %.4f",
             tr_rel, te_rel, tr_shape, te_shape)

    eqx.tree_serialise_leaves(out_dir / "difno_iter.eqx", model)
    save_json(out_dir / "manifest.json", {
        "timestamp": stamp, "dataset": str(data_path), "seed": args.seed,
        "K_train": int(K), "n_test": int(n_test), "m_sensors": int(m),
        "grid": [int(n_r), int(n_z)], "width": args.width, "depth": args.depth,
        "modes": args.modes, "lr": args.lr, "epochs": args.epochs,
        "batch_size": args.batch_size, "plot_idx": plot_idx.tolist(),
        "train_rel_l2": tr_rel, "test_rel_l2": te_rel,
        "train_shape_rel_l2": tr_shape, "test_shape_rel_l2": te_shape,
    })
    log.info("wrote model + %d field snapshots to %s", args.epochs // args.plot_every + 2, out_dir)


def _plot_fields(path, R_1d, Z_1d, psi_stack, bndry, sR, sZ, title, rel) -> None:
    """2x5 grid of psi(R,Z) fields in the multidevice-equilibria style."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(2, 5, figsize=(18, 8), constrained_layout=True)
    for k, ax in enumerate(axes.ravel()):
        psi = np.asarray(psi_stack[k])
        cf = ax.contourf(R_1d, Z_1d, psi.T, levels=30, cmap="viridis")
        ax.contour(R_1d, Z_1d, psi.T, levels=[float(bndry[k])], colors="red", linewidths=1.4)
        i_ax = np.unravel_index(np.argmax(psi), psi.shape)
        ax.plot(R_1d[i_ax[0]], Z_1d[i_ax[1]], "wx", ms=6, mew=1.5)
        ax.scatter(sR, sZ, s=5, c="k", alpha=0.6)
        ax.set_aspect("equal")
        ax.set_xlabel("R [m]"); ax.set_ylabel("Z [m]")
        sub = f"sample {k}" + (f"  rel-L2={rel[k]:.3f}" if rel is not None else "")
        ax.set_title(sub, fontsize=10)
        fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03, label="ψ [Wb/rad]")
    fig.suptitle(title, fontsize=14)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", type=str, default="", help="path to a dataset.npz (else auto-latest)")
    p.add_argument("--data-root", type=str, default="data/processed/iter_freegs")
    p.add_argument("--out-dir", type=str, default="runs/difno_iter")
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--modes", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--plot-every", type=int, default=10)
    return p.parse_args()


if __name__ == "__main__":
    train(_parse_args())
