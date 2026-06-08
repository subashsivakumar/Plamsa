"""Phase 10 plots: trace, corner, posterior predictive."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
PLOT_DIR = ROOT / "Plots, Graphs, Results" / "Phase 10"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

ARTIFACT = ROOT / "Bayesian Inversion" / "artifacts" / "latest.json"


def main():
    with open(ARTIFACT) as f:
        art = json.load(f)
    npz_path = Path(art["samples_path"])
    npz = np.load(npz_path)
    samples    = npz["samples"]            # (n_chains, n_samples, K)
    theta_star = npz["theta_star"]
    theta_map  = npz["theta_map"]
    y_obs      = npz["y_obs"]
    sigma      = npz["sigma"]
    cov_exact  = npz["cov_exact"]
    n_chains, n_samples, K = samples.shape
    m = int(y_obs.size)

    PARAM_LABELS = [rf"$c_{k}$" for k in range(K)]

    # ── 1. Trace plot ──────────────────────────────────────────────────────
    fig, axes = plt.subplots(K, 1, figsize=(8, 1.6 * K), sharex=True)
    for k in range(K):
        ax = axes[k]
        for ic in range(n_chains):
            ax.plot(samples[ic, :, k], lw=0.5, alpha=0.75,
                    label=f"chain {ic}" if k == 0 else None)
        ax.axhline(theta_star[k], color="k", ls="--", lw=1.2, label="θ*" if k == 0 else None)
        ax.axhline(theta_map[k],  color="r", ls=":",  lw=1.2, label="θ_MAP" if k == 0 else None)
        ax.set_ylabel(PARAM_LABELS[k])
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", ncol=6, fontsize=8, frameon=True)
    axes[-1].set_xlabel("post-warmup draw")
    fig.suptitle("Phase 10 — NUTS trace plots (4 chains)")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "phase10_trace.png", dpi=160)
    plt.close(fig)

    # ── 2. Corner plot ─────────────────────────────────────────────────────
    flat = samples.reshape(-1, K)
    fig, axes = plt.subplots(K, K, figsize=(2 * K, 2 * K))
    for i in range(K):
        for j in range(K):
            ax = axes[i, j]
            if i == j:
                ax.hist(flat[:, i], bins=40, density=True, color="C0",
                        alpha=0.75, edgecolor="black", lw=0.3)
                ax.axvline(theta_star[i], color="k", ls="--", lw=1.2)
                ax.axvline(theta_map[i],  color="r", ls=":",  lw=1.2)
                ax.set_yticks([])
            elif i > j:
                ax.hexbin(flat[:, j], flat[:, i], gridsize=30, cmap="Blues",
                          mincnt=1)
                ax.plot(theta_star[j], theta_star[i], "k*", ms=10)
                ax.plot(theta_map[j],  theta_map[i],  "r+", ms=10, mew=2)
                # 1σ Laplace ellipse
                if np.all(np.isfinite(cov_exact)):
                    _draw_cov_ellipse(ax, theta_map[[j, i]],
                                      cov_exact[np.ix_([j, i], [j, i])],
                                      color="r", ls="-", lw=1, n_sigma=1.0)
                    _draw_cov_ellipse(ax, theta_map[[j, i]],
                                      cov_exact[np.ix_([j, i], [j, i])],
                                      color="r", ls="--", lw=0.8, n_sigma=2.0)
            else:
                ax.set_visible(False)

            if i == K - 1:
                ax.set_xlabel(PARAM_LABELS[j])
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(PARAM_LABELS[i])
            elif i > j and j > 0:
                ax.set_yticklabels([])
    fig.suptitle("Phase 10 — corner plot: posterior vs θ* (★) and θ_MAP (+) "
                 "with 1σ and 2σ Laplace ellipses",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "phase10_corner.png", dpi=160)
    plt.close(fig)

    # ── 3. Posterior predictive (per-sensor) ──────────────────────────────
    # Recompute the 95% interval from the diagnostic record (already saved)
    ci_lo = np.asarray(art["diagnostics"]["C_posterior_predictive"]["ci_lo"])
    ci_hi = np.asarray(art["diagnostics"]["C_posterior_predictive"]["ci_hi"])
    inside = (y_obs >= ci_lo) & (y_obs <= ci_hi)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(m)
    ax.fill_between(x, ci_lo, ci_hi, alpha=0.3, color="C0",
                    label="posterior predictive 95% CI")
    ax.plot(x, y_obs, "ko", ms=4, label="y_obs")
    ax.plot(x[~inside], y_obs[~inside], "rx", ms=8, mew=1.5,
            label=f"outside 95% CI ({(~inside).sum()}/{m})")
    ax.set_xlabel("sensor index")
    ax.set_ylabel("observation value")
    ax.set_title(
        f"Phase 10 — posterior predictive check  "
        f"(coverage {float(inside.mean()):.1%}; target 95%)"
    )
    ax.legend(loc="best", frameon=True)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "phase10_posterior_predictive.png", dpi=160)
    plt.close(fig)

    # ── 4. NUTS-vs-Laplace covariance check ───────────────────────────────
    diag = art["diagnostics"]
    nuts_std = np.asarray(diag["A_cov_vs_laplace"]["nuts_std_per_dim"])
    ref_std  = np.asarray(diag["A_cov_vs_laplace"]["ref_std_per_dim"])
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(K)
    width = 0.4
    ax.bar(x - width / 2, ref_std,  width=width, label=f"Laplace {diag['A_cov_vs_laplace']['ref_cov_used']}",
           color="#ff7f0e")
    ax.bar(x + width / 2, nuts_std, width=width, label="NUTS empirical", color="#1f77b4")
    ax.set_xticks(x); ax.set_xticklabels(PARAM_LABELS)
    ax.set_ylabel("posterior std")
    ax.set_yscale("log")
    ax.legend()
    ax.set_title("Phase 10 — Laplace vs NUTS per-parameter posterior std "
                 f"(Frobenius rel-diff = "
                 f"{diag['A_cov_vs_laplace']['rel_fro_diff']:.2%})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "phase10_laplace_vs_nuts.png", dpi=160)
    plt.close(fig)

    print(f"Wrote 4 figures to {PLOT_DIR}")


def _draw_cov_ellipse(ax, center, cov, **kwargs):
    """Plot the n_sigma=1 ellipse of a 2×2 covariance, centered at `center`."""
    from matplotlib.patches import Ellipse
    n_sigma = kwargs.pop("n_sigma", 1.0)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(-eigvals)
    eigvals = eigvals[order]; eigvecs = eigvecs[:, order]
    angle_deg = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    width, height = 2 * n_sigma * np.sqrt(np.clip(eigvals, 1e-30, None))
    ell = Ellipse(xy=center, width=width, height=height, angle=angle_deg,
                  fill=False, **kwargs)
    ax.add_patch(ell)


if __name__ == "__main__":
    main()
