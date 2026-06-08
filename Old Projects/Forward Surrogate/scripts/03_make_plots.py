"""Phase 9 plots — reads the run artifact and produces publication-quality
comparison figures into ``Plots, Graphs, Results/``.

Figures generated
-----------------
1. per_sensor_rmse.png       — bar chart of per-sensor RMSE, both candidates
                                with the σ-per-sensor line overlaid.
2. jacobian_col_norm_err.png — column-norm relative error per (input, jac point)
                                heatmap for each candidate.
3. fisher_eigenspectrum.png  — eigenvalue overlay (PCE & MLP & true-FD) at the
                                LHS test points, log scale.
4. sobol_indices.png         — first-order Sobol indices: PCE vs MLP vs true.
5. evaluation_cost.png       — sec/call and sec/jacobian bar chart.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
PLOT_DIR = ROOT / "Plots, Graphs, Results" / "Phase 9"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

ARTIFACT = ROOT / "Forward Surrogate" / "artifacts" / "latest.json"


def main():
    with open(ARTIFACT) as f:
        art = json.load(f)
    pce = art["metrics_pce"]
    mlp = art["metrics_mlp"]
    decision = art["decision"]
    sigma_median = art["sigma_median"]
    K = len(pce["sobol_first_order_surr"])
    m = len(pce["rmse_per_sensor"])

    # ── 1. Per-sensor RMSE ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(m)
    width = 0.4
    sigma_arr = np.array(pce["rmse_per_sensor"]) / np.array(pce["rmse_over_sigma_per_sensor"])
    ax.bar(x - width / 2, pce["rmse_per_sensor"], width=width, label="PCE",
           color="#1f77b4", edgecolor="black", lw=0.4)
    ax.bar(x + width / 2, mlp["rmse_per_sensor"], width=width, label="MLP",
           color="#ff7f0e", edgecolor="black", lw=0.4)
    ax.plot(x, sigma_arr, "k--", lw=1.2, label=r"$\sigma_i$ (sensor)")
    ax.axhline(sigma_median, color="gray", ls=":", lw=1, label=r"$\sigma_{\rm med}$")
    ax.set_xlabel("sensor index")
    ax.set_ylabel("RMSE [physical units]")
    ax.set_yscale("log")
    ax.set_title("Per-sensor held-out RMSE")
    ax.legend(loc="best", frameon=True)
    ax.set_xticks(x[::4])
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "phase9_per_sensor_rmse.png", dpi=160)
    plt.close(fig)

    # ── 2. Jacobian column-norm error heatmap ──────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, name, M in zip(axes, ["PCE", "MLP"], [pce, mlp]):
        relerr = np.array(M["j_col_norm_relerr"])      # (n_jac, K)
        im = ax.imshow(relerr, aspect="auto", cmap="viridis",
                       vmin=0, vmax=max(0.1,
                                        max(pce["j_col_norm_relerr_max"],
                                            mlp["j_col_norm_relerr_max"])))
        ax.set_title(f"{name} — Jacobian column-norm rel. error")
        ax.set_xlabel(r"input coordinate $\theta_j$")
        ax.set_xticks(np.arange(K))
        ax.set_xticklabels([f"$c_{i}$" for i in range(K)])
    axes[0].set_ylabel("LHS test point index")
    cbar = fig.colorbar(im, ax=axes, shrink=0.85)
    cbar.set_label(r"$\|J_{\rm surr}^{(:,j)} - J_{\rm FD}^{(:,j)}\| / \|J_{\rm FD}^{(:,j)}\|$")
    fig.suptitle("Jacobian column-norm relative error vs. true-solver FD")
    fig.savefig(PLOT_DIR / "phase9_jacobian_col_norm_err.png", dpi=160,
                bbox_inches="tight")
    plt.close(fig)

    # ── 3. Fisher eigenspectrum overlay ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    eig_true_pce = np.array(pce["fisher_eigvals_true_per_point"])   # (n_jac, K)
    eig_pce      = np.array(pce["fisher_eigvals_surr_per_point"])
    eig_mlp      = np.array(mlp["fisher_eigvals_surr_per_point"])
    # Average across LHS test points (geometric mean to respect log scale)
    eps_floor = 1e-300
    geo_mean = lambda A: np.exp(np.mean(np.log(np.clip(A, eps_floor, None)), axis=0))
    et = geo_mean(eig_true_pce)
    ep = geo_mean(eig_pce)
    em = geo_mean(eig_mlp)
    idx = np.arange(K)
    ax.plot(idx, et, "ks-", lw=1.6, label="True (FD) Fisher", markersize=7)
    ax.plot(idx, ep, "o-",  color="#1f77b4", lw=1.4, label="PCE Fisher", markersize=6)
    ax.plot(idx, em, "^-",  color="#ff7f0e", lw=1.4, label="MLP Fisher", markersize=6)
    ax.set_yscale("log")
    ax.set_xlabel("eigenvalue index (descending)")
    ax.set_ylabel("Fisher eigenvalue (geometric mean over LHS points)")
    ax.set_title("Fisher eigenspectrum: surrogate vs. true-solver FD")
    ax.set_xticks(idx)
    ax.axhline(art["decision"]["thresholds"]["stiff_subspace_tau"] * et[0],
               color="gray", ls=":", lw=1,
               label=r"stiff threshold $\tau\,\lambda_{\max}$")
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "phase9_fisher_eigenspectrum.png", dpi=160)
    plt.close(fig)

    # ── 4. Sobol first-order indices ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    width = 0.27
    idx = np.arange(K)
    ax.bar(idx - width, pce["sobol_first_order_true"], width=width,
           label="True (Saltelli)", color="black")
    ax.bar(idx,         pce["sobol_first_order_surr"], width=width,
           label="PCE (analytic)", color="#1f77b4")
    ax.bar(idx + width, mlp["sobol_first_order_surr"], width=width,
           label="MLP (Saltelli)", color="#ff7f0e")
    ax.set_xticks(idx); ax.set_xticklabels([f"$c_{i}$" for i in range(K)])
    ax.set_ylabel(r"first-order Sobol index $S_1$")
    ax.set_xlabel(r"input coordinate")
    ax.set_title("First-order Sobol indices: surrogate vs. true-solver Saltelli")
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "phase9_sobol_first_order.png", dpi=160)
    plt.close(fig)

    # ── 5. Evaluation cost ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["PCE", "MLP"]
    sec_per_call = [pce["sec_per_call"], mlp["sec_per_call"]]
    sec_per_jac  = [pce["sec_per_jacobian"], mlp["sec_per_jacobian"]]
    x = np.arange(len(labels))
    width = 0.35
    ax.bar(x - width / 2, sec_per_call, width=width, label="predict (sec/call)",
           color="#1f77b4")
    ax.bar(x + width / 2, sec_per_jac, width=width, label="jacobian (sec/call)",
           color="#ff7f0e")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_yscale("log")
    ax.set_ylabel("wall time per call [s]")
    ax.set_title("Per-call evaluation cost")
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "phase9_evaluation_cost.png", dpi=160)
    plt.close(fig)

    print(f"Wrote 5 figures to {PLOT_DIR}")
    print(f"  winner: {decision['winner']}")


if __name__ == "__main__":
    main()
