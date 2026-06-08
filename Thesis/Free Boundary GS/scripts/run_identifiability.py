"""run_identifiability.py — Fisher analysis on MAST-U, DIII-D, ITER.

Central thesis question this script answers:

    Is the rank-deficiency pattern of the 4-parameter
    (paxis, Ip, alpha_m, alpha_n) forward map the SAME across three
    different tokamak machines?

For each device:
  1. Build the device, sensor layout, ForwardMap.
  2. Compute J = ∂G/∂θ via FD at θ_ref.
  3. Build a relative-noise σ vector (cross-device fair).
  4. Eigendecompose I(θ) = JᵀΣ⁻¹J.
  5. Extract the sloppy direction (smallest-λ eigenvector).
  6. Build a (alpha_m, alpha_n) marginal confidence ellipse from
     the Gauss-Newton posterior covariance.

Cross-device comparison:
  - Side-by-side bar chart of all four eigenvalues per device.
  - Eigenvector-decomposition table per device.
  - Sloppy-direction alignment matrix (3×3) — |cos angle| between the
    devices' sloppy directions.
  - (alpha_m, alpha_n) confidence-ellipse overlay across devices.

Outputs to ``Free Boundary GS Results/``:
  - identifiability_eigenvalues.png
  - identifiability_eigenvectors.png
  - identifiability_alpha_ellipse.png
  - identifiability_summary.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Free Boundary GS"))

from free_boundary_gs import (
    mastu_config, diiid_config, iter_lit_config,
    DeviceContext, wall_sensors, ForwardMap, Theta,
    relative_noise, fisher_information, eigenanalysis,
    posterior_covariance, signed_eigvec_alignment,
)


DEVICES = [
    ("MAST-U",  mastu_config),
    ("DIII-D",  diiid_config),
    ("ITER",    iter_lit_config),
]

# θ = (paxis, Ip, alpha_m, alpha_n).  Prior is a loose Gaussian centered
# at θ_ref with std of 30% of |θ_ref|: a weak-prior baseline that lets
# the data dominate where it can.
THETA_LABELS = ["paxis", "Ip", "alpha_m", "alpha_n"]

N_BPROBES    = 24
N_FLUX_LOOPS = 16


def prior_precision(theta_ref: Theta, rel_std: float = 0.3) -> np.ndarray:
    """Diagonal Gaussian prior precision: σ_k = rel_std · |θ_ref_k|."""
    v = theta_ref.as_array()
    sigma_prior = rel_std * np.abs(v)
    return np.diag(1.0 / (sigma_prior * sigma_prior))


def main():
    print("=" * 72)
    print("Free-boundary identifiability across MAST-U / DIII-D / ITER")
    print("=" * 72)

    out_dir = ROOT / "Free Boundary GS Results"
    out_dir.mkdir(exist_ok=True)

    payload = []
    for name, fac in DEVICES:
        dev = fac()
        print(f"\n[{name}] Fisher analysis …")
        t0 = time.perf_counter()
        ctx    = DeviceContext(dev)
        layout = wall_sensors(ctx, n_bprobes=N_BPROBES, n_flux_loops=N_FLUX_LOOPS)
        fm     = ForwardMap(ctx, layout)
        theta  = Theta.reference(dev)

        y     = fm(theta)
        sigma = relative_noise(y, layout, noise_level=0.01, floor_frac=1e-3)
        J     = fm.jacobian(theta, eps_rel=1e-3)        # (m, 4)
        I     = fisher_information(J, sigma)
        spec  = eigenanalysis(I, eps_rel=1e-3)
        Sigma_post = posterior_covariance(spec.I, prior_precision(theta))
        t_dev = time.perf_counter() - t0

        print(f"  done in {t_dev:.1f}s")
        print(f"  eigenvalues (descending): "
              + ", ".join(f"{w:.3e}" for w in spec.eigenvalues))
        print(f"  condition number: {spec.condition:.3e}")
        print(f"  rank @ eps_rel=1e-3: {spec.rank_eps} / 4")
        for k in range(4):
            v = spec.eigenvectors[:, k]
            comps = "  ".join(f"{lbl}={v[i]:+.3f}" for i, lbl in enumerate(THETA_LABELS))
            print(f"  v_{k+1} (λ={spec.eigenvalues[k]:.2e}):  {comps}")

        payload.append(dict(
            name=name, dev=dev, theta=theta, J=J, sigma=sigma,
            I=spec.I, eigenvalues=spec.eigenvalues, eigenvectors=spec.eigenvectors,
            condition=spec.condition, rank=spec.rank_eps,
            Sigma_post=Sigma_post,
            wall_time=t_dev,
        ))

    # ── Cross-device sloppy-direction alignment ────────────────────────
    print("\n" + "=" * 72)
    print("Cross-device sloppy-direction alignment matrix  (|cos θ|)")
    print("=" * 72)
    align = np.zeros((3, 3))
    sloppy_vecs = [p["eigenvectors"][:, -1] for p in payload]
    for i in range(3):
        for j in range(3):
            align[i, j] = signed_eigvec_alignment(sloppy_vecs[i], sloppy_vecs[j])
    header = "         " + "  ".join(f"{p['name']:>8s}" for p in payload)
    print(header)
    for i, p in enumerate(payload):
        row = f"{p['name']:>8s} " + "  ".join(f"{align[i,j]:>8.3f}" for j in range(3))
        print(row)

    print("\nSloppy-direction components per device:")
    for p in payload:
        v = p["eigenvectors"][:, -1]
        comps = ", ".join(f"{lbl}: {v[i]:+.3f}" for i, lbl in enumerate(THETA_LABELS))
        print(f"  {p['name']:>8s}:  {comps}")

    # ── Figure 1: eigenvalue spectra ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.22
    x = np.arange(4)
    colors = ["tab:purple", "tab:blue", "tab:orange"]
    for i, p in enumerate(payload):
        ax.bar(x + (i - 1) * width, p["eigenvalues"], width=width,
               color=colors[i], edgecolor="black", linewidth=0.4,
               label=p["name"])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\lambda_{{{k+1}}}$" for k in range(4)])
    ax.set_ylabel("Fisher eigenvalue")
    ax.set_title("Fisher eigenvalue spectra of the 4-parameter forward map")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend(loc="best", fontsize=10)
    fig.tight_layout()
    f1 = out_dir / "identifiability_eigenvalues.png"
    fig.savefig(f1, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {f1.name}")

    # ── Figure 2: eigenvector decomposition matrix per device ─────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, p in zip(axes, payload):
        V = p["eigenvectors"]      # (4, 4): columns = eigvecs
        im = ax.imshow(np.abs(V), cmap="RdBu_r", vmin=-1, vmax=1)
        # Show signed magnitudes
        im = ax.imshow(V, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{V[i, j]:+.2f}", ha="center", va="center",
                        fontsize=8,
                        color="white" if abs(V[i, j]) > 0.5 else "black")
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"$v_{{{k+1}}}$\n$\\lambda$={p['eigenvalues'][k]:.1e}"
                             for k in range(4)], fontsize=8)
        ax.set_yticks(range(4))
        ax.set_yticklabels(THETA_LABELS)
        ax.set_title(p["name"])
        plt.colorbar(im, ax=ax, shrink=0.7, label="component")
    fig.suptitle("Fisher eigenvectors (columns) per device\n"
                 "Stiff direction on the left ($v_1$, largest $\\lambda$); "
                 "sloppy on the right ($v_4$, smallest $\\lambda$).",
                 fontsize=11)
    fig.tight_layout()
    f2 = out_dir / "identifiability_eigenvectors.png"
    fig.savefig(f2, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {f2.name}")

    # ── Figure 3: (alpha_m, alpha_n) confidence ellipses ──────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, p in enumerate(payload):
        # Marginal posterior on (alpha_m, alpha_n) = indices (2, 3)
        Sub = p["Sigma_post"][np.ix_([2, 3], [2, 3])]
        mean = p["theta"].as_array()[2:]
        # 1-sigma ellipse
        w, U = np.linalg.eigh(Sub)
        angle = np.degrees(np.arctan2(U[1, 0], U[0, 0]))
        from matplotlib.patches import Ellipse
        for n_sigma, alpha in [(1, 0.4), (2, 0.15)]:
            ell = Ellipse(xy=mean,
                          width=2 * n_sigma * np.sqrt(max(w[0], 0)),
                          height=2 * n_sigma * np.sqrt(max(w[1], 0)),
                          angle=angle,
                          color=colors[i], alpha=alpha,
                          ec=colors[i], lw=1.2 if n_sigma == 1 else 0.7)
            ax.add_patch(ell)
        ax.scatter([mean[0]], [mean[1]], marker="x", c=colors[i], s=80,
                   label=f"{p['name']}  (det $\\Sigma_{{m,n}}$ = "
                          f"{np.linalg.det(Sub):.1e})")
    ax.set_xlabel("$\\alpha_m$")
    ax.set_ylabel("$\\alpha_n$")
    ax.set_title("Marginal posterior confidence ellipses (1σ, 2σ) on (α_m, α_n)\n"
                 "Larger ellipse ⇒ profile-shape parameters less well constrained")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", "datalim")
    fig.tight_layout()
    f3 = out_dir / "identifiability_alpha_ellipse.png"
    fig.savefig(f3, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {f3.name}")

    # ── JSON summary ──────────────────────────────────────────────────
    summary = {
        "devices": [
            {
                "name": p["name"],
                "theta_ref": dict(zip(THETA_LABELS, p["theta"].as_array().tolist())),
                "eigenvalues": p["eigenvalues"].tolist(),
                "eigenvectors": p["eigenvectors"].tolist(),
                "condition_number": float(p["condition"]),
                "rank_at_eps_1e-3": int(p["rank"]),
                "Sigma_post": p["Sigma_post"].tolist(),
                "alpha_marginal_cov": p["Sigma_post"][np.ix_([2,3],[2,3])].tolist(),
                "alpha_marginal_det": float(np.linalg.det(
                    p["Sigma_post"][np.ix_([2,3],[2,3])]
                )),
                "wall_time_s": float(p["wall_time"]),
            }
            for p in payload
        ],
        "cross_device_sloppy_alignment": align.tolist(),
        "sloppy_direction_per_device": {
            p["name"]: {
                lbl: float(p["eigenvectors"][i, -1])
                for i, lbl in enumerate(THETA_LABELS)
            }
            for p in payload
        },
        "n_sensors": int(payload[0]["J"].shape[0]),
        "n_bprobes": N_BPROBES, "n_flux_loops": N_FLUX_LOOPS,
        "noise_model": "relative 1% with 0.1%-of-max floor per sensor type",
        "prior_precision": "diagonal Gaussian, σ_k = 0.3 · |θ_ref_k|",
    }
    f_json = out_dir / "identifiability_summary.json"
    with open(f_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {f_json.name}")

    print("\n" + "=" * 72)
    print("Headline")
    print("=" * 72)
    print(f"Per-device condition numbers (λ_max / λ_min_positive):")
    for p in payload:
        print(f"  {p['name']:>8s}: {p['condition']:.3e}  "
              f"(rank @ eps_rel=1e-3: {p['rank']} / 4)")
    print(f"\nSloppy-direction cross-alignment (|cos|):")
    print(f"  MAST-U  ↔ DIII-D : {align[0,1]:.3f}")
    print(f"  MAST-U  ↔ ITER   : {align[0,2]:.3f}")
    print(f"  DIII-D  ↔ ITER   : {align[1,2]:.3f}")
    print(f"  (1.0 = identical sloppy direction; 0.0 = orthogonal)")


if __name__ == "__main__":
    main()
