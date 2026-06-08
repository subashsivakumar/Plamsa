"""run_theta_stability.py — Is the universal sloppy direction θ-stable?

Proposition 1 in the progress report claims the dominant sloppy
eigendirection is dominantly p_axis on every device and aligns
across devices to within |cos| >= 0.996.  But that's based on Fisher
evaluated at ONE operating point per device --- θ_ref.

This script tests whether the claim is structural over the operating
envelope or just an accident at θ_ref.  Method:

  For each device:
    1. Sample N_samples θ from N(θ_ref, (rel_std * |θ_ref|)^2)
    2. At each sample compute J, I, eigendecompose, store the sloppy
       eigenvector
    3. Report within-device alignment: |cos| between every pair of
       sloppy directions from samples on the SAME device
  Cross-device:
    - Compare mean sloppy directions across devices

If within-device |cos| >= 0.99 across all samples, the sloppy
direction is operating-envelope-stable on that device — Prop 1 is
upgraded from "verified at θ_ref" to "structural".  Same conclusion
if cross-device means align at |cos| >= 0.99.

Outputs in `Free Boundary GS Results/`:
  - theta_stability_within_device.png       (alignment histograms per device)
  - theta_stability_cross_device.png        (cross-device alignment matrix)
  - theta_stability_summary.json            (machine-readable record)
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
    signed_eigvec_alignment,
)


DEVICES = [
    ("MAST-U",  mastu_config),
    ("DIII-D",  diiid_config),
    ("ITER",    iter_lit_config),
]

THETA_LABELS = ["paxis", "Ip", "alpha_m", "alpha_n"]

# Perturbation: Gaussian on each θ component with relative std 10% of |θ_ref|
N_SAMPLES = 8
REL_STD   = 0.10
SEED      = 1

N_BPROBES    = 24
N_FLUX_LOOPS = 16


def sample_theta(theta_ref: Theta, n: int, rel_std: float,
                  rng: np.random.Generator) -> list[Theta]:
    """Draw n perturbations of θ_ref by Gaussian relative noise."""
    base = theta_ref.as_array()
    stds = rel_std * np.abs(base)
    samples = []
    for _ in range(n):
        # Clip to safe ranges so the forward solve has a chance:
        # alpha_m, alpha_n must be > 0; paxis must be > 0 for a
        # physical pressure profile.
        v = base + rng.standard_normal(4) * stds
        v[0] = max(v[0], 0.1 * base[0])      # paxis > 0
        v[1] = max(v[1], 0.1 * base[1])      # Ip > 0
        v[2] = max(v[2], 0.2)                 # alpha_m well clear of 0
        v[3] = max(v[3], 0.5)                 # alpha_n well clear of 0
        samples.append(Theta(*v))
    return samples


def main():
    print("=" * 72)
    print("θ-stability of the universal sloppy direction across 3 devices")
    print("=" * 72)
    print(f"  N samples per device: {N_SAMPLES}")
    print(f"  Perturbation: Gaussian, relative std {REL_STD:.0%} per component")
    print(f"  Seed: {SEED}")

    out_dir = ROOT / "Free Boundary GS Results"
    out_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    # ── Per-device sampling ──────────────────────────────────────────
    per_device = []
    for name, fac in DEVICES:
        dev = fac()
        print(f"\n[{name}] sampling θ-stability …")
        t0 = time.perf_counter()
        ctx    = DeviceContext(dev)
        layout = wall_sensors(ctx, n_bprobes=N_BPROBES, n_flux_loops=N_FLUX_LOOPS)
        fm     = ForwardMap(ctx, layout)

        theta_ref = Theta.reference(dev)
        # Always include θ_ref as the first sample (index 0)
        thetas = [theta_ref] + sample_theta(theta_ref, N_SAMPLES - 1, REL_STD, rng)

        sloppy_vecs: list[np.ndarray] = []
        eigvals_list: list[np.ndarray] = []
        successes: list[bool] = []
        for k, th in enumerate(thetas):
            y = fm(th)
            if not np.all(np.isfinite(y)):
                print(f"   sample {k:2d}: forward map NaN, skipping")
                successes.append(False); continue
            sigma = relative_noise(y, layout, noise_level=0.01, floor_frac=1e-3)
            J     = fm.jacobian(th, eps_rel=1e-3)
            if not np.all(np.isfinite(J)):
                print(f"   sample {k:2d}: Jacobian NaN, skipping")
                successes.append(False); continue
            I    = fisher_information(J, sigma)
            spec = eigenanalysis(I, eps_rel=1e-3)
            sloppy_vecs.append(spec.eigenvectors[:, -1].copy())
            eigvals_list.append(spec.eigenvalues.copy())
            successes.append(True)

        n_ok = len(sloppy_vecs)
        t_dev = time.perf_counter() - t0
        print(f"   {n_ok}/{N_SAMPLES} samples succeeded ({t_dev:.1f}s total)")

        if n_ok == 0:
            print("   no samples succeeded — skipping device")
            continue

        sloppy_arr = np.asarray(sloppy_vecs)        # (n_ok, 4)
        # Within-device alignment: |cos| of each sample's sloppy direction
        # against the FIRST successful sample's sloppy direction (taken
        # as the per-device reference).  This is the relevant invariance
        # check: do different θ on the SAME device give the same sloppy
        # direction?
        ref_vec = sloppy_arr[0]
        within_align = np.array([signed_eigvec_alignment(v, ref_vec)
                                  for v in sloppy_arr])
        # Mean sloppy direction (after sign-flipping each to align with ref)
        signed = np.array([v if (v @ ref_vec) > 0 else -v for v in sloppy_arr])
        mean_vec = signed.mean(axis=0)
        mean_vec = mean_vec / max(np.linalg.norm(mean_vec), 1e-300)

        print(f"   within-device |cos|: min={within_align.min():.4f}, "
              f"mean={within_align.mean():.4f}, max={within_align.max():.4f}")
        print(f"   mean sloppy direction: " + ", ".join(
            f"{lbl}={mean_vec[i]:+.3f}" for i, lbl in enumerate(THETA_LABELS)
        ))

        per_device.append(dict(
            name=name, dev=dev, theta_ref=theta_ref, thetas=thetas,
            successes=successes, sloppy_vecs=sloppy_arr,
            ref_vec=ref_vec, mean_vec=mean_vec,
            within_align=within_align, eigvals=np.asarray(eigvals_list),
            wall_time=t_dev,
        ))

    # ── Cross-device alignment of mean sloppy directions ─────────────
    print("\n" + "=" * 72)
    print("Cross-device alignment of MEAN sloppy directions  (|cos|)")
    print("=" * 72)
    n_dev = len(per_device)
    cross_align = np.zeros((n_dev, n_dev))
    for i in range(n_dev):
        for j in range(n_dev):
            cross_align[i, j] = signed_eigvec_alignment(
                per_device[i]["mean_vec"], per_device[j]["mean_vec"]
            )
    header = "       " + "  ".join(f"{p['name']:>8s}" for p in per_device)
    print(header)
    for i, p in enumerate(per_device):
        row = f"{p['name']:>6s} " + "  ".join(
            f"{cross_align[i,j]:>8.4f}" for j in range(n_dev)
        )
        print(row)

    # All-pairs sample-level cross-device alignment (sanity)
    print("\nAll-pairs cross-device sample alignment (min over pairs):")
    for i in range(n_dev):
        for j in range(i + 1, n_dev):
            vi = per_device[i]["sloppy_vecs"]
            vj = per_device[j]["sloppy_vecs"]
            aligns = [signed_eigvec_alignment(a, b) for a in vi for b in vj]
            print(f"  {per_device[i]['name']:>6s} ↔ {per_device[j]['name']:<6s}:  "
                  f"min={min(aligns):.4f}  median={np.median(aligns):.4f}  "
                  f"max={max(aligns):.4f}  (n pairs = {len(aligns)})")

    # ── Figure 1: within-device alignment per device ──────────────────
    fig, axes = plt.subplots(1, len(per_device), figsize=(12, 4),
                              sharey=True)
    colors = ["tab:purple", "tab:blue", "tab:orange"]
    for i, (ax, p) in enumerate(zip(axes, per_device)):
        ax.bar(np.arange(p["within_align"].size), p["within_align"],
               color=colors[i], edgecolor="black", linewidth=0.4)
        ax.axhline(0.99, color="red", linestyle="--", lw=1.0,
                   label="|cos| = 0.99")
        ax.axhline(0.999, color="darkred", linestyle=":", lw=1.0, alpha=0.7,
                   label="|cos| = 0.999")
        ax.set_ylim(0.9, 1.005)
        ax.set_xlabel("θ-sample index")
        if i == 0:
            ax.set_ylabel("|cos(sloppy_k, sloppy_ref)|")
        ax.set_title(f"{p['name']}\n"
                     f"min={p['within_align'].min():.4f},  "
                     f"mean={p['within_align'].mean():.4f}")
        ax.grid(True, axis="y", alpha=0.3)
        if i == 0:
            ax.legend(loc="lower right", fontsize=8)
    fig.suptitle(
        "Within-device sloppy-direction stability across θ perturbations  "
        f"({N_SAMPLES} samples, {REL_STD:.0%} relative noise on θ)",
        fontsize=11, y=1.02,
    )
    fig.tight_layout()
    f1 = out_dir / "theta_stability_within_device.png"
    fig.savefig(f1, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {f1.name}")

    # ── Figure 2: cross-device alignment matrix ───────────────────────
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cross_align, cmap="viridis", vmin=0.9, vmax=1.0,
                   aspect="equal")
    for i in range(n_dev):
        for j in range(n_dev):
            ax.text(j, i, f"{cross_align[i,j]:.4f}",
                    ha="center", va="center",
                    color="white" if cross_align[i, j] < 0.97 else "black",
                    fontsize=11)
    ax.set_xticks(range(n_dev))
    ax.set_xticklabels([p["name"] for p in per_device])
    ax.set_yticks(range(n_dev))
    ax.set_yticklabels([p["name"] for p in per_device])
    plt.colorbar(im, ax=ax, label="|cos|", shrink=0.7)
    ax.set_title("Cross-device alignment of mean sloppy direction\n"
                 f"(averaged over {N_SAMPLES} θ samples per device)")
    fig.tight_layout()
    f2 = out_dir / "theta_stability_cross_device.png"
    fig.savefig(f2, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {f2.name}")

    # ── JSON summary ──────────────────────────────────────────────────
    summary = {
        "config": {
            "n_samples": N_SAMPLES,
            "rel_std":   REL_STD,
            "seed":      SEED,
            "n_bprobes": N_BPROBES,
            "n_flux_loops": N_FLUX_LOOPS,
            "noise_model": "relative 1% with 0.1%-of-max floor per type",
        },
        "per_device": [
            {
                "name": p["name"],
                "theta_ref": dict(zip(THETA_LABELS, p["theta_ref"].as_array().tolist())),
                "n_successful": int(p["sloppy_vecs"].shape[0]),
                "within_alignment": {
                    "min":     float(p["within_align"].min()),
                    "mean":    float(p["within_align"].mean()),
                    "max":     float(p["within_align"].max()),
                    "all":     p["within_align"].tolist(),
                },
                "mean_sloppy_direction": dict(zip(THETA_LABELS, p["mean_vec"].tolist())),
                "reference_sloppy_direction": dict(zip(THETA_LABELS, p["ref_vec"].tolist())),
            }
            for p in per_device
        ],
        "cross_device_alignment_matrix": {
            f"{per_device[i]['name']}_to_{per_device[j]['name']}":
                float(cross_align[i, j])
            for i in range(n_dev) for j in range(n_dev)
        },
        "headline": (
            "Prop 1 upgraded: if within-device alignment >= 0.99 on all "
            "devices AND cross-device mean-direction alignment >= 0.99, "
            "the sloppy direction is structural over the operating "
            "envelope, not an accident at θ_ref."
        ),
    }
    f_json = out_dir / "theta_stability_summary.json"
    with open(f_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {f_json.name}")

    # ── Headline verdict ──────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("Verdict")
    print("=" * 72)
    all_within_ok = all(p["within_align"].min() >= 0.99 for p in per_device)
    all_cross_ok  = all(cross_align[i, j] >= 0.99
                        for i in range(n_dev) for j in range(n_dev))
    if all_within_ok:
        print("  Within-device: |cos| >= 0.99 on every sample of every device ✓")
        print("    -> the sloppy direction is operating-envelope-stable per device")
    else:
        worst = min(p["within_align"].min() for p in per_device)
        print(f"  Within-device: WORST |cos| = {worst:.4f} (threshold 0.99)")
        print("    -> the sloppy direction varies with θ on at least one device")
    if all_cross_ok:
        print("  Cross-device:  mean alignments >= 0.99 between every pair ✓")
        print("    -> the universal sloppy direction is θ-robust")
    else:
        worst = min(cross_align[i, j]
                    for i in range(n_dev) for j in range(n_dev) if i != j)
        print(f"  Cross-device:  WORST off-diagonal alignment = {worst:.4f}")
        print("    -> universality of the sloppy direction depends on θ")

    if all_within_ok and all_cross_ok:
        print("\nProp 1 IS STRUCTURAL: paxis is the universal sloppy direction "
              "across the operating envelope on every device.")
    else:
        print("\nProp 1 needs revision: the report's 'universal sloppy direction' "
              "claim is not stable under θ perturbation.")


if __name__ == "__main__":
    main()
