"""chapter7_followup.py --- post-scout verification of the multimodality claim.

The first scout (chapter7_scout.py) reported multimodality based on
the labelled magnetic-axis position returned by FreeGS's
critical.find_critical().  This is suspect because MAST-U's
shape-controlled coil configuration has many O-points outside the
plasma (the coil flux structures), and find_axis() can latch on to
any of them depending on the starting condition --- even when the
actual converged equilibrium is identical.

This follow-up loads the saved psi fields directly and computes
field-level distances:
    d_psi_field(a, b) = ||psi_a - psi_b||_2 / ||psi_a||_2
    d_jphi_field(a, b) = ||jphi_a - jphi_b||_2 / ||jphi_a||_2

If d_psi_field < 1%, the equilibria are identical (same branch, just
different axis labelling).  If d_psi_field > 5%, the equilibria are
genuinely different.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Free Boundary GS"))
OUT_DIR = ROOT / "Free Boundary GS Results" / "chapter7_scout"
NPZ_FILE = OUT_DIR / "chapter7_scout_results.npz"


def main():
    if not NPZ_FILE.exists():
        print(f"Missing {NPZ_FILE}; run chapter7_scout.py first.")
        return
    data = np.load(NPZ_FILE, allow_pickle=True)
    names    = list(data["names"])
    psi_all  = data["psi"]        # (N_runs, nx, ny)
    y_all    = data["y"]
    R_ax_all = data["R_axis"]
    Z_ax_all = data["Z_axis"]
    psi_ax_all = data["psi_axis"]
    N = len(names)
    print("=" * 80)
    print(" Chapter 7 follow-up: psi-field distances")
    print("=" * 80)
    print(f"  Loaded {N} converged equilibria.")
    print()

    # ── direct psi-field distances ──────────────────────────────────────
    print(f"  Pairwise ||psi_a - psi_b||_2 / ||psi_a||_2 :")
    print("-" * 80)
    print(f"   {'A':>14s}  {'B':<14s}  "
          f"{'d_psi_field':>14s}  {'d_axis[m]':>11s}  "
          f"{'d_y':>9s}  verdict")
    print("-" * 80)
    same_field_pairs = 0
    diff_field_pairs = 0
    for i in range(N):
        for j in range(i+1, N):
            psi_a = psi_all[i]
            psi_b = psi_all[j]
            d_field = float(np.linalg.norm(psi_a - psi_b) /
                            max(np.linalg.norm(psi_a), 1e-12))
            d_axis  = float(np.hypot(R_ax_all[i] - R_ax_all[j],
                                      Z_ax_all[i] - Z_ax_all[j]))
            d_y     = float(np.linalg.norm(y_all[i] - y_all[j]) /
                            max(np.linalg.norm(y_all[i]), 1e-12))
            if d_field < 0.01:
                tag = "same field"
                same_field_pairs += 1
            elif d_field > 0.05:
                tag = "GENUINELY DIFFERENT"
                diff_field_pairs += 1
            else:
                tag = "marginal"
            print(f"   {names[i]:>14s}  {names[j]:<14s}  "
                  f"{d_field:>14.5f}  {d_axis:>11.4f}  "
                  f"{d_y:>9.5f}  {tag}")
    print()
    print(f"  Summary: {same_field_pairs}/{N*(N-1)//2} pairs have "
          f"d_psi_field < 1%; {diff_field_pairs} have > 5%.")
    print()

    # ── histogram of d_psi_field ────────────────────────────────────────
    d_field_list = []
    for i in range(N):
        for j in range(i+1, N):
            d_field = float(np.linalg.norm(psi_all[i] - psi_all[j]) /
                            max(np.linalg.norm(psi_all[i]), 1e-12))
            d_field_list.append(d_field)
    d_field_arr = np.array(d_field_list)

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.hist(d_field_arr, bins=30, color="tab:blue", edgecolor="black")
    ax.axvline(0.01, color="green", linestyle="--",
               label="1% (same field)")
    ax.axvline(0.05, color="red", linestyle="--",
               label="5% (genuinely different)")
    ax.set_xlabel(r"$\|\psi_a - \psi_b\|_2 / \|\psi_a\|_2$")
    ax.set_ylabel("pair count")
    ax.set_title("Chapter 7 follow-up: distribution of pairwise "
                 r"$\psi$-field distances")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fname = OUT_DIR / "chapter7_followup_dpsi_hist.png"
    fig.savefig(fname, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── side-by-side diff for the worst pair ────────────────────────────
    worst_idx = int(np.argmax(d_field_arr))
    pairs = [(i, j) for i in range(N) for j in range(i+1, N)]
    i_w, j_w = pairs[worst_idx]
    psi_a, psi_b = psi_all[i_w], psi_all[j_w]
    diff = psi_b - psi_a

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, field, title in [
        (axes[0], psi_a, f"{names[i_w]} (psi_ax={psi_ax_all[i_w]:.2f})"),
        (axes[1], psi_b, f"{names[j_w]} (psi_ax={psi_ax_all[j_w]:.2f})"),
        (axes[2], diff, f"diff: max|diff|={np.max(np.abs(diff)):.2e}"),
    ]:
        cmap = "RdBu_r"
        vmax = float(np.max(np.abs(field)))
        cf = ax.contourf(field.T, levels=25, cmap=cmap,
                          vmin=-vmax, vmax=vmax)
        plt.colorbar(cf, ax=ax, shrink=0.7)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Chapter 7 follow-up: worst-pair psi fields "
                 f"(d_psi_field = {d_field_arr[worst_idx]:.5f})",
                 fontsize=11)
    fig.tight_layout()
    fname = OUT_DIR / "chapter7_followup_worst_pair.png"
    fig.savefig(fname, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname.relative_to(ROOT)}")

    # ── verdict ──────────────────────────────────────────────────────────
    print()
    print("─" * 80)
    print(" CHAPTER 7 FOLLOW-UP VERDICT")
    print("─" * 80)
    if diff_field_pairs == 0 and same_field_pairs == N*(N-1)//2:
        print("   SINGLE EQUILIBRIUM.  All initial conditions converge to")
        print("   the SAME psi field; the apparent multimodality of the")
        print("   first scout was a labelling artefact (find_axis picking")
        print("   different O-points in the SAME field).")
        print("   --> Multimodality at theta_ref is NOT present.  The")
        print("       scout needs a parameter-sweep or deflation regime")
        print("       to test bifurcation hypotheses.")
    elif diff_field_pairs > 0:
        print(f"   {diff_field_pairs} pair(s) have d_psi_field > 5%.")
        print("   --> Genuine multimodality may be present; inspect the")
        print("       worst-pair figure for the structural difference.")
    else:
        print("   Mixed results --- see the histogram for the distribution.")
    print("─" * 80)


if __name__ == "__main__":
    main()
