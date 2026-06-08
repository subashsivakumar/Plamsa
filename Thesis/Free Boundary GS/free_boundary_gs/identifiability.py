"""identifiability.py — Fisher information + eigenanalysis on the
4-parameter free-boundary forward map.

For each device:

    I(θ) = J(θ)ᵀ Σ⁻¹ J(θ)             (4×4 expected Fisher information)
    I = V Λ Vᵀ                         (eigendecomposition)

Sloppy direction = eigenvector with the smallest Λ.  Two profile-shape
parameters (alpha_m, alpha_n) of the FreeGS ``ConstrainPaxisIp`` family
are expected to be poorly identifiable from boundary magnetics; this
module is what lets the thesis test whether that sloppy direction is
geometry-universal across MAST-U, DIII-D, ITER, or device-specific.

All pure NumPy.  No JAX required.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sensors import SensorLayout


# ── noise model (relative-only, for fair cross-device comparison) ────────

def relative_noise(y_clean: np.ndarray, layout: SensorLayout,
                   noise_level: float = 0.01,
                   floor_frac: float = 1e-3) -> np.ndarray:
    """σ_i = max(noise_level * |y_i|, floor_frac * max(|y_per_type|)).

    Per-type relative noise so absolute signal magnitude (which varies
    by ~5 decades across MAST-U/DIII-D/ITER) does not contaminate the
    cross-device identifiability comparison.  The floor is set per
    type to a tiny fraction of that type's maximum signal —
    prevents zero σ when y_i happens to be near zero.
    """
    y = np.asarray(y_clean, dtype=float).ravel()
    types = np.asarray(layout.types)
    sigma = np.empty_like(y, dtype=float)
    for t in ("BR", "BZ", "flux"):
        mask = (types == t)
        if mask.any():
            ymax = float(np.max(np.abs(y[mask])))
            floor = floor_frac * max(ymax, 1e-300)
            sigma[mask] = np.maximum(noise_level * np.abs(y[mask]), floor)
    return sigma


# ── Fisher info ──────────────────────────────────────────────────────────

def fisher_information(J: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """I = Jᵀ diag(1/σ²) J.  Returns a (K, K) PSD matrix."""
    J = np.asarray(J, dtype=float)
    sigma = np.asarray(sigma, dtype=float).ravel()
    if J.shape[0] != sigma.size:
        raise ValueError(f"J has {J.shape[0]} rows, sigma has {sigma.size}.")
    inv_var = 1.0 / (sigma * sigma)
    I = J.T @ (J * inv_var[:, None])
    return 0.5 * (I + I.T)


@dataclass
class FisherSpectrum:
    """Eigendecomposition of I(θ) for a single device."""
    I:           np.ndarray              # (K, K)
    eigenvalues: np.ndarray              # (K,)  descending order
    eigenvectors: np.ndarray             # (K, K)  columns are eigenvectors
    condition:   float
    rank_eps:    int                     # # eigvals > eps_rel * λ_max
    eps_rel:     float


def eigenanalysis(I: np.ndarray, eps_rel: float = 1e-3) -> FisherSpectrum:
    I = 0.5 * (I + I.T)
    w, V = np.linalg.eigh(I)
    idx = np.argsort(w)[::-1]
    w = w[idx]; V = V[:, idx]
    lam_max = float(w[0]) if w.size else 0.0
    thr = eps_rel * max(lam_max, 0.0)
    rank = int(np.sum(w > thr))
    lam_min_pos = float(w[w > 0].min()) if np.any(w > 0) else float("inf")
    cond = (lam_max / lam_min_pos) if lam_min_pos < float("inf") and lam_max > 0 else float("inf")
    return FisherSpectrum(I=I, eigenvalues=w, eigenvectors=V,
                          condition=cond, rank_eps=rank, eps_rel=eps_rel)


# ── posterior covariance with a Gaussian prior ───────────────────────────

def posterior_covariance(I: np.ndarray, prior_precision: np.ndarray) -> np.ndarray:
    """Gauss-Newton posterior covariance Σ_post = (I + C₀⁻¹)⁻¹.

    Always SPD with a proper Gaussian prior even when I alone is
    rank-deficient.  Use ``np.linalg.solve``, never ``np.linalg.inv``.
    """
    I = np.asarray(I, dtype=float)
    C0_inv = np.asarray(prior_precision, dtype=float)
    K = I.shape[0]
    if C0_inv.shape != (K, K):
        raise ValueError(f"prior_precision must be ({K},{K}).")
    H = 0.5 * (I + C0_inv + (I + C0_inv).T)
    return np.linalg.solve(H, np.eye(K))


# ── sloppy direction extraction ──────────────────────────────────────────

def sloppy_direction(spec: FisherSpectrum) -> np.ndarray:
    """Eigenvector with smallest eigenvalue (the sloppiest direction)."""
    return spec.eigenvectors[:, -1].copy()


def stiff_direction(spec: FisherSpectrum) -> np.ndarray:
    """Eigenvector with largest eigenvalue (the stiffest direction)."""
    return spec.eigenvectors[:, 0].copy()


def signed_eigvec_alignment(v1: np.ndarray, v2: np.ndarray) -> float:
    """|cos(angle(v1, v2))| ∈ [0, 1].  1 = parallel (regardless of
    sign flip — eigenvectors don't have a canonical orientation)."""
    v1 = v1 / max(np.linalg.norm(v1), 1e-300)
    v2 = v2 / max(np.linalg.norm(v2), 1e-300)
    return float(abs(v1 @ v2))


# ── geometry helpers and physical-threshold rank ─────────────────────────

def outboard_midplane_gap(ctx, cfg) -> float:
    """Conventional gap-to-radius ratio d/a, using the outboard midplane.

    The "gap" is the distance from the LCFS outboard midplane point
    (R = R₀ + a, Z = 0) to the wall at the same Z, in the outward
    direction.  This is the standard EFIT/Equinox convention and
    matches the geometric quantity entering the Phase B' vacuum-decay
    rate -0.5 log(1 + d/a).

    Returns NaN if the wall has no positive-Z=0 crossing outside
    R₀ + a (shouldn't happen for sensible device configs).
    """
    wall = ctx.tokamak.wall
    if wall is None:
        raise ValueError(f"Device {cfg.name!r} has no wall.")
    Rw = np.asarray(wall.R, dtype=float)
    Zw = np.asarray(wall.Z, dtype=float)
    # Close the loop
    Rc = np.concatenate([Rw, Rw[:1]])
    Zc = np.concatenate([Zw, Zw[:1]])

    R_lcfs_out = cfg.R0 + cfg.a
    # Find segments crossing Z=0 with R > R_lcfs_out
    R_intersections: list[float] = []
    for i in range(len(Zc) - 1):
        z1, z2 = Zc[i], Zc[i + 1]
        if z1 == z2:
            continue
        if (z1 * z2) <= 0.0:  # crosses zero (or touches)
            t = -z1 / (z2 - z1)
            R_cross = Rc[i] + t * (Rc[i + 1] - Rc[i])
            if R_cross > R_lcfs_out:
                R_intersections.append(R_cross)
    if not R_intersections:
        return float("nan")
    R_wall_outboard = float(min(R_intersections))  # nearest to LCFS
    return (R_wall_outboard - R_lcfs_out) / cfg.a


def rank_at_sigma_threshold(spec: FisherSpectrum,
                            sigma_threshold: float) -> int:
    """Count modes with σ_CR(k) = 1/√λ_k below ``sigma_threshold``.

    A physical, cross-device-meaningful rank criterion: a mode is
    "identifiable" if its CR floor is below the chosen significance
    level on the parameter being inferred.  For Legendre coefficients
    of order 1, σ_threshold = 1 is a natural default (parameter
    determined to better than its own scale).

    Independent of λ_max, so devices with very different leading-mode
    sensitivity can still be compared on the same footing.
    """
    lam = np.asarray(spec.eigenvalues, dtype=float)
    sigma_cr = np.where(lam > 0,
                        1.0 / np.sqrt(np.maximum(lam, 1e-300)),
                        np.inf)
    return int(np.sum(sigma_cr < float(sigma_threshold)))


__all__ = [
    "relative_noise",
    "fisher_information",
    "FisherSpectrum",
    "eigenanalysis",
    "posterior_covariance",
    "sloppy_direction", "stiff_direction",
    "signed_eigvec_alignment",
    "outboard_midplane_gap",
    "rank_at_sigma_threshold",
]
