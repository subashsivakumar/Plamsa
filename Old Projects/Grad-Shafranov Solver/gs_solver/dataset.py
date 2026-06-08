"""
dataset.py — Synthetic (θ, y_pred) dataset generation for the surrogate.

Pipeline
--------
For each θ drawn from the prior:

    profile.set_parameter_vector(θ)
        → FixedBoundaryGSSolver.solve(psi_init=prev_psi)   [warm-start]
        → if converged: y = diagnostic_op.observe(result)
        → store (θ, y), update prev_psi
        → if not converged: skip, reset prev_psi

This is the training data the forward surrogate learns and the SBC loop
re-runs end-to-end.  Sequential execution only — multiprocessing and
HDF5 chunking are deferred to v2.

v1 limitations (documented in the thesis)
-----------------------------------------
1. Direct (non-log) parameterization with rejection sampling: when any
   c_k draw falls outside ``bounds`` it is rejected.  Strictly this makes
   the effective prior a TRUNCATED Gaussian, while ``log_prior`` returns
   the full Gaussian density.  For SBC validity (Talts et al. 2018)
   these must match.  We mitigate by sizing C₀ so the rejection rate is
   well below 1%; we ``RuntimeError`` if it exceeds the budget.
   The clean v2 fix is α_k = log(c_k) reparameterization (Gaussian over
   α, c_k = exp(α_k) > 0 always, no rejection, exact prior match).
2. .npz storage only — no HDF5 chunking, no checkpointing, no resume.
3. No parallelism — single-process sequential loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import numpy as np

from .config import DatasetConfig, SolverConfig
from .grids import RectangularGrid
from .profiles import SplineProfile
from .solver import FixedBoundaryGSSolver

if TYPE_CHECKING:
    from .geometry import PlasmaBoundary
    from .diagnostics import DiagnosticOperator


# ── Prior over θ ──────────────────────────────────────────────────────────────

_MAX_REJECTIONS_PER_SAMPLE = 1000


@dataclass
class PriorSpec:
    """Gaussian prior θ ~ N(μ₀, C₀) with rectangular admissibility bounds.

    Attributes
    ----------
    mean    : (n_params,) prior mean μ₀
    cov     : (n_params, n_params) prior covariance C₀ (must be SPD)
    cov_inv : (n_params, n_params) prior precision C₀⁻¹
    bounds  : tuple (low, high) of (n_params,) arrays.  Samples outside
              the box are rejected; ``log_prior`` ignores the truncation
              (see v1 limitation #1 in the module docstring).
    """
    mean:    np.ndarray
    cov:     np.ndarray
    cov_inv: np.ndarray
    bounds:  tuple

    def __post_init__(self) -> None:
        self.mean    = np.asarray(self.mean,    dtype=float).ravel()
        self.cov     = np.asarray(self.cov,     dtype=float)
        self.cov_inv = np.asarray(self.cov_inv, dtype=float)
        low, high    = self.bounds
        low          = np.asarray(low,  dtype=float).ravel()
        high         = np.asarray(high, dtype=float).ravel()
        self.bounds  = (low, high)

        p = self.mean.size
        if self.cov.shape     != (p, p):
            raise ValueError(f"cov must be ({p},{p}), got {self.cov.shape}.")
        if self.cov_inv.shape != (p, p):
            raise ValueError(f"cov_inv must be ({p},{p}), got {self.cov_inv.shape}.")
        if low.shape != (p,) or high.shape != (p,):
            raise ValueError(f"bounds must be two ({p},) arrays.")
        if np.any(low >= high):
            raise ValueError("bounds: every low_k must be < high_k.")

    # ── sampling ────────────────────────────────────────────────────────────

    def _in_bounds(self, theta: np.ndarray) -> bool:
        low, high = self.bounds
        return bool(np.all(theta >= low) and np.all(theta <= high))

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """Draw one θ ~ N(μ₀, C₀), rejecting samples outside ``bounds``.

        Raises
        ------
        RuntimeError if more than ``_MAX_REJECTIONS_PER_SAMPLE`` consecutive
        rejections occur — that indicates a too-wide prior; either tighten
        C₀ or move to a log-space (α = log c) reparameterization.
        """
        for _ in range(_MAX_REJECTIONS_PER_SAMPLE):
            theta = rng.multivariate_normal(self.mean, self.cov)
            if self._in_bounds(theta):
                return theta
        raise RuntimeError(
            "Prior rejection rate too high — tighten C₀ or use log-space "
            "reparameterization."
        )

    def sample_batch(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``n`` accepted samples, returned as an (n, n_params) array."""
        out = np.empty((int(n), self.n_params), dtype=float)
        for i in range(int(n)):
            out[i] = self.sample(rng)
        return out

    # ── log-density ─────────────────────────────────────────────────────────

    def log_prior(self, theta: np.ndarray) -> float:
        """log N(θ | μ₀, C₀) up to an additive θ-independent constant.

        Returns -½ (θ − μ₀)ᵀ C₀⁻¹ (θ − μ₀).  The normalisation constant
        is dropped because it does not enter the posterior gradient.
        """
        d = np.asarray(theta, dtype=float).ravel() - self.mean
        return float(-0.5 * d @ self.cov_inv @ d)

    @property
    def n_params(self) -> int:
        return int(self.mean.size)

    # ── default factory ─────────────────────────────────────────────────────

    @classmethod
    def default_prior(cls, n_coeffs: int) -> "PriorSpec":
        """Physically-reasonable default for SplineProfile with n_coeffs.

        Mean scales linearly from 1.5e6 (core) down to 0.3e6 (edge),
        matching the demo SplineProfile θ.  Diagonal C₀ with
        σ_k = 0.20 · μ_k.  Bounds: [0, 4 · μ_k] — generous upper bound
        so rejection rate stays well under 1%.
        """
        if n_coeffs < 2:
            raise ValueError("n_coeffs must be ≥ 2.")
        mean = np.linspace(1.5e6, 0.3e6, int(n_coeffs))
        std  = 0.20 * mean
        cov  = np.diag(std ** 2)
        cov_inv = np.diag(1.0 / std ** 2)
        low  = np.zeros(int(n_coeffs))                  # non-negativity
        high = 4.0 * mean                                # ~15σ above mean
        return cls(mean=mean, cov=cov, cov_inv=cov_inv, bounds=(low, high))


# ── Dataset generator ────────────────────────────────────────────────────────

class SyntheticDatasetGenerator:
    """Generate (θ, y_pred) pairs by solving GS for prior-drawn θ.

    Constructor wires its own FixedBoundaryGSSolver.  ``profile`` is
    mutated in-place via ``set_parameter_vector`` — DO NOT supply a
    profile shared with another solver instance, or its θ will drift
    between calls.

    Parameters
    ----------
    grid           : RectangularGrid (mask attached)
    boundary       : the PlasmaBoundary used to attach the mask (kept for
                     metadata / future filtering; not used by solve)
    profile        : SplineProfile (or compatible) — mutable parameter vector
    solver_cfg     : SolverConfig
    diagnostic_op  : DiagnosticOperator built on the same grid
    prior          : PriorSpec
    dataset_cfg    : DatasetConfig (read for chunk_size / output_dir defaults
                     in v2; not used by the v1 sequential loop)
    """

    def __init__(
        self,
        grid:          RectangularGrid,
        boundary:      "PlasmaBoundary",
        profile:       SplineProfile,
        solver_cfg:    SolverConfig,
        diagnostic_op: "DiagnosticOperator",
        prior:         PriorSpec,
        dataset_cfg:   DatasetConfig,
    ) -> None:
        self.grid          = grid
        self.boundary      = boundary
        self.profile       = profile
        self.solver_cfg    = solver_cfg
        self.diagnostic_op = diagnostic_op
        self.prior         = prior
        self.dataset_cfg   = dataset_cfg

        if prior.n_params != profile.n_params:
            raise ValueError(
                f"Prior dimension ({prior.n_params}) does not match "
                f"profile.n_params ({profile.n_params})."
            )

        self.solver = FixedBoundaryGSSolver(grid, profile, solver_cfg)

    # ── main loop ───────────────────────────────────────────────────────────

    def generate(
        self,
        n_samples:       int,
        seed:            int,
        output_path:     Optional[str] = None,
        store_psi_grid:  bool = False,
        verbose:         bool = True,
    ) -> dict:
        n_samples = int(n_samples)
        rng       = np.random.default_rng(int(seed))
        thetas    = self.prior.sample_batch(n_samples, rng)

        n_params  = self.prior.n_params
        n_obs     = self.diagnostic_op.n_obs
        nr, nz    = self.grid.shape

        theta_out  = []
        y_out      = []
        psi_out    = [] if store_psi_grid else None
        converged_mask = np.zeros(n_samples, dtype=bool)
        prev_psi   = None

        n_converged = 0
        for k in range(n_samples):
            theta = thetas[k]
            self.profile.set_parameter_vector(theta)

            try:
                result = self.solver.solve(psi_init=prev_psi)
            except Exception:
                # Solver blow-up — treat like non-convergence, reset warm-start
                result    = None
                prev_psi  = None

            if (result is not None) and result.converged:
                y = self.diagnostic_op.observe(result)
                if not np.all(np.isfinite(y)):
                    # observe gave NaN/Inf somewhere — discard this sample
                    prev_psi = None
                else:
                    theta_out.append(theta)
                    y_out.append(y)
                    if psi_out is not None:
                        psi_out.append(result.psi.copy())
                    converged_mask[k] = True
                    n_converged += 1
                    prev_psi = result.psi
            else:
                prev_psi = None

            if verbose and ((k + 1) % 100 == 0 or k + 1 == n_samples):
                rate = 100.0 * n_converged / (k + 1)
                print(f"  Sample {k + 1}/{n_samples} | "
                      f"converged: {n_converged} | rate: {rate:.1f}%")

        n_valid = len(theta_out)
        theta_arr = (np.stack(theta_out, axis=0) if n_valid
                     else np.empty((0, n_params), dtype=float))
        y_arr     = (np.stack(y_out, axis=0) if n_valid
                     else np.empty((0, n_obs), dtype=float))
        psi_arr   = None
        if psi_out is not None:
            psi_arr = (np.stack(psi_out, axis=0) if n_valid
                       else np.empty((0, nr, nz), dtype=float))

        out = {
            "theta":          theta_arr,
            "y_pred":         y_arr,
            "converged_mask": converged_mask,
            "psi_grid":       psi_arr,
            "metadata": {
                "n_samples":        n_samples,
                "n_valid":          n_valid,
                "seed":             int(seed),
                "convergence_rate": (n_valid / n_samples) if n_samples else 0.0,
                "n_obs":            int(n_obs),
                "n_params":         int(n_params),
            },
        }

        if output_path is not None:
            self._save_npz(output_path, out)

        return out

    # ── persistence ─────────────────────────────────────────────────────────

    @staticmethod
    def _save_npz(path: str, result: dict) -> None:
        """Save the non-None array fields to .npz (no metadata dict)."""
        payload = {
            k: v for k, v in result.items()
            if k != "metadata" and v is not None
        }
        np.savez_compressed(path, **payload)
