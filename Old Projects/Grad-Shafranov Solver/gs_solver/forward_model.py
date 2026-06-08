"""
forward_model.py — End-to-end forward operator G(θ) → y for Bayesian inversion.

Composes the GS solver, post-processing, and the diagnostic observation map
into the single callable interface that:
  (a) the surrogate (Phase 9 sparse PCE / small MLP) learns,
  (b) the Bayesian inversion (Phase 10 NUTS via BlackJAX) calls *through*
      that surrogate, and
  (c) provides the ground-truth finite-difference Jacobian against which the
      surrogate's autodiff Jacobian is validated (decision-rule criterion in
      ``Project Outline/Surrogate Strategy``).

Stateless per call
------------------
``solver.solve()`` is invoked with ``psi_init=None`` in ``__call__`` and
within every finite-difference perturbation.  Warm-starting would couple
G(θ) to the *previous* θ, contaminating the Fisher matrix and breaking
reproducibility of identifiability analysis.  The dataset generator
(Phase 7) does warm-start because its samples are i.i.d. from the prior
and convergence-rate matters; ForwardModel is the analytic interface, not
a bulk generator.

Numerics
--------
- NumPy/SciPy throughout.  No JAX.  The Picard solver is not differentiable,
  so the Jacobian is a central-difference approximation (cost: 2·n_params
  forward solves per call).  Phase 9's surrogate replaces this with cheap
  autodiff; the FD Jacobian here is the validation reference.

- Step size convention.  ``eps`` is the *relative* perturbation; the actual
  step along coordinate j is ``h_j = eps · max(|θ_j|, 1)``.  This is
  necessary because SplineProfile coefficients are O(10⁶) while the Picard
  tolerance is O(10⁻⁶) — an absolute ``eps = 1e-5`` would put the FD signal
  six orders of magnitude below solver noise.  The ``max(·, 1)`` floor
  preserves a sensible step when θ_j ≈ 0.  Matches the
  ``scipy.optimize.approx_fprime`` scaling convention.

- Fisher information.  ``I(θ) = Jᵀ Σ⁻¹ J``.  EXACT for Gaussian observation
  noise (not an approximation in θ).  Frequently rank-deficient — that
  singularity *is* the thesis's central identifiability finding.
  **Never invert I(θ).**

- Posterior Hessian.  ``H = I(θ) + C₀⁻¹`` (Gauss–Newton approximation).

    Distinction the thesis must state clearly:

      I(θ)     = Jᵀ Σ⁻¹ J                  — expected Fisher information.
                                              Identifiability tool.
                                              May be singular.
      H_GN(θ)  = I(θ) + C₀⁻¹                — Gauss–Newton posterior Hessian
                                              (this method).  Always SPD with
                                              a proper Gaussian prior.
      H(θ)     = −∇²_θ log p(θ | y)         — EXACT posterior Hessian.
                                              Includes the second-order residual
                                              term −(y − G(θ))ᵀ Σ⁻¹ ∇²_θ G(θ),
                                              which vanishes only when G is
                                              linear in θ or evaluated at the
                                              true MAP.  Phase 10 computes this
                                              via ``jax.hessian(-log_posterior)``
                                              through the surrogate.

NaN propagation
---------------
G(θ) returns ``np.full(n_obs, nan)`` on non-convergence or any internal
exception — *never raises*.  Jacobian columns whose ± perturbation does
not converge are NaN-filled.  fisher_information returns an all-NaN matrix
if any J column is NaN.  posterior_hessian propagates NaN by ordinary
addition.  Callers (PCE training, MAP optimiser, NUTS) check for NaN.
Input-shape errors *do* raise — they are user errors, not numerical failures.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .solver import FixedBoundaryGSSolver

if TYPE_CHECKING:
    from .profiles import SplineProfile
    from .diagnostics import DiagnosticOperator, NoiseModel


class ForwardModel:
    """End-to-end forward map G(θ) → y ∈ ℝᵐ.

    Parameters
    ----------
    solver : FixedBoundaryGSSolver
        Pre-built solver. Must use the same ``profile`` and ``grid``
        instances as the other arguments.
    profile : SplineProfile
        The mutable parameter vector.  Must be the SAME instance held by
        ``solver`` — otherwise ``set_parameter_vector(theta)`` mutates an
        object the solver never sees and ``solver.solve()`` runs with stale
        parameters.  Constructor enforces this.
    diagnostic_op : DiagnosticOperator
        Observation operator. Must share the solver's grid.
    """

    def __init__(
        self,
        solver:        FixedBoundaryGSSolver,
        profile:       "SplineProfile",
        diagnostic_op: "DiagnosticOperator",
    ) -> None:
        if solver.profile is not profile:
            raise ValueError(
                "solver.profile and the supplied profile must be the SAME "
                "instance — otherwise set_parameter_vector(theta) does not "
                "propagate into the solver. Construct the solver with the "
                "same profile object you pass to ForwardModel."
            )
        if solver.grid is not diagnostic_op.grid:
            raise ValueError(
                "solver.grid and diagnostic_op.grid must be the SAME instance "
                "— otherwise the observation operator interpolates over a "
                "different field than the solver computed."
            )

        self.solver        = solver
        self.profile       = profile
        self.diagnostic_op = diagnostic_op

    # ── G(θ) → y ────────────────────────────────────────────────────────────

    def __call__(self, theta: np.ndarray) -> np.ndarray:
        """Evaluate G(θ).

        Returns
        -------
        y : ndarray, shape (n_obs,)
            Clean (noiseless) observation vector at θ.  NaN-filled if the
            solver does not converge, the observation contains NaN, or
            anything in the pipeline raises.
        """
        theta = np.asarray(theta, dtype=float).ravel()
        if theta.shape != (self.n_params,):
            raise ValueError(
                f"theta has shape {theta.shape}, expected ({self.n_params},)."
            )

        try:
            self.profile.set_parameter_vector(theta)
            result = self.solver.solve(psi_init=None)         # no warm-start
            if result.converged:
                y = np.asarray(self.diagnostic_op.observe(result), dtype=float)
                if np.all(np.isfinite(y)):
                    return y
        except Exception:
            pass

        return np.full(self.n_obs, np.nan, dtype=float)

    # ── Jacobian (central finite differences) ───────────────────────────────

    def jacobian(self, theta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """Central finite-difference Jacobian J ∈ ℝ^(m×p).

            J[i, j] = (G_i(θ + h_j e_j) − G_i(θ − h_j e_j)) / (2 h_j)
            h_j     = eps · max(|θ_j|, 1)            (relative scaling)

        Cost: 2 · n_params forward solves, no warm-start between perturbations.

        Any column whose ± perturbation returns NaN is NaN-filled.  After
        return, the profile is restored to the input ``theta``.
        """
        theta = np.asarray(theta, dtype=float).ravel()
        if theta.shape != (self.n_params,):
            raise ValueError(
                f"theta has shape {theta.shape}, expected ({self.n_params},)."
            )

        m, p = self.n_obs, self.n_params
        J    = np.empty((m, p), dtype=float)

        for j in range(p):
            h          = eps * max(abs(theta[j]), 1.0)
            theta_plus = theta.copy(); theta_plus [j] += h
            theta_minus = theta.copy(); theta_minus[j] -= h

            y_plus  = self.__call__(theta_plus)
            y_minus = self.__call__(theta_minus)

            if not (np.all(np.isfinite(y_plus)) and np.all(np.isfinite(y_minus))):
                J[:, j] = np.nan
            else:
                J[:, j] = (y_plus - y_minus) / (2.0 * h)

        # Hygiene: leave the profile in the user-supplied state, not at the
        # last perturbed θ.  Stateless per call by contract; this enforces it.
        self.profile.set_parameter_vector(theta)

        return J

    # ── Fisher information I(θ) = Jᵀ Σ⁻¹ J ──────────────────────────────────

    def fisher_information(
        self,
        theta:       np.ndarray,
        noise_model: "NoiseModel",
        eps:         float = 1e-5,
    ) -> np.ndarray:
        """Expected Fisher information matrix I(θ) ∈ ℝ^(p×p).

            I(θ) = Jᵀ Σ⁻¹ J,    Σ = diag(σ²) from the NoiseModel.

        EXACT for Gaussian observation noise — not an approximation in θ.
        May be rank-deficient; that singularity is the thesis's identifiability
        finding.  **Never invert I(θ).**  For posterior covariance use
        ``posterior_hessian`` and invert that.

        Returns an all-NaN (p, p) matrix if any Jacobian column is NaN.
        """
        J = self.jacobian(theta, eps=eps)
        p = self.n_params

        if np.any(np.isnan(J)):
            return np.full((p, p), np.nan)

        sigma_sq = np.asarray(noise_model.covariance_diagonal, dtype=float)
        if sigma_sq.shape != (self.n_obs,):
            raise ValueError(
                f"noise_model has {sigma_sq.size} entries, expected {self.n_obs}."
            )
        # J.T @ (J / σ²) — equivalent to (J/σ).T @ (J/σ) but one fewer divide
        return J.T @ (J / sigma_sq[:, None])

    # ── Posterior Hessian H = I + C₀⁻¹ (Gauss–Newton) ───────────────────────

    def posterior_hessian(
        self,
        theta:           np.ndarray,
        noise_model:     "NoiseModel",
        prior_precision: np.ndarray,
        eps:             float = 1e-5,
    ) -> np.ndarray:
        """Gauss–Newton posterior Hessian H_GN = I(θ) + C₀⁻¹ ∈ ℝ^(p×p).

        ``prior_precision`` is the prior precision matrix C₀⁻¹
        (``PriorSpec.cov_inv``).  With a proper Gaussian prior, H_GN is always
        SPD even when I(θ) alone is singular — ``np.linalg.inv(H_GN)`` is the
        Gauss–Newton Laplace covariance estimate.

        This is the *Gauss–Newton* approximation.  The EXACT posterior
        Hessian also contains a second-order residual term
        −(y − G(θ))ᵀ Σ⁻¹ ∇²_θ G(θ) that vanishes only when G is linear in θ
        or at the exact MAP.  Phase 10 computes the exact Hessian via
        ``jax.hessian(-log_posterior)`` through the surrogate.  The thesis
        distinguishes the three quantities — see the module docstring.

        Returns an all-NaN matrix if the Fisher matrix is NaN
        (NaN + finite = NaN, by IEEE).
        """
        I  = self.fisher_information(theta, noise_model, eps=eps)
        C0_inv = np.asarray(prior_precision, dtype=float)
        p = self.n_params
        if C0_inv.shape != (p, p):
            raise ValueError(
                f"prior_precision has shape {C0_inv.shape}, expected ({p}, {p})."
            )
        return I + C0_inv

    # ── Shape properties ───────────────────────────────────────────────────

    @property
    def n_params(self) -> int:
        return int(self.profile.n_params)

    @property
    def n_obs(self) -> int:
        return int(self.diagnostic_op.n_obs)

    def __repr__(self) -> str:
        return (
            f"ForwardModel(n_params={self.n_params}, n_obs={self.n_obs}, "
            f"grid={self.solver.grid.shape})"
        )
