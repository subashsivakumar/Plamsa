"""
profiles.py — Current profile models for the GS solver.

All models expose j_φ(ψ̄) where ψ̄ ∈ [0,1] is normalized poloidal flux
(0 = magnetic axis, 1 = last closed flux surface).

Version-1 scope: direct j_φ(ψ̄) parameterization only.
p'(ψ) + FF'(ψ) split is deferred to version 2.

Constraints enforced by all models (per design decisions):
  - j_φ(ψ̄) ≥ 0  everywhere
  - j_φ(1)  = 0  (zero current at the LCFS)
  - I_p is a DERIVED quantity — not a normalization target in v1

Classes
-------
ProfileModel       abstract base
ConstantProfile    j_φ = j₀ (uniform, for testing / first-pass demos)
PolynomialProfile  j_φ(ψ̄) = (1 - ψ̄) · Σ cₖ ψ̄^k  (Phase 2 / 3)
SplineProfile      j_φ(ψ̄) via B-spline with constrained coefficients (Phase 4)
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.interpolate import BSpline


class ProfileModel(ABC):
    """Abstract base for current density profiles j_φ(ψ̄)."""

    @abstractmethod
    def jphi(self, psinorm: np.ndarray) -> np.ndarray:
        """Evaluate j_φ(ψ̄) [A m⁻²].

        Parameters
        ----------
        psinorm : array-like
            Normalised poloidal flux values in [0, 1].
            0 = magnetic axis, 1 = LCFS boundary.

        Returns
        -------
        ndarray, same shape as psinorm.
        """
        ...

    @property
    @abstractmethod
    def parameter_vector(self) -> np.ndarray:
        """Current parameter vector θ (1-D ndarray)."""
        ...

    @abstractmethod
    def set_parameter_vector(self, theta: np.ndarray) -> None:
        """Update profile from a new parameter vector."""
        ...

    @property
    def n_params(self) -> int:
        """Dimension of the parameter vector."""
        return len(self.parameter_vector)


class ConstantProfile(ProfileModel):
    """Uniform current density j_φ(ψ̄) = j₀ everywhere.

    Note: this does NOT satisfy j_φ(1) = 0 and is NOT physically realistic.
    It is useful only for:
      - initial solver testing (source independent of ψ → linear system)
      - verifying that the Picard loop and convergence logic work
      - a fast first-pass demo

    For thesis experiments use PolynomialProfile or SplineProfile (Phase 4).
    """

    def __init__(self, j0: float = 1.0e6) -> None:
        """
        Parameters
        ----------
        j0 : float
            Current density amplitude [A m⁻²].  Default 10⁶ A/m².
        """
        self.j0 = float(j0)

    def jphi(self, psinorm: np.ndarray) -> np.ndarray:
        psinorm = np.asarray(psinorm, dtype=float)
        return np.full_like(psinorm, self.j0)

    @property
    def parameter_vector(self) -> np.ndarray:
        return np.array([self.j0])

    def set_parameter_vector(self, theta: np.ndarray) -> None:
        self.j0 = float(theta[0])

    def __repr__(self) -> str:
        return f"ConstantProfile(j0={self.j0:.3e} A/m²)"


class PolynomialProfile(ProfileModel):
    """Polynomial current profile:

        j_φ(ψ̄) = (1 − ψ̄) · Σ_{k=0}^{K-1} cₖ · ψ̄^k

    Design
    ------
    - The (1 − ψ̄) factor guarantees j_φ(1) = 0 (hard boundary constraint).
    - Non-negativity is enforced by clipping to ≥ 0.
    - Coefficients cₖ should be non-negative for monotonically decreasing
      profiles (physically motivated), but are not constrained here.
    - B-spline profiles with explicit non-negativity come in Phase 4.

    Parameters
    ----------
    coeffs : array-like, shape (K,)
        Polynomial coefficients c₀, c₁, …, c_{K-1} in ascending order,
        i.e. c₀ is the constant term.
    """

    def __init__(self, coeffs: np.ndarray) -> None:
        self.coeffs = np.asarray(coeffs, dtype=float)
        assert len(self.coeffs) >= 1, "Need at least one coefficient."

    def jphi(self, psinorm: np.ndarray) -> np.ndarray:
        psinorm = np.asarray(psinorm, dtype=float)
        # Evaluate Σ cₖ · ψ̄^k  (ascending-order coefficients)
        val = np.polynomial.polynomial.polyval(psinorm, self.coeffs)
        # Enforce j_φ(1) = 0
        val = val * (1.0 - psinorm)
        # Enforce non-negativity
        return np.maximum(val, 0.0)

    @property
    def parameter_vector(self) -> np.ndarray:
        return self.coeffs.copy()

    def set_parameter_vector(self, theta: np.ndarray) -> None:
        self.coeffs = np.asarray(theta, dtype=float)

    def __repr__(self) -> str:
        return f"PolynomialProfile(coeffs={self.coeffs})"


def _make_clamped_knots(n_basis: int, degree: int) -> np.ndarray:
    """Build a clamped (open) uniform knot vector on [0, 1].

    A clamped B-spline of degree `degree` with `n_basis` basis functions has
    knot vector length n_basis + degree + 1, with the first and last
    (degree + 1) knots pinned to the endpoints 0 and 1 respectively.

    Parameters
    ----------
    n_basis : int
        Number of basis functions.
    degree : int
        Polynomial degree of the B-spline (e.g. 3 for cubic).

    Returns
    -------
    ndarray, shape (n_basis + degree + 1,)
    """
    n_internal = n_basis - degree - 1
    if n_internal < 0:
        raise ValueError(
            f"Need n_basis >= degree + 1 for a valid B-spline "
            f"(got n_basis={n_basis}, degree={degree})."
        )
    internal = np.linspace(0, 1, n_internal + 2)[1:-1]  # exclude endpoints
    knots = np.concatenate([
        np.zeros(degree + 1),
        internal,
        np.ones(degree + 1),
    ])
    return knots


class SplineProfile(ProfileModel):
    """B-spline current profile j_φ(ψ̄) for Bayesian inversion.

    Parameterization
    ----------------
    The profile is a linear combination of B-spline basis functions:

        j_φ(ψ̄) = Σ_{i=0}^{K-1} c_i · B_i(ψ̄)

    where B_i are non-negative B-spline basis functions on [0, 1] with a
    clamped (open) uniform knot vector, and K = n_coeffs is the number of
    free parameters (the θ vector for Bayesian inversion).

    Constraints
    -----------
    j_φ(1) = 0 :
        Enforced by construction. For a clamped B-spline, B_{n-1}(1) = 1
        and all other basis functions vanish at 1. We add an extra basis
        function beyond the free coefficients and fix its coefficient to 0.
        This means n_basis = n_coeffs + 1, with the last coefficient
        always zero.

    j_φ(ψ̄) ≥ 0 :
        If enforce_positivity is True, coefficients are clipped to ≥ 0
        before evaluation. Since B-spline basis functions are non-negative,
        non-negative coefficients guarantee a non-negative profile.

    Parameters
    ----------
    coeffs : array-like, shape (n_coeffs,)
        Free B-spline coefficients. These are the inversion parameters θ.
    n_coeffs : int, default 5
        Number of free coefficients. Total basis functions = n_coeffs + 1
        (last one fixed to 0 for the boundary constraint).
    degree : int, default 3
        B-spline polynomial degree. Default 3 = cubic.
    enforce_positivity : bool, default True
        Clip coefficients to ≥ 0 before evaluation.
    """

    def __init__(
        self,
        coeffs: np.ndarray,
        n_coeffs: int = 5,
        degree: int = 3,
        enforce_positivity: bool = True,
    ) -> None:
        self._degree = degree
        self._n_coeffs = n_coeffs
        self._enforce_positivity = enforce_positivity

        coeffs = np.asarray(coeffs, dtype=float)
        if coeffs.shape != (n_coeffs,):
            raise ValueError(
                f"Expected {n_coeffs} coefficients, got {coeffs.shape}."
            )
        self._coeffs = coeffs

        # n_basis = n_coeffs + 1 (last coeff fixed to 0 for j_phi(1)=0)
        self._n_basis = n_coeffs + 1
        self._knots = _make_clamped_knots(self._n_basis, degree)
        self._build_spline()

    def _build_spline(self) -> None:
        """(Re)construct the scipy BSpline object from current coefficients."""
        c = self._coeffs.copy()
        if self._enforce_positivity:
            c = np.maximum(c, 0.0)
        # Append zero coefficient for the last basis function → j_phi(1) = 0
        full_coeffs = np.append(c, 0.0)
        self._spline = BSpline(self._knots, full_coeffs, self._degree,
                               extrapolate=False)

    def jphi(self, psinorm: np.ndarray) -> np.ndarray:
        """Evaluate j_φ(ψ̄) [A m⁻²].

        Parameters
        ----------
        psinorm : array-like
            Normalised flux values in [0, 1].

        Returns
        -------
        ndarray, same shape as psinorm. Non-negative by construction
        (when enforce_positivity is True and coefficients are non-negative).
        """
        psinorm = np.asarray(psinorm, dtype=float)
        # Clamp to [0, 1] to handle floating-point overshoot
        psinorm_clamped = np.clip(psinorm, 0.0, 1.0)
        val = self._spline(psinorm_clamped)
        # Belt-and-suspenders: clip any tiny numerical negatives
        return np.maximum(val, 0.0)

    @property
    def parameter_vector(self) -> np.ndarray:
        """Current free coefficients θ (1-D ndarray of length n_coeffs)."""
        return self._coeffs.copy()

    def set_parameter_vector(self, theta: np.ndarray) -> None:
        """Update profile from a new θ vector and rebuild the spline."""
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (self._n_coeffs,):
            raise ValueError(
                f"Expected {self._n_coeffs} coefficients, got {theta.shape}."
            )
        self._coeffs = theta.copy()
        self._build_spline()

    @property
    def n_coeffs(self) -> int:
        """Number of free coefficients."""
        return self._n_coeffs

    @property
    def degree(self) -> int:
        """B-spline polynomial degree."""
        return self._degree

    @property
    def knots(self) -> np.ndarray:
        """Full knot vector (read-only copy)."""
        return self._knots.copy()

    def __repr__(self) -> str:
        return (
            f"SplineProfile(n_coeffs={self._n_coeffs}, degree={self._degree}, "
            f"coeffs={self._coeffs})"
        )
