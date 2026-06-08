"""profile_kshape.py — K-component Legendre shape profile for FreeGS.

Replaces FreeGS's ``ConstrainPaxisIp`` shape function
``(1 - ψ_N^α_m)^α_n`` with a K-dimensional Legendre expansion that
vanishes at the plasma boundary:

    jshape(ψ_N) = (1 - ψ_N) · Σ_{k=0..K-1} c_k · P_k(2 ψ_N − 1)

where P_k is the k-th Legendre polynomial on [−1, 1].  The (1 − ψ_N)
factor enforces j_tor → 0 at the boundary (ψ_N = 1) for any choice of
``c``.  paxis and Ip remain hard constraints, exactly as in
``ConstrainPaxisIp`` — the K coefficients parameterize only the
*shape*, leaving the global scalars stiff.

This is the free-boundary analogue of the K-spline profile used in the
fixed-boundary Phase 11 rank-saturation study: as K grows, the Fisher
matrix I(θ) eventually stops gaining new identifiable directions
(``rank(I) → r``), exposing the parameterization-independent count of
profile-shape degrees of freedom recoverable from external magnetics.

Reference coefficient projection
--------------------------------
The default ``ref_coefs(K)`` returns the projection of
``(1 − ψ_N)^1 · (1 − ψ_N^1)^2 / (1 − ψ_N)  ≡  (1 − ψ_N)`` onto the
Legendre basis on [0, 1], which makes ``KShapeProfile`` with default
coefs produce *exactly* the same j_tor as
``ConstrainPaxisIp(alpha_m=1, alpha_n=2)`` (the project-wide reference
profile).  Confirmed numerically in tests/test_profile_kshape.py.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad, romb
from scipy.special import eval_legendre

from freegs import critical, jtor
from freegs.gradshafranov import mu0


# ── Legendre basis on [0, 1] with boundary-zero factor ────────────────────

def _phi_k(pn: np.ndarray, k: int) -> np.ndarray:
    """k-th basis function: (1 − ψ_N) · P_k(2 ψ_N − 1).

    Vanishes at ψ_N = 1 for any k.  Orthonormal in the unweighted L²
    inner product on [0, 1] up to the (1 − ψ_N) factor; orthogonal to
    each other in the (1 − ψ_N)⁻¹-weighted inner product.
    """
    u = 2.0 * np.clip(pn, 0.0, 1.0) - 1.0
    return (1.0 - np.clip(pn, 0.0, 1.0)) * eval_legendre(k, u)


def jshape_eval(pn: np.ndarray, coefs: np.ndarray) -> np.ndarray:
    """Evaluate jshape(ψ_N) = Σ c_k φ_k(ψ_N).

    Parameters
    ----------
    pn : array_like
        Normalized poloidal flux ψ_N in [0, 1].
    coefs : (K,) array_like
        Legendre coefficients.
    """
    pn = np.asarray(pn, dtype=float)
    coefs = np.asarray(coefs, dtype=float).ravel()
    K = coefs.size
    u = 2.0 * np.clip(pn, 0.0, 1.0) - 1.0
    one_minus = 1.0 - np.clip(pn, 0.0, 1.0)
    out = np.zeros_like(pn, dtype=float)
    for k in range(K):
        out += coefs[k] * eval_legendre(k, u)
    out *= one_minus
    return out


def ref_coefs(K: int) -> np.ndarray:
    """Reference Legendre coefs reproducing ``ConstrainPaxisIp(α_m=1,α_n=2)``.

    With α_m=1, α_n=2 the FreeGS reference shape is (1 − ψ_N)^2.  In
    our basis, jshape(ψ_N) = (1 − ψ_N) · g(ψ_N) where
    g(ψ_N) = Σ c_k P_k(2ψ_N − 1).  Matching g(ψ_N) = (1 − ψ_N):

        c_0 = 1/2,  c_1 = −1/2,  c_{k≥2} = 0.

    (Verify: P_0(u) = 1, P_1(u) = u = 2ψ_N − 1; therefore
    c_0 P_0 + c_1 P_1 = 1/2 − (1/2)(2ψ_N − 1) = 1 − ψ_N. ✓)
    """
    if K < 2:
        raise ValueError(f"K must be ≥ 2 to match reference profile, got K={K}.")
    c = np.zeros(K, dtype=float)
    c[0] = 0.5
    c[1] = -0.5
    return c


# ── KShapeProfile ────────────────────────────────────────────────────────

class KShapeProfile(jtor.Profile):
    """Free-boundary GS profile with K-component Legendre shape.

    Same paxis / Ip constraint mechanism as ``ConstrainPaxisIp`` (the
    L, Beta_0 scalars are solved from the two integral constraints),
    but the shape function ``(1 − ψ_N^α_m)^α_n`` is replaced by the
    Legendre expansion above.
    """

    def __init__(
        self,
        eq,
        paxis:    float,
        Ip:       float,
        fvac:     float,
        coefs:    np.ndarray,
        Raxis:    float = 1.0,
    ):
        self.eq    = eq
        self.paxis = float(paxis)
        self.Ip    = float(Ip)
        self._fvac = float(fvac)
        self.Raxis = float(Raxis)
        self.coefs = np.asarray(coefs, dtype=float).ravel().copy()
        if self.coefs.size < 2:
            raise ValueError("coefs must have length ≥ 2.")

    # ── Jtor: copied from ConstrainPaxisIp with custom jtorshape ──────

    def Jtor(self, R, Z, psi, psi_bndry=None):
        self.eq._updateBoundaryPsi(psi)
        psi_bndry = self.eq.psi_bndry

        opt, xpt = critical.find_critical(R, Z, psi)
        if not opt:
            raise ValueError("No O-points found!")
        psi_axis = opt[0][2]

        if psi_bndry is not None:
            mask = critical.core_mask(R, Z, psi, opt, xpt, psi_bndry)
        elif xpt:
            psi_bndry = xpt[0][2]
            mask = critical.core_mask(R, Z, psi, opt, xpt)
        else:
            psi_bndry = psi[0, 0]
            mask = None

        dR = R[1, 0] - R[0, 0]
        dZ = Z[0, 1] - Z[0, 0]

        psi_norm = (psi - psi_axis) / (psi_bndry - psi_axis)

        jtorshape = jshape_eval(psi_norm, self.coefs)
        # jshape can go negative at large K with poorly-chosen coefs —
        # clip to ≥0 in the core (negative j_tor is unphysical for our
        # H-mode-like reference; for the CR study this matches the
        # Phase 11 convention of "positive j_φ peak").
        jtorshape = np.maximum(jtorshape, 0.0)

        if mask is not None:
            jtorshape *= mask

        # Integral of shape over normalized ψ for paxis constraint
        shapeintegral, _ = quad(
            lambda x: jshape_eval(np.array([x]), self.coefs)[0],
            0.0, 1.0,
        )
        shapeintegral *= (psi_bndry - psi_axis)

        # Current-density integrals for Ip constraint
        IR  = romb(romb(jtorshape * R / self.Raxis)) * dR * dZ
        I_R = romb(romb(jtorshape * self.Raxis / R)) * dR * dZ

        LBeta0 = -self.paxis * self.Raxis / shapeintegral
        L      = self.Ip / I_R - LBeta0 * (IR / I_R - 1)
        Beta0  = LBeta0 / L

        Jtor = (
            L
            * (Beta0 * R / self.Raxis + (1 - Beta0) * self.Raxis / R)
            * jtorshape
        )

        self.L = L
        self.Beta0 = Beta0
        self.psi_bndry = psi_bndry
        self.psi_axis = psi_axis

        return Jtor

    def pprime(self, pn):
        shape = jshape_eval(pn, self.coefs)
        shape = np.maximum(shape, 0.0)
        return self.L * self.Beta0 / self.Raxis * shape

    def ffprime(self, pn):
        shape = jshape_eval(pn, self.coefs)
        shape = np.maximum(shape, 0.0)
        return mu0 * self.L * (1 - self.Beta0) * self.Raxis * shape

    def fvac(self):
        return self._fvac


__all__ = ["KShapeProfile", "jshape_eval", "ref_coefs", "_phi_k"]
