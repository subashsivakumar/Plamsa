"""forward.py — θ → y forward map for free-boundary GS reconstruction.

Composes solver + sensors into a callable observation model:

    fm = ForwardMap(device_context, sensor_layout)
    y  = fm(theta)               # observation vector, shape (m,)
    J  = fm.jacobian(theta)      # FD Jacobian, shape (m, 4)

Theta convention: ``Theta(paxis, Ip, alpha_m, alpha_n)`` — the four
physical parameters of FreeGS's ``ConstrainPaxisIp`` profile.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from freegs.equilibrium import Equilibrium

from .sensors import SensorLayout
from .solver  import DeviceContext, Theta, solve_equilibrium


def _interp_field_at(R: np.ndarray, Z: np.ndarray,
                     R_pts: np.ndarray, Z_pts: np.ndarray,
                     F: np.ndarray) -> np.ndarray:
    """Bilinear interpolate a field F on the regular (R, Z) grid
    at the sensor positions (R_pts, Z_pts).  F shape (nx, ny)."""
    R_1d = R[:, 0]; Z_1d = Z[0, :]
    nx, ny = F.shape
    dR = R_1d[1] - R_1d[0]
    dZ = Z_1d[1] - Z_1d[0]
    # Lower-left index per sensor
    i0 = np.clip(np.searchsorted(R_1d, R_pts) - 1, 0, nx - 2)
    j0 = np.clip(np.searchsorted(Z_1d, Z_pts) - 1, 0, ny - 2)
    a = (R_pts - R_1d[i0]) / dR
    b = (Z_pts - Z_1d[j0]) / dZ
    f00 = F[i0,     j0]
    f10 = F[i0 + 1, j0]
    f01 = F[i0,     j0 + 1]
    f11 = F[i0 + 1, j0 + 1]
    return ((1 - a) * (1 - b) * f00
            +      a  * (1 - b) * f10
            + (1 - a) *      b  * f01
            +      a  *      b  * f11)


def observe(eq: Equilibrium, layout: SensorLayout) -> np.ndarray:
    """Read each sensor's value from the equilibrium.

    Returns a (m,) vector with B_R, B_Z, or ψ at each sensor
    position, depending on ``layout.types[i]``.
    """
    R = np.asarray(eq.R, dtype=float)
    Z = np.asarray(eq.Z, dtype=float)
    psi = np.asarray(eq.psi(), dtype=float)

    # Poloidal field components on the grid: B_R = -(1/R) dψ/dZ,
    # B_Z = +(1/R) dψ/dR.  Compute via central differences.
    dpsi_dR = np.gradient(psi, R[:, 0], axis=0)
    dpsi_dZ = np.gradient(psi, Z[0, :], axis=1)
    BR_grid = -(1.0 / R) * dpsi_dZ
    BZ_grid = +(1.0 / R) * dpsi_dR

    types = np.asarray(layout.types)
    is_BR  = (types == "BR")
    is_BZ  = (types == "BZ")
    is_flx = (types == "flux")

    y = np.empty(layout.m, dtype=float)
    Rp = layout.R; Zp = layout.Z
    if is_BR.any():
        y[is_BR]  = _interp_field_at(R, Z, Rp[is_BR],  Zp[is_BR],  BR_grid)
    if is_BZ.any():
        y[is_BZ]  = _interp_field_at(R, Z, Rp[is_BZ],  Zp[is_BZ],  BZ_grid)
    if is_flx.any():
        y[is_flx] = _interp_field_at(R, Z, Rp[is_flx], Zp[is_flx], psi)
    return y


class ForwardMap:
    """θ → y observation model for a device + sensor layout.

    Parameters
    ----------
    ctx : DeviceContext
        The device with coil currents set by shape control.
    layout : SensorLayout
        Sensor positions (typically on the device's wall).
    rtol, maxits : optional
        Per-call solver tolerance / iteration cap; defaults to the
        DeviceContext settings.

    NaN convention
    --------------
    Returns ``np.full(m, nan)`` if the GS solve fails (no O-point,
    Picard divergence, etc.).  Jacobian columns whose ± perturbation
    fails are NaN-filled.  Never raises on solver failure — callers
    check with ``np.isfinite``.
    """

    def __init__(
        self,
        ctx:    DeviceContext,
        layout: SensorLayout,
        rtol:   Optional[float] = None,
        maxits: Optional[int]   = None,
    ):
        self.ctx    = ctx
        self.layout = layout
        self.rtol   = rtol
        self.maxits = maxits

    # ── G(θ) → y ──────────────────────────────────────────────────────

    def __call__(self, theta: Theta | np.ndarray) -> np.ndarray:
        theta = self._coerce(theta)
        eq = solve_equilibrium(self.ctx, theta, rtol=self.rtol, maxits=self.maxits)
        if eq is None:
            return np.full(self.layout.m, np.nan)
        return observe(eq, self.layout)

    # ── Central-difference Jacobian ──────────────────────────────────

    def jacobian(
        self,
        theta:   Theta | np.ndarray,
        eps_rel: float = 1e-3,
    ) -> np.ndarray:
        """J[i, k] = ∂G_i/∂θ_k by central differences.  Cost: 2K solves."""
        theta = self._coerce(theta)
        theta_v = theta.as_array()
        K = theta_v.size
        m = self.layout.m
        J = np.empty((m, K), dtype=float)
        for k in range(K):
            h = eps_rel * max(abs(theta_v[k]), 1.0)
            tp = theta_v.copy(); tp[k] += h
            tm = theta_v.copy(); tm[k] -= h
            yp = self(Theta(*tp))
            ym = self(Theta(*tm))
            if not (np.all(np.isfinite(yp)) and np.all(np.isfinite(ym))):
                J[:, k] = np.nan
            else:
                J[:, k] = (yp - ym) / (2 * h)
        return J

    # ── helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _coerce(theta) -> Theta:
        if isinstance(theta, Theta):
            return theta
        arr = np.asarray(theta, dtype=float).ravel()
        if arr.size != 4:
            raise ValueError(f"theta must have 4 components, got {arr.size}.")
        return Theta(float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))

    @property
    def n_params(self) -> int:
        return 4

    @property
    def n_obs(self) -> int:
        return self.layout.m


__all__ = ["ForwardMap", "observe"]
