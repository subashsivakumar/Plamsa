"""
geometry.py — Plasma boundary shapes for the fixed-boundary GS solver.

Classes
-------
PlasmaBoundary      abstract base: boundary_points, is_inside, area, centroid
CircularBoundary    circular cross-section  (for symmetry tests + Solov'ev benchmarks)
DShapeBoundary      analytic D-shape        (main production geometry)
PolygonBoundary     arbitrary closed polygon (used by exact Solov'ev benchmark)

Coordinate convention
---------------------
(R, Z) — cylindrical coordinates, R > 0 major radius, Z vertical.
Boundary curves are parameterised by θ ∈ [0, 2π), returned as open polygons
(last point does NOT repeat the first).

D-shape parameterisation (from build spec §6.2):
    R(θ) = R₀ + a · cos(θ + δ · sin θ)
    Z(θ) = κ · a · sin θ
where R₀ = major radius, a = minor radius, κ = elongation, δ = triangularity.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from matplotlib.path import Path as MplPath


class PlasmaBoundary(ABC):
    """Abstract base class for plasma boundary shapes."""

    @abstractmethod
    def boundary_points(self, n_points: int = 256) -> tuple[np.ndarray, np.ndarray]:
        """Return (R, Z) arrays of boundary points in CCW order.

        The polygon is OPEN: the last point does not repeat the first.

        Parameters
        ----------
        n_points : int
            Number of boundary sample points.

        Returns
        -------
        R, Z : np.ndarray, shape (n_points,)
        """
        ...

    @abstractmethod
    def is_inside(self, R: np.ndarray, Z: np.ndarray) -> np.ndarray:
        """Return boolean mask: True where (R, Z) is strictly inside the boundary.

        Parameters
        ----------
        R, Z : array-like, any shape
            Query coordinates [m].

        Returns
        -------
        mask : np.ndarray of bool, same shape as R.
        """
        ...

    def area(self, n_points: int = 1024) -> float:
        """Plasma cross-sectional area [m²] via the shoelace formula."""
        R_b, Z_b = self.boundary_points(n_points)
        # cross[i] = R_i * Z_{i+1} - R_{i+1} * Z_i  (polygon signed area elements)
        cross = R_b * np.roll(Z_b, -1) - np.roll(R_b, -1) * Z_b
        return 0.5 * float(abs(cross.sum()))

    def centroid(self, n_points: int = 1024) -> tuple[float, float]:
        """Geometric centroid (R_c, Z_c) of the boundary polygon [m]."""
        R_b, Z_b = self.boundary_points(n_points)
        cross = R_b * np.roll(Z_b, -1) - np.roll(R_b, -1) * Z_b
        A_signed = 0.5 * cross.sum()  # signed: positive for CCW polygon
        R_c = float(np.dot(R_b + np.roll(R_b, -1), cross) / (6.0 * A_signed))
        Z_c = float(np.dot(Z_b + np.roll(Z_b, -1), cross) / (6.0 * A_signed))
        return R_c, Z_c


# ── Circular boundary ─────────────────────────────────────────────────────────

class CircularBoundary(PlasmaBoundary):
    """Circular plasma cross-section centred at (R₀, 0).

    Used for:
    - debugging (analytic is_inside, no polygon approximation)
    - symmetry / up-down symmetry tests
    - Solov'ev analytic benchmark (circular geometry has known exact solutions)

    Parameters
    ----------
    R0      : float — major radius of the circle centre [m]
    r_minor : float — circle radius [m]; must satisfy 0 < r_minor < R0
    """

    def __init__(self, R0: float, r_minor: float) -> None:
        assert 0 < r_minor < R0, "Need 0 < r_minor < R0."
        self.R0      = float(R0)
        self.r_minor = float(r_minor)

    def boundary_points(self, n_points: int = 256) -> tuple[np.ndarray, np.ndarray]:
        theta = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
        R = self.R0 + self.r_minor * np.cos(theta)
        Z = self.r_minor * np.sin(theta)
        return R, Z

    def is_inside(self, R: np.ndarray, Z: np.ndarray) -> np.ndarray:
        """Exact analytic test — no polygon approximation needed."""
        R = np.asarray(R, dtype=float)
        Z = np.asarray(Z, dtype=float)
        return (R - self.R0) ** 2 + Z ** 2 < self.r_minor ** 2

    def __repr__(self) -> str:
        return f"CircularBoundary(R0={self.R0}, r_minor={self.r_minor})"


# ── D-shaped boundary ─────────────────────────────────────────────────────────

class DShapeBoundary(PlasmaBoundary):
    """Analytic D-shaped plasma boundary (standard tokamak parameterisation).

    Boundary curve (build spec §6.2):
        R(θ) = R₀ + a · cos(θ + δ · sin θ)
        Z(θ) = κ · a · sin θ,    θ ∈ [0, 2π)

    Key geometric points:
        outer midplane  (θ = 0):   R = R₀ + a,   Z = 0
        inner midplane  (θ = π):   R = R₀ − a,   Z = 0
        top point       (θ = π/2): R = R₀ − a·sin(δ), Z = κ·a

    The top point is shifted inward (R < R₀) for δ > 0, producing the
    characteristic D-shape with inward triangularity.

    Parameters
    ----------
    R0    : float — major radius [m]
    a     : float — minor radius [m]
    kappa : float — elongation κ > 1 (vertical stretch)
    delta : float — triangularity δ ∈ (−1, 1); positive → inward (D-shape)
    """

    def __init__(
        self,
        R0:    float,
        a:     float,
        kappa: float,
        delta: float,
    ) -> None:
        assert R0 > a > 0,              "Need 0 < a < R0."
        assert kappa > 0,               "Elongation must be positive."
        assert -1.0 < delta < 1.0,      "Triangularity must be in (−1, 1)."

        self.R0    = float(R0)
        self.a     = float(a)
        self.kappa = float(kappa)
        self.delta = float(delta)

    def boundary_points(self, n_points: int = 256) -> tuple[np.ndarray, np.ndarray]:
        theta = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
        R = self.R0 + self.a * np.cos(theta + self.delta * np.sin(theta))
        Z = self.kappa * self.a * np.sin(theta)
        return R, Z

    def is_inside(self, R: np.ndarray, Z: np.ndarray) -> np.ndarray:
        """Point-in-polygon test using a 512-point polygon approximation.

        Uses matplotlib.path for robust winding-number / ray-casting test.
        Accurate to sub-grid-cell level for smooth D-shape boundaries.
        """
        R = np.asarray(R, dtype=float)
        Z = np.asarray(Z, dtype=float)
        orig_shape = R.shape

        R_b, Z_b = self.boundary_points(512)
        # Close the polygon for matplotlib.path
        R_closed = np.append(R_b, R_b[0])
        Z_closed = np.append(Z_b, Z_b[0])

        poly = MplPath(np.column_stack([R_closed, Z_closed]))
        pts  = np.column_stack([R.ravel(), Z.ravel()])
        mask = poly.contains_points(pts)

        return mask.reshape(orig_shape)

    def __repr__(self) -> str:
        return (
            f"DShapeBoundary(R0={self.R0}, a={self.a}, "
            f"kappa={self.kappa}, delta={self.delta})"
        )


# ── Polygon boundary ──────────────────────────────────────────────────────────

class PolygonBoundary(PlasmaBoundary):
    """Plasma boundary defined by an arbitrary closed polygon.

    Used by the exact Solov'ev benchmark where the boundary is the true
    ψ=0 level set of the analytic solution, so the Dirichlet BC is
    satisfied to machine precision with no least-squares residual.

    Parameters
    ----------
    R_bdy, Z_bdy : array-like, shape (n_pts,)
        Ordered boundary vertices in CCW convention (open polygon —
        last point does not repeat first).
    """

    def __init__(self, R_bdy: np.ndarray, Z_bdy: np.ndarray) -> None:
        R_bdy = np.asarray(R_bdy, dtype=float)
        Z_bdy = np.asarray(Z_bdy, dtype=float)
        assert len(R_bdy) == len(Z_bdy) >= 3, "Need at least 3 boundary points."
        self.R_bdy = R_bdy
        self.Z_bdy = Z_bdy

    def boundary_points(self, n_points: int = 256) -> tuple[np.ndarray, np.ndarray]:
        """Return boundary resampled to n_points via arc-length interpolation."""
        if n_points == len(self.R_bdy):
            return self.R_bdy.copy(), self.Z_bdy.copy()

        from scipy.interpolate import interp1d

        arc = np.concatenate([
            [0.0],
            np.cumsum(np.hypot(np.diff(self.R_bdy), np.diff(self.Z_bdy))),
        ])
        # Close the polygon for interpolation, then drop the closing point
        arc_closed = np.append(arc, arc[-1] + np.hypot(
            self.R_bdy[0] - self.R_bdy[-1],
            self.Z_bdy[0] - self.Z_bdy[-1],
        ))
        R_closed = np.append(self.R_bdy, self.R_bdy[0])
        Z_closed = np.append(self.Z_bdy, self.Z_bdy[0])
        arc_closed /= arc_closed[-1]

        s_new = np.linspace(0.0, 1.0, n_points, endpoint=False)
        R_new = interp1d(arc_closed, R_closed, kind="linear")(s_new)
        Z_new = interp1d(arc_closed, Z_closed, kind="linear")(s_new)
        return R_new, Z_new

    def is_inside(self, R: np.ndarray, Z: np.ndarray) -> np.ndarray:
        """Point-in-polygon test using matplotlib path (winding number)."""
        R = np.asarray(R, dtype=float)
        Z = np.asarray(Z, dtype=float)
        orig_shape = R.shape

        R_b, Z_b = self.boundary_points(len(self.R_bdy))
        R_closed  = np.append(R_b, R_b[0])
        Z_closed  = np.append(Z_b, Z_b[0])

        poly = MplPath(np.column_stack([R_closed, Z_closed]))
        pts  = np.column_stack([R.ravel(), Z.ravel()])
        mask = poly.contains_points(pts)
        return mask.reshape(orig_shape)

    def __repr__(self) -> str:
        return f"PolygonBoundary(n_pts={len(self.R_bdy)})"
