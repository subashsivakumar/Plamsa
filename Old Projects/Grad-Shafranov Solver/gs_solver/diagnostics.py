"""
diagnostics.py — Observation operator G_obs: EquilibriumResult → y ∈ ℝ^m.

This is the most correctness-critical module in the inversion pipeline.
Errors here corrupt every downstream Fisher / Sobol / NUTS result.

Conventions
-----------
- Grids are (nr, nz) with ``indexing='ij'``: R varies along axis 0, Z along
  axis 1 (matches ``RectangularGrid`` and ``operator.py``).
- The canonical observation vector layout is
      y = [BR_1, …, BR_n,  BZ_1, …, BZ_n,  ψ_1, …, ψ_k]
  with n = ``n_bprobes`` and k = ``n_flux_loops``.  Each physical B-probe
  location appears twice in the layout (once for BR, once for BZ at the
  same (R, Z)), so ``n_sensors = n_obs = 2 n + k`` exactly.
- All sensors are placed on the ψ̄ = ``config.probe_psinorm`` surface
  (default 0.95).  This is an interior proxy for external magnetics — see
  the v1 limitation note in CLAUDE.md and the Codebase Hygiene doc.

v1 simplifications (documented limitations)
------------------------------------------
1. Flux loops are POINT values of ψ at the sensor location.  Real flux
   loops integrate poloidal flux around a closed contour and return a
   line integral; modelling that requires either a Stokes-theorem area
   integral or an explicit loop geometry.  Deferred to v2.
2. Sensors are placed INSIDE the plasma (ψ̄ ≈ 0.95) rather than externally.
   In a fixed-boundary solver, BR/BZ are only defined inside the mask
   (postprocess.py zeroes them outside).  Near-LCFS interior values are a
   close proxy for what an external probe just outside the LCFS would see
   for a fixed-boundary plasma without surface currents.
3. Bilinear interpolation reuses ψ values at the four nearest grid cells,
   even if one or more lie outside the plasma mask.  For ``probe_psinorm``
   well below 1 this is harmless; for sensors very close to the LCFS,
   BR/BZ → 0 mask values bias the bilinear estimate downward.  Mitigate by
   keeping ``probe_psinorm`` ≤ 0.95 on grids with ≥ 64 points per minor
   radius.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .config import DiagnosticConfig
from .grids import RectangularGrid
from .postprocess import compute_magnetic_field, compute_flux_surfaces

if TYPE_CHECKING:
    from .geometry import PlasmaBoundary
    from .solver import EquilibriumResult


# ── Sensor layout ─────────────────────────────────────────────────────────────

_VALID_TYPES = frozenset({"BR", "BZ", "flux"})


@dataclass
class SensorLayout:
    """Physical placement of magnetic diagnostics.

    Attributes
    ----------
    R     : ndarray (n_sensors,) — sensor R coordinates [m]
    Z     : ndarray (n_sensors,) — sensor Z coordinates [m]
    types : list[str] of length n_sensors — one of 'BR', 'BZ', 'flux'.
            One ENTRY per scalar measurement: a physical B-probe that
            reads both BR and BZ contributes TWO entries at the same
            (R, Z) — one tagged 'BR', one tagged 'BZ'.
    """
    R:     np.ndarray
    Z:     np.ndarray
    types: list[str]

    def __post_init__(self) -> None:
        self.R = np.asarray(self.R, dtype=float).ravel()
        self.Z = np.asarray(self.Z, dtype=float).ravel()
        if self.R.shape != self.Z.shape:
            raise ValueError(
                f"R and Z must have the same length "
                f"(got {self.R.shape} and {self.Z.shape})."
            )
        if len(self.types) != len(self.R):
            raise ValueError(
                f"types must have length n_sensors={len(self.R)}, "
                f"got {len(self.types)}."
            )
        bad = set(self.types) - _VALID_TYPES
        if bad:
            raise ValueError(
                f"Unknown sensor type(s) {bad}; allowed: {sorted(_VALID_TYPES)}."
            )

    @property
    def n_sensors(self) -> int:
        return int(len(self.R))

    @classmethod
    def default_layout(
        cls,
        config: DiagnosticConfig,
        boundary: "PlasmaBoundary",
        result: "EquilibriumResult",
    ) -> "SensorLayout":
        """Place sensors evenly around the ψ̄ = ``config.probe_psinorm`` surface.

        B-probes are sampled at ``n_bprobes`` evenly-spaced indices along
        the contour; each contributes two entries (BR and BZ at the same
        (R, Z)).  Flux loops are sampled at ``n_flux_loops`` indices with
        a half-spacing phase offset so they interleave with the B-probes.

        Raises
        ------
        RuntimeError
            If no ψ̄ = ``probe_psinorm`` contour is found in the equilibrium,
            or if the contour has fewer vertices than required.
        """
        contours = compute_flux_surfaces(
            result, np.array([config.probe_psinorm])
        )
        if not contours or contours[0].shape[0] == 0:
            raise RuntimeError(
                f"No ψ̄ = {config.probe_psinorm} contour found in the "
                "equilibrium. Check that the result is converged and that "
                "probe_psinorm lies strictly inside the plasma."
            )

        contour = contours[0]                  # (n_pts, 2): columns are R, Z
        n_pts   = contour.shape[0]
        n_b     = int(config.n_bprobes)
        n_f     = int(config.n_flux_loops)

        if n_pts < max(n_b, n_f):
            raise RuntimeError(
                f"ψ̄ = {config.probe_psinorm} contour has only {n_pts} "
                f"vertices; need at least {max(n_b, n_f)}. "
                "Refine the grid or relax probe_psinorm."
            )

        # B-probe sample indices (evenly spaced along the contour)
        idx_b = np.linspace(0, n_pts, n_b, endpoint=False).astype(int)
        R_b   = contour[idx_b, 0]
        Z_b   = contour[idx_b, 1]

        # Flux-loop indices, phase-shifted by half a flux-loop spacing so
        # the two sensor families interleave rather than overlap
        offset = (n_pts // (2 * n_f)) if n_f > 0 else 0
        idx_f  = (np.linspace(0, n_pts, n_f, endpoint=False).astype(int)
                  + offset) % n_pts
        R_f   = contour[idx_f, 0]
        Z_f   = contour[idx_f, 1]

        # Canonical layout: BR…, BZ… (each at the same physical (R,Z)), flux…
        R     = np.concatenate([R_b, R_b, R_f])
        Z     = np.concatenate([Z_b, Z_b, Z_f])
        types = (["BR"] * n_b) + (["BZ"] * n_b) + (["flux"] * n_f)

        return cls(R=R, Z=Z, types=types)


# ── Noise model ───────────────────────────────────────────────────────────────

@dataclass
class NoiseModel:
    """Diagonal Gaussian noise: ε ~ N(0, diag(σ²)) on the observation vector.

    Attributes
    ----------
    sigma : ndarray (n_obs,) — per-observation standard deviation.
    """
    sigma: np.ndarray

    def __post_init__(self) -> None:
        self.sigma = np.asarray(self.sigma, dtype=float).ravel()
        if np.any(self.sigma <= 0):
            raise ValueError("All sigma entries must be > 0.")

    @classmethod
    def from_config(
        cls,
        config: DiagnosticConfig,
        y_clean: np.ndarray,
    ) -> "NoiseModel":
        """Build a NoiseModel for the canonical observation layout.

        σ_i = max(noise_level · |y_i|, floor),  where the floor is
        ``noise_floor_B``  for the first 2·n_bprobes entries (BR, BZ)  and
        ``noise_floor_psi`` for the remaining n_flux_loops entries (ψ).
        """
        y_clean = np.asarray(y_clean, dtype=float).ravel()
        n_B     = 2 * int(config.n_bprobes)
        n_f     = int(config.n_flux_loops)
        expected = n_B + n_f
        if y_clean.size != expected:
            raise ValueError(
                f"y_clean has {y_clean.size} entries but the canonical "
                f"layout has 2·n_bprobes + n_flux_loops = {expected}."
            )
        sigma = np.empty(expected, dtype=float)
        sigma[:n_B] = np.maximum(
            config.noise_level * np.abs(y_clean[:n_B]), config.noise_floor_B
        )
        sigma[n_B:] = np.maximum(
            config.noise_level * np.abs(y_clean[n_B:]), config.noise_floor_psi
        )
        return cls(sigma=sigma)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """Draw one ε ~ N(0, diag(σ²))."""
        return rng.standard_normal(self.sigma.size) * self.sigma

    def log_likelihood(
        self, y_obs: np.ndarray, y_pred: np.ndarray
    ) -> float:
        """log p(y_obs | y_pred) up to a θ-independent constant.

        Returns
        -------
        float — -0.5 · Σ_i (y_obs_i − y_pred_i)² / σ_i².  The log-normalisation
        constant is dropped because it does not depend on θ and therefore does
        not enter the posterior gradient.
        """
        resid = np.asarray(y_obs, dtype=float) - np.asarray(y_pred, dtype=float)
        return float(-0.5 * np.sum(resid * resid / (self.sigma * self.sigma)))

    @property
    def covariance_diagonal(self) -> np.ndarray:
        """σ² — the diagonal of Σ."""
        return self.sigma * self.sigma


# ── Diagnostic operator ───────────────────────────────────────────────────────

class DiagnosticOperator:
    """Linear-in-fields observation map G_obs: EquilibriumResult → y ∈ ℝ^m.

    Pre-computes the four bilinear interpolation weights per sensor at
    construction time.  Those weights depend only on the grid and the
    fixed sensor locations, not on the equilibrium θ → ψ → B mapping.
    """

    def __init__(
        self,
        layout: SensorLayout,
        grid:   RectangularGrid,
    ) -> None:
        self.layout = layout
        self.grid   = grid

        R_s = layout.R
        Z_s = layout.Z

        if R_s.size == 0:
            raise ValueError("SensorLayout has zero sensors.")
        if (R_s.min() < grid.R_min) or (R_s.max() > grid.R_max):
            raise ValueError(
                f"Sensor R coordinates [{R_s.min():.3f}, {R_s.max():.3f}] "
                f"lie outside the grid R domain [{grid.R_min}, {grid.R_max}]."
            )
        if (Z_s.min() < grid.Z_min) or (Z_s.max() > grid.Z_max):
            raise ValueError(
                f"Sensor Z coordinates [{Z_s.min():.3f}, {Z_s.max():.3f}] "
                f"lie outside the grid Z domain [{grid.Z_min}, {grid.Z_max}]."
            )

        # Lower-left grid index of the cell that contains each sensor.
        # searchsorted gives the insertion index; subtract 1 to get the
        # left bracket, then clamp so we never index past the last cell.
        i0 = np.searchsorted(grid.R_1d, R_s) - 1
        j0 = np.searchsorted(grid.Z_1d, Z_s) - 1
        i0 = np.clip(i0, 0, grid.nr - 2)
        j0 = np.clip(j0, 0, grid.nz - 2)

        alpha = (R_s - grid.R_1d[i0]) / grid.dR    # ∈ [0, 1] for interior cells
        beta  = (Z_s - grid.Z_1d[j0]) / grid.dZ

        # Cache for vectorised _interp
        self._i0    = i0
        self._j0    = j0
        self._alpha = alpha
        self._beta  = beta

        # Boolean masks over sensors, by type, for vectorised assembly
        types_arr   = np.asarray(layout.types)
        self._is_BR   = (types_arr == "BR")
        self._is_BZ   = (types_arr == "BZ")
        self._is_flux = (types_arr == "flux")

    # ── private bilinear interpolation ──────────────────────────────────────

    def _interp(self, field: np.ndarray) -> np.ndarray:
        """Bilinear interpolate ``field`` (shape (nr, nz)) at all sensors.

        Returns ndarray (n_sensors,) of interpolated values.
        """
        i0, j0 = self._i0, self._j0
        a,  b  = self._alpha, self._beta
        f00 = field[i0,     j0    ]
        f10 = field[i0 + 1, j0    ]
        f01 = field[i0,     j0 + 1]
        f11 = field[i0 + 1, j0 + 1]
        return ((1.0 - a) * (1.0 - b) * f00
                +        a  * (1.0 - b) * f10
                + (1.0 - a) *        b  * f01
                +        a  *        b  * f11)

    # ── public API ──────────────────────────────────────────────────────────

    def observe(self, result: "EquilibriumResult") -> np.ndarray:
        """Map an equilibrium to its clean observation vector.

        Steps
        -----
        1. Compute B_R, B_Z on the full grid (mask-zero outside).
        2. Bilinear-interpolate each sensor's field at its (R_s, Z_s).
        3. Assemble y in the order specified by ``layout.types``.
        """
        field = compute_magnetic_field(result)

        BR_at  = self._interp(field.BR)
        BZ_at  = self._interp(field.BZ)
        psi_at = self._interp(np.asarray(result.psi, dtype=float))

        y = np.empty(self.layout.n_sensors, dtype=float)
        y[self._is_BR]   = BR_at[self._is_BR]
        y[self._is_BZ]   = BZ_at[self._is_BZ]
        y[self._is_flux] = psi_at[self._is_flux]
        return y

    def observe_with_noise(
        self,
        result: "EquilibriumResult",
        noise_model: NoiseModel,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """observe(result) + ε,  ε ~ noise_model."""
        return self.observe(result) + noise_model.sample(rng)

    @property
    def n_obs(self) -> int:
        """Total scalar observations m = n_sensors."""
        return self.layout.n_sensors
