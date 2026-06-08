"""device_configs.py — Per-tokamak parameters for the free-boundary wrapper.

A `DeviceConfig` bundles everything that varies between machines:
- the FreeGS Machine (coils + wall)
- computational grid bounds (Rmin, Rmax, Zmin, Zmax) — chosen to enclose
  every coil, the wall, and the expected LCFS with margin
- D-shape isoflux constraints for shape control
- shape-control target I_p [A] and p_axis [Pa]
- vacuum f = R₀·B_t [T·m]
- a profile_scale [A/m²] suggesting an appropriate SplineProfile prior-mean
  magnitude for that device (so a single SplineProfile constructor argument
  scales sanely across MAST-U, DIII-D, ITER)

Three configs out of the box:
  mastu_config()    — MAST-Upgrade (spherical tokamak, ~1 MA, real coil set)
  diiid_config()    — DIII-D (mid-size conventional, ~1.5 MA, real coil set)
  iter_lit_config() — ITER (literature-based PF+CS coil set, 15 MA, with
                       vacuum vessel wall)

Each FreeGS-built-in (MAST-U, DIII-D) carries its real coil positions
from the published machine designs.  ITER is coded from literature
(ITER design integration documents) since FreeGS doesn't ship an ITER
machine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Tuple

import numpy as np
from freegs import machine
from freegs.machine import Coil, Machine, Wall


# ── DeviceConfig dataclass ────────────────────────────────────────────────

@dataclass
class DeviceConfig:
    """Per-tokamak setup bundle for the free-boundary wrapper."""
    name:                str
    tokamak_factory:     Callable[[], Machine]
    R_min:               float
    R_max:               float
    Z_min:               float
    Z_max:               float
    R0:                  float                  # geometric major radius [m]
    a:                   float                  # minor radius [m]
    kappa:               float                  # elongation
    delta:               float                  # triangularity
    shape_control_Ip:    float                  # target I_p for shape control [A]
    shape_control_paxis: float                  # p_axis [Pa]
    fvac:                float                  # R₀·B_t [T·m]
    profile_scale:       float                  # ~peak j_φ [A/m²]
    isoflux_n_pts:       int = 24
    description:         str = ""

    def build_tokamak(self) -> Machine:
        """Fresh Machine instance (with zero coil currents to be set
        by shape control)."""
        return self.tokamak_factory()

    def isoflux(self) -> List[Tuple[float, float, float, float]]:
        """D-shape isoflux constraints for shape control on this device.

        Returns a list of (R_i, Z_i, R_ref, Z_ref) tuples instructing
        ``freegs.control.constrain`` that all boundary points should
        share ψ with the reference point — i.e. lie on the same flux
        surface (the desired LCFS).
        """
        theta = np.linspace(0.0, 2 * np.pi, self.isoflux_n_pts, endpoint=False)
        R_bdy = self.R0 + self.a * np.cos(theta + self.delta * np.sin(theta))
        Z_bdy = self.kappa * self.a * np.sin(theta)
        return [(R_bdy[i], Z_bdy[i], R_bdy[0], Z_bdy[0])
                for i in range(1, self.isoflux_n_pts)]

    def grid_bounds(self) -> tuple[float, float, float, float]:
        return (self.R_min, self.R_max, self.Z_min, self.Z_max)


# ── MAST-Upgrade ──────────────────────────────────────────────────────────

def mastu_config() -> DeviceConfig:
    """MAST-Upgrade (Mega-Ampere Spherical Tokamak Upgrade), Culham.

    Parameters from the MAST-U design (Sykes et al. 2018; the FreeGS
    `MASTU()` factory uses the published multi-filament coil layout):
    - R₀ ≈ 0.85 m, a ≈ 0.65 m, κ ≈ 2.0, δ ≈ 0.45
    - I_p typically 0.7–1.0 MA in standard discharges
    - B_t ≈ 0.55 T at axis  →  fvac ≈ 0.47

    Spherical-tokamak aspect ratio (R₀/a ≈ 1.3) gives very high κ.
    """
    return DeviceConfig(
        name="MAST-U",
        tokamak_factory=machine.MASTU,
        R_min=0.05,  R_max=2.10,
        Z_min=-2.25, Z_max=2.25,
        R0=0.85, a=0.65, kappa=2.0, delta=0.45,
        shape_control_Ip=8.0e5,    # 0.8 MA
        shape_control_paxis=5.0e3,
        fvac=0.47,
        profile_scale=5.0e5,
        description=(
            "MAST-Upgrade spherical tokamak, real multi-filament coil "
            "layout from FreeGS; small device, low B_t, high elongation."
        ),
    )


# ── DIII-D ────────────────────────────────────────────────────────────────

def diiid_config() -> DeviceConfig:
    """DIII-D (General Atomics, San Diego).

    Parameters consistent with the DIII-D operating envelope:
    - R₀ ≈ 1.67 m, a ≈ 0.67 m, κ ≈ 1.8, δ ≈ 0.5
    - I_p typically 1.5 MA in standard discharges
    - B_t ≈ 2.1 T at axis  →  fvac ≈ 3.5

    The FreeGS `DIIID()` factory uses 18 published rectangular ShapedCoil
    PF coils with the real vacuum-vessel wall.
    """
    return DeviceConfig(
        name="DIII-D",
        tokamak_factory=machine.DIIID,
        R_min=0.50, R_max=2.70,
        Z_min=-1.70, Z_max=1.70,
        R0=1.67, a=0.67, kappa=1.8, delta=0.5,
        shape_control_Ip=1.5e6,    # 1.5 MA
        shape_control_paxis=3.0e4,
        fvac=3.51,
        profile_scale=1.0e6,
        description=(
            "DIII-D mid-size conventional tokamak, real 18-coil ShapedCoil "
            "layout from FreeGS with full vessel wall."
        ),
    )


# ── ITER (literature-based) ──────────────────────────────────────────────

def _iter_lit_tokamak() -> Machine:
    """ITER PF + CS coil set from published design integration documents.

    Approximate coil centers from ITER Final Design Reports (Mitchell
    et al. 2008; Sborchia et al. 2014).  The central solenoid (CS) is
    modeled as six stacked Coil sections; the six poloidal-field rings
    (PF1–PF6) bracket the plasma.  These are *centroid* positions for a
    thin-coil approximation; ITER's real CS modules are ~2 m tall and
    PF rings have finite cross-section.  Sufficient for the free-boundary
    GS topology; not a substitute for engineering analysis.

    A simple rectangular wall approximates the inner cryostat at
    R ∈ [3.5, 9.0], Z ∈ [-4.5, 4.5].
    """
    coils = [
        # Central solenoid (6 stacked modules from top to bottom)
        ("CS3U", Coil(R=1.69, Z= 4.18, current=0.0)),
        ("CS2U", Coil(R=1.69, Z= 2.49, current=0.0)),
        ("CS1U", Coil(R=1.69, Z= 0.82, current=0.0)),
        ("CS1L", Coil(R=1.69, Z=-0.82, current=0.0)),
        ("CS2L", Coil(R=1.69, Z=-2.49, current=0.0)),
        ("CS3L", Coil(R=1.69, Z=-4.18, current=0.0)),
        # Poloidal-field rings (PF1 top-most, PF6 bottom-most)
        ("PF1",  Coil(R=3.94, Z= 7.55, current=0.0)),
        ("PF2",  Coil(R=8.31, Z= 6.53, current=0.0)),
        ("PF3",  Coil(R=11.94, Z= 3.27, current=0.0)),
        ("PF4",  Coil(R=11.96, Z=-2.24, current=0.0)),
        ("PF5",  Coil(R=8.40, Z=-6.73, current=0.0)),
        ("PF6",  Coil(R=4.29, Z=-7.56, current=0.0)),
    ]
    # Approximate inner vacuum vessel as a rounded D — sized to sit
    # comfortably inside the computational grid (R ∈ [3.0, 10.5],
    # Z ∈ [-5.0, 5.0]) with ~0.5 m margin on each side.
    theta = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    R_wall = 6.2 + 3.0 * np.cos(theta)
    Z_wall = 4.0 * np.sin(theta)
    wall = Wall(R_wall, Z_wall)
    return Machine(coils, wall=wall)


def iter_lit_config() -> DeviceConfig:
    """ITER (International Thermonuclear Experimental Reactor), Cadarache.

    Parameters from ITER baseline scenario (15 MA inductive H-mode):
    - R₀ = 6.2 m, a = 2.0 m, κ = 1.7, δ = 0.33
    - I_p target = 15 MA
    - B_t = 5.3 T at axis  →  fvac ≈ 32.86

    Coil set is literature-based (NOT from a FreeGS built-in): six PF
    rings + six CS modules, positions from ITER design reports.  See
    ``_iter_lit_tokamak`` for the detail and the cryostat-vessel
    approximation.
    """
    return DeviceConfig(
        name="ITER",
        tokamak_factory=_iter_lit_tokamak,
        R_min=3.0, R_max=10.5,
        Z_min=-5.0, Z_max=5.0,
        R0=6.2, a=2.0, kappa=1.7, delta=0.33,
        shape_control_Ip=1.5e7,    # 15 MA
        shape_control_paxis=1.0e5,
        fvac=32.86,
        profile_scale=1.5e6,
        description=(
            "ITER 15 MA baseline scenario; six PF rings + six CS modules "
            "from literature design integration; rough cryostat-vessel "
            "wall approximation."
        ),
    )


# ── JET (literature-based, iron-core-free approximation) ─────────────────

def _jet_lit_tokamak() -> Machine:
    """JET (Joint European Torus) PF coil set — air-core approximation.

    Real JET has an iron transformer core (P1) which FreeGS cannot
    represent natively.  This factory provides an air-core approximation
    with eight PF coils (P2U/P2L, P3U/P3L, P4U/P4L outer rings, plus
    inboard PFX1/PFX2 to substitute for the iron transformer's vertical
    flux contribution).  Coil positions are approximate centroids from
    JET design publications (Huguet et al. 1987; Hender et al. 2007).

    Sufficient for boundary-magnetic CR-floor analysis (the *shape* of
    the Fisher eigenspectrum per profile mode depends on the vacuum-
    response geometry, not on the transformer details).  NOT a
    substitute for a JET engineering reconstruction.
    """
    coils = [
        # Outer PF rings (P2 upper/lower, P3 upper/lower, P4 upper/lower)
        ("P2U",  Coil(R=5.50, Z= 2.10, current=0.0)),
        ("P2L",  Coil(R=5.50, Z=-2.10, current=0.0)),
        ("P3U",  Coil(R=4.80, Z= 2.95, current=0.0)),
        ("P3L",  Coil(R=4.80, Z=-2.95, current=0.0)),
        ("P4U",  Coil(R=3.85, Z= 3.40, current=0.0)),
        ("P4L",  Coil(R=3.85, Z=-3.40, current=0.0)),
        # Inboard substitutes for iron-transformer vertical flux
        ("PFX1", Coil(R=1.20, Z= 1.80, current=0.0)),
        ("PFX2", Coil(R=1.20, Z=-1.80, current=0.0)),
    ]
    # Approximate JET vessel as a smooth D-shape
    theta = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    R_wall = 2.96 + 1.55 * np.cos(theta + 0.30 * np.sin(theta))
    Z_wall = 1.70 * 1.55 * np.sin(theta)
    wall = Wall(R_wall, Z_wall)
    return Machine(coils, wall=wall)


def jet_config() -> DeviceConfig:
    """JET (Joint European Torus), Culham — iron-core-free approximation.

    Parameters consistent with JET MkII-A baseline (Mailloux et al. 2022):
    - R₀ = 2.96 m, a = 1.25 m, κ ≈ 1.70, δ ≈ 0.30
    - I_p target = 2.5 MA (typical; can reach 4 MA)
    - B_t = 3.45 T at axis  →  fvac ≈ 10.2

    Coil set is the literature-based PF approximation in
    ``_jet_lit_tokamak`` (no iron core).  Used for the Cramér–Rao
    floor demo against Kwak et al. (2022) Nucl. Fusion 62:126069
    Bayesian-inference equilibria.
    """
    return DeviceConfig(
        name="JET",
        tokamak_factory=_jet_lit_tokamak,
        R_min=1.40, R_max=4.60,
        Z_min=-2.20, Z_max=2.20,
        R0=2.96, a=1.25, kappa=1.70, delta=0.30,
        shape_control_Ip=2.5e6,   # 2.5 MA baseline H-mode
        shape_control_paxis=6.0e4,
        fvac=10.21,
        profile_scale=1.2e6,
        description=(
            "JET, iron-core-free 8-coil PF approximation; used for the "
            "Cramér–Rao floor demo against Kwak et al. (2022) Bayesian "
            "axisymmetric equilibrium reconstruction."
        ),
    )


# ── Registry ──────────────────────────────────────────────────────────────

DEVICE_REGISTRY: dict[str, Callable[[], DeviceConfig]] = {
    "mastu": mastu_config,
    "diiid": diiid_config,
    "iter":  iter_lit_config,
    "jet":   jet_config,
}


def get_device(name: str) -> DeviceConfig:
    """Lookup by canonical lowercase name: 'mastu', 'diiid', 'iter', 'jet'."""
    key = name.lower().replace("-", "").replace("_", "")
    if key not in DEVICE_REGISTRY:
        raise KeyError(
            f"Unknown device '{name}'.  Available: "
            f"{sorted(DEVICE_REGISTRY.keys())}"
        )
    return DEVICE_REGISTRY[key]()


__all__ = [
    "DeviceConfig",
    "mastu_config", "diiid_config", "iter_lit_config", "jet_config",
    "get_device", "DEVICE_REGISTRY",
]
