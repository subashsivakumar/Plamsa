"""
config.py — Top-level configuration dataclasses for the GS solver pipeline.

All physical defaults are ITER-like scale on a generic synthetic tokamak.
No real machine is targeted. Parameters can be overridden at construction time
or via JSON serialization for reproducible experiment tracking.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np


# ── Physical constants ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PhysicsConstants:
    """Immutable physical constants used throughout the GS solver.

    All values are in SI units. The only constant required by the GS equation
    in version 1 is μ₀; others are included for completeness and future use.
    """
    mu0: float = 4.0e-7 * np.pi  # [H/m] vacuum permeability


# ── Grid ─────────────────────────────────────────────────────────────────────

@dataclass
class GridConfig:
    """Rectangular (R, Z) computational grid parameters.

    Default domain encloses the ITER-like D-shaped plasma with ~50% margin.
    65×65 balances solver speed (~0.1–0.5 s/solve) with accuracy for dataset
    generation. Use 129×129 for validation/benchmarking.
    """
    nr: int = 128       # grid points in R
    nz: int = 128        # grid points in Z
    R_min: float = 3.2  # [m]
    R_max: float = 9.2  # [m]
    Z_min: float = -5.1 # [m]
    Z_max: float = 5.1  # [m]

    def __post_init__(self) -> None:
        assert self.nr >= 5,        "Need at least 5 grid points in R."
        assert self.nz >= 5,        "Need at least 5 grid points in Z."
        assert self.R_min > 0,      "R_min must be positive (axis exclusion)."
        assert self.R_max > self.R_min
        assert self.Z_max > self.Z_min


# ── Geometry ─────────────────────────────────────────────────────────────────

@dataclass
class GeometryConfig:
    """Plasma boundary shape parameters.

    Boundary shape is FIXED (not part of the inversion parameter vector θ).
    Defaults are ITER-like but not tied to the actual ITER device.
    """
    shape: Literal["circular", "dshape"] = "dshape"
    R0: float    = 6.2   # [m]  major radius
    a: float     = 2.0   # [m]  minor radius
    kappa: float = 1.7   # [-]  elongation
    delta: float = 0.33  # [-]  triangularity  ∈ (-1, 1)
    psi_boundary: float = 0.0  # [Wb/rad] flux at the LCFS (Dirichlet value)

    def __post_init__(self) -> None:
        assert self.R0 > 0
        assert self.a > 0
        assert self.kappa > 0
        assert -1.0 < self.delta < 1.0, "Triangularity must be in (-1, 1)."
        assert self.R0 > self.a,        "Minor radius must be smaller than major radius."


# ── Solver ───────────────────────────────────────────────────────────────────

@dataclass
class SolverConfig:
    """Picard iteration solver parameters.

    Fixed relaxation (α = 0.5) is the default — deterministic, debuggable,
    and stable across 50k dataset generation runs. Adaptive relaxation deferred.

    Three tolerance modes:
      debug      — 1e-4, fast for development
      production — 1e-6, default for dataset generation
      strict     — 1e-8, for Solov'ev benchmarks and validation
    """
    max_iter:   int   = 50
    tol:        float = 1e-6   # production tolerance
    tol_debug:  float = 1e-4   # fast/debug tolerance
    tol_strict: float = 1e-8   # strict validation tolerance
    relaxation: float = 0.5    # Picard under-relaxation factor α ∈ (0, 1)
    mode: Literal["debug", "production", "strict"] = "production"
    warm_start: bool  = True   # allow warm-starting from a nearby solution

    def get_tol(self) -> float:
        """Return the active tolerance for the current mode."""
        return {"debug": self.tol_debug,
                "production": self.tol,
                "strict": self.tol_strict}[self.mode]

    def __post_init__(self) -> None:
        assert self.max_iter > 0
        assert 0.0 < self.relaxation < 1.0, "Relaxation must be in (0, 1)."
        assert self.tol > 0
        assert self.tol_debug > 0
        assert self.tol_strict > 0


# ── Profiles ─────────────────────────────────────────────────────────────────

@dataclass
class ProfileConfig:
    """Current profile parameterization settings.

    Version 1: direct j_φ(ψ̄) parameterization via B-splines only.
    p'(ψ) + FF'(ψ) split is deferred to version 2.

    Constraints:
      - j_φ(ψ̄) ≥ 0 everywhere  (non-negative spline coefficients)
      - j_φ(1)  = 0             (zero current at the LCFS, hard constraint)
      - I_p is a DERIVED output, not a normalization target in v1
    """
    n_coeffs: int = 5                      # free B-spline coefficients (= dim of theta)
    enforce_positivity:       bool = True  # require c_k ≥ 0 for all k
    enforce_zero_at_boundary: bool = True  # j_phi(psi_norm=1) = 0

    def __post_init__(self) -> None:
        assert self.n_coeffs >= 2, "Need at least 2 spline coefficients."


# ── Diagnostics ───────────────────────────────────────────────────────────────

@dataclass
class DiagnosticConfig:
    """Synthetic magnetic diagnostic layout and noise model.

    Probes are placed just INSIDE the plasma boundary (at probe_psinorm ≈ 0.95)
    as a fixed-boundary approximation. Physical probes are external; this is
    documented as the v1 simplification. Sensor ablation studies still work
    correctly on this interior proxy layout.
    """
    n_bprobes:    int   = 16    # number of B-probe sensors
    n_flux_loops: int   = 16   # number of flux-loop sensors
    probe_psinorm: float = 0.95 # normalized flux surface for probe placement

    # Noise model: diagonal Gaussian, 1% relative with absolute floors
    noise_level:    float = 0.01   # relative noise (1%)
    noise_floor_B:  float = 1e-5   # [T]      absolute noise floor for B-probes
    noise_floor_psi: float = 1e-6  # [Wb/rad] absolute noise floor for flux loops

    def __post_init__(self) -> None:
        assert 0.5 < self.probe_psinorm < 1.0
        assert 0.0 < self.noise_level < 1.0
        assert self.n_bprobes > 0
        assert self.n_flux_loops > 0


# ── Dataset ───────────────────────────────────────────────────────────────────

@dataclass
class DatasetConfig:
    """Synthetic dataset generation parameters.

    Two-stage strategy:
      pilot — 10k samples for debugging and surrogate prototyping
      main  — 50k samples for full surrogate training

    store_psi_grid = False by default: only (θ, y_pred) pairs are stored for
    all samples. Full ψ(R,Z) grids are large (~33 KB each at 65×65) and only
    needed for a validation subset. Enable selectively.
    """
    n_samples_pilot: int  = 10_000
    n_samples_main:  int  = 50_000
    seed:            int  = 42
    store_psi_grid:  bool = False   # store full ψ grid per sample
    output_dir:      str  = "data/"
    n_workers:       int  = 4       # parallel workers (1 = sequential debug)
    chunk_size:      int  = 100     # samples per HDF5 chunk (for checkpointing)


# ── Top-level config ──────────────────────────────────────────────────────────

@dataclass
class GSConfig:
    """Top-level configuration object for the full GS solver pipeline.

    Usage
    -----
    cfg = GSConfig()                          # all defaults
    cfg = GSConfig(grid=GridConfig(nr=129))   # override grid size
    cfg = debug_config()                      # pre-built debug preset
    cfg = validation_config()                 # pre-built validation preset

    Serialization
    -------------
    cfg.save_json("config.json")
    cfg2 = GSConfig.load_json("config.json")
    """
    grid:        GridConfig        = field(default_factory=GridConfig)
    geometry:    GeometryConfig    = field(default_factory=GeometryConfig)
    solver:      SolverConfig      = field(default_factory=SolverConfig)
    profile:     ProfileConfig     = field(default_factory=ProfileConfig)
    diagnostics: DiagnosticConfig  = field(default_factory=DiagnosticConfig)
    dataset:     DatasetConfig     = field(default_factory=DatasetConfig)
    physics:     PhysicsConstants  = field(default_factory=PhysicsConstants)

    # ── serialization ──────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        """Serialize to a JSON-safe plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GSConfig":
        """Deserialize from a plain dictionary."""
        return cls(
            grid=GridConfig(**d.get("grid", {})),
            geometry=GeometryConfig(**d.get("geometry", {})),
            solver=SolverConfig(**d.get("solver", {})),
            profile=ProfileConfig(**d.get("profile", {})),
            diagnostics=DiagnosticConfig(**d.get("diagnostics", {})),
            dataset=DatasetConfig(**d.get("dataset", {})),
            physics=PhysicsConstants(**d.get("physics", {})),
        )

    def save_json(self, path: str) -> None:
        """Write config to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: str) -> "GSConfig":
        """Load config from JSON file."""
        with open(path) as f:
            return cls.from_dict(json.load(f))


# ── Convenience constructors ──────────────────────────────────────────────────

def debug_config() -> GSConfig:
    """Coarse 33×33 grid, loose tolerance — fast interactive development."""
    cfg = GSConfig()
    cfg.grid.nr = 33
    cfg.grid.nz = 33
    cfg.solver.mode = "debug"
    cfg.solver.max_iter = 20
    return cfg


def validation_config() -> GSConfig:
    """Fine 129×129 grid, strict tolerance — Solov'ev benchmark validation."""
    cfg = GSConfig()
    cfg.grid.nr = 129
    cfg.grid.nz = 129
    cfg.solver.mode = "strict"
    return cfg
