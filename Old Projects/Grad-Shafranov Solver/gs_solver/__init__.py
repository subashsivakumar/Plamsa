"""
gs_solver — Fixed-boundary Grad–Shafranov forward solver
for tokamak equilibrium reconstruction.

Phase 1: configuration, geometry, grids.
Phase 2: profiles, operator, solver, validation.
Phase 5: post-processing (magnetic field, flux surfaces).
Phase 6: diagnostics (sensor layout, noise model, observation operator).
Phase 7: dataset generation (PriorSpec, SyntheticDatasetGenerator).
Phase 8: forward operator (G(θ)→y, Jacobian, Fisher information, posterior Hessian).
"""
from .config import (
    GSConfig,
    GridConfig,
    GeometryConfig,
    SolverConfig,
    ProfileConfig,
    DiagnosticConfig,
    DatasetConfig,
    PhysicsConstants,
    debug_config,
    validation_config,
)
from .geometry import (
    PlasmaBoundary,
    CircularBoundary,
    DShapeBoundary,
    PolygonBoundary,
)
from .grids import RectangularGrid, make_grid
from .profiles import ProfileModel, ConstantProfile, PolynomialProfile, SplineProfile
from .operator import (
    build_laplacian_star,
    build_boundary_rhs,
    find_magnetic_axis,
    compute_psinorm,
)
from .solver import EquilibriumResult, FixedBoundaryGSSolver
from .validation import (
    SolovevProfile,
    SolovevBenchmark,
    solovev_psi,
    solovev_rhs,
    fit_solovev_coeffs,
    make_solovev_boundary,
)
from .postprocess import (
    MagneticField,
    compute_magnetic_field,
    compute_flux_surfaces,
    compute_safety_factor,
)
from .diagnostics import (
    SensorLayout,
    NoiseModel,
    DiagnosticOperator,
)
from .dataset import (
    PriorSpec,
    SyntheticDatasetGenerator,
)
from .forward_model import ForwardModel
from .identifiability import (
    compute_fisher_information,
    eigenspectrum_analysis,
    EigenSpectrum,
    spline_basis_matrix,
    polynomial_basis_matrix,
    svd_profile_modes,
    SVDProfileModes,
    rank_saturation_sweep,
    cross_basis_rank_check,
    noise_sweep,
    sensor_ablation_sweep,
    sobol_indices,
    plot_profile_modes,
    plot_rank_vs_K,
    plot_sobol,
    plot_noise_sweep,
    plot_sensor_ablation,
)
from .sensor_design import (
    CandidateGrid,
    SingleSensorFisher,
    single_sensor_fisher,
    information_map,
    greedy_sensor_selection,
    compare_layouts,
)

__version__ = "0.2.0"

__all__ = [
    # config
    "GSConfig", "GridConfig", "GeometryConfig", "SolverConfig",
    "ProfileConfig", "DiagnosticConfig", "DatasetConfig", "PhysicsConstants",
    "debug_config", "validation_config",
    # geometry
    "PlasmaBoundary", "CircularBoundary", "DShapeBoundary", "PolygonBoundary",
    # grids
    "RectangularGrid", "make_grid",
    # profiles
    "ProfileModel", "ConstantProfile", "PolynomialProfile", "SplineProfile",
    # operator
    "build_laplacian_star", "build_boundary_rhs",
    "find_magnetic_axis", "compute_psinorm",
    # solver
    "EquilibriumResult", "FixedBoundaryGSSolver",
    # validation
    "SolovevProfile", "SolovevBenchmark",
    "solovev_psi", "solovev_rhs", "fit_solovev_coeffs", "make_solovev_boundary",
    # postprocess
    "MagneticField", "compute_magnetic_field",
    "compute_flux_surfaces", "compute_safety_factor",
    # diagnostics
    "SensorLayout", "NoiseModel", "DiagnosticOperator",
    # dataset
    "PriorSpec", "SyntheticDatasetGenerator",
    # forward model
    "ForwardModel",
    # identifiability (Phase 11)
    "compute_fisher_information",
    "eigenspectrum_analysis", "EigenSpectrum",
    "spline_basis_matrix", "polynomial_basis_matrix",
    "svd_profile_modes", "SVDProfileModes",
    "rank_saturation_sweep", "cross_basis_rank_check",
    "noise_sweep", "sensor_ablation_sweep", "sobol_indices",
    "plot_profile_modes", "plot_rank_vs_K", "plot_sobol",
    "plot_noise_sweep", "plot_sensor_ablation",
    # sensor design (Phase 13)
    "CandidateGrid", "SingleSensorFisher",
    "single_sensor_fisher", "information_map",
    "greedy_sensor_selection", "compare_layouts",
]
