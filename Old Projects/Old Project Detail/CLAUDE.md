# Thesis: Fundamental Limits of Tokamak Equilibrium Reconstruction: A Bayesian Identifiability Analysis with Neural Surrogate Models

## What This Project Is

Senior thesis investigating the fundamental identifiability limits of tokamak equilibrium reconstruction from sparse external magnetics. Pipeline: GS forward solver → synthetic diagnostics → forward surrogate (sparse adaptive PCE and small MLP built on the same data and compared by a pre-registered decision rule, with DeepONet used only for sensor design) → Bayesian inversion (NUTS) → identifiability analysis (Fisher eigenspectrum + Sobol indices). The central question is what aspects of equilibrium structure are locally non-identifiable (in the Rothenberg/Fisher sense) from sparse external measurements, even under idealized conditions.

The identifiability analysis has two layers that must be distinguished:
- **Parameterization-dependent**: which directions in θ-space (spline coefficients) are sloppy. These change when you switch basis.
- **Parameterization-independent**: which profile shapes j_φ(ψ̄) — as functions — are invisible to external sensors regardless of representation. These are the right singular vectors of the Jacobian ∂y/∂j_φ in the limit of fine discretization (large K). The rank r of the Fisher matrix at large K reveals how many functionally identifiable degrees of freedom the sensors can recover — a physics result, not a basis artifact.

The robustness sweep K = 6, 8, 10 spline knots tests whether r saturates below K. If rank(I(θ)) plateaus at some r < K as K grows, then r is the number of physically identifiable profile degrees of freedom from these sensors under this noise level — independent of parameterization. Computing the dominant right singular vectors of J at K=20 and plotting them as profile shapes directly reveals which profile features the sensors can and cannot see.

## Project Structure

```
Thesis Code/
├── Grad-Shafranov Solver/       ← Core solver package (gs_solver/)
│   ├── gs_solver/               ← Python package
│   │   ├── config.py            ← GSConfig, GridConfig, SolverConfig, etc.
│   │   ├── geometry.py          ← PlasmaBoundary, CircularBoundary, DShapeBoundary
│   │   ├── grids.py             ← RectangularGrid, make_grid
│   │   ├── profiles.py          ← ProfileModel, ConstantProfile, PolynomialProfile
│   │   ├── operator.py          ← build_laplacian_star, GS operator assembly
│   │   ├── solver.py            ← Picard iteration fixed-boundary solver
│   │   └── validation.py        ← Solov'ev benchmark
│   ├── tests/                   ← pytest suite (test_config, test_geometry, etc.)
│   └── examples/                ← demo_circular.py, demo_dshape.py, demo_solver.py
├── HMC Tests/                   ← HMC sampling experiments (2D Gaussian, bimodal, GRF)
├── Research Papers/             ← Pataki, Wang/EKF, Sánchez-Vizuet/HDG, CHEASE, NN recon
├── Books, Paper, Study copy/    ← Reference textbooks (plasma, UQ, HMC, deep learning, thoery etc.)
├── Project Outline/             ← Thesis outline, GS solver build spec, project context, codebase outline
├── Plots, Graphs, Results/      ← Figures (tokamak, flux profiles, HMC demos) for Presentation


```

## Current Status

**GS Solver (Phases 1-3 DONE):**
- Grid, geometry, masking, D-shaped boundaries ✓
- Δ* operator assembly, sparse factorization ✓
- Picard iteration with under-relaxation ✓
- Magnetic axis detection, ψ normalization ✓
- Solov'ev analytic benchmark passing (rel RMS 7.173e-6 on 128×128) ✓
- D-shaped solve: 28 iterations, ~10 ms, I_p ≈ 1.58×10⁷ A ✓

**Next phases to build (in order) — see `Project Outline/Codebase Hygiene` for full API design:**
4. Profile models — SplineProfile (B-spline j_φ, scipy.interpolate.BSpline), j_φ-only for v1
5. Post-processing — postprocess.py: compute_magnetic_field (BR, BZ via central FD), flux surfaces
6. Diagnostics — diagnostics.py: SensorLayout, DiagnosticOperator, NoiseModel (observation operator)
7. Dataset generation — dataset.py: PriorSpec, SyntheticDatasetGenerator (.npz pilot, HDF5 main)
8. Forward operator — forward_model.py: ForwardModel (G(θ)→y), Jacobian, Fisher information

**After solver is complete (see `Project Outline/Surrogate Strategy` for the full plan):**
- Forward surrogate — **measurement-first comparison.** Build both candidates on the same (θ, y) training set, measure, and let a pre-registered decision rule choose the primary:
  - **Sparse adaptive PCE** (Blatman–Sudret LARS + hybrid LOO via `chaospy`) — primary candidate if the GS forward map is smooth and low-order in θ; gives analytic Jacobians and analytic Sobol indices
  - **Small MLP** (JAX/Flax or Equinox, ~3×64 tanh) — cross-check and fallback if PCE underperforms; `jax.jacobian` for autodiff gradients
  - Pre-registered hypotheses: H1 smoothness of G, H2 sparsity of effects, H3 some surrogate reaches RMSE ≥10× below the noise floor
  - Decision criterion (fixed before inspecting data): lower held-out RMSE, ≥10× below noise floor, and Fisher eigenspectrum agreement against true-solver FD Jacobian
  - No surrogate family is assumed superior in advance — performance numbers are results to measure, not premises
- **DeepONet** — used only for Phase 13 sensor design / OED (query arbitrary sensor locations); never the main inversion engine
- Bayesian inversion: Gaussian likelihood + Gaussian prior (C₀), MAP (Optax/L-BFGS) + Laplace baseline (H via `jax.hessian` = full posterior Hessian, NOT the Gauss–Newton approximation I(θ) + C₀⁻¹), then NUTS via BlackJAX through the chosen surrogate
- Calibration: PPC, SBC (ESS-thinned ranks), coverage tests
- Identifiability: Fisher information I(θ) = J(θ)ᵀ Σ⁻¹ J(θ) (exact for Gaussian noise) at θ_MAP, eigen-spectrum, sloppy vs stiff directions, plus Sobol global sensitivity indices (analytic from PCE coefficients if PCE wins; MC via surrogate otherwise)
- Laplace approximation uses the full posterior Hessian — I(θ) alone is singular when rank-deficient
- Identifiability claims are LOCAL (Fisher/Rothenberg); global non-identifiability requires separate demonstration (e.g., distinct θ₁ ≠ θ₂ with G(θ₁) ≈ G(θ₂))
- **Two-layer identifiability framework**: (1) parameterization-dependent layer — sloppy directions in θ-space for a fixed K; (2) parameterization-independent layer — right singular vectors of J ∈ R^(m×K) at large K reveal which profile shapes are physically invisible to sensors. Rank r = rank(I(θ)) is invariant under smooth reparameterization (Rothenberg); its saturation as K grows is the physics result.
- Robustness: basis-convergence (K = 6, 8, 10 spline knots) — primary goal is to test whether rank(I(θ)) saturates at r < K, establishing r as the number of functionally identifiable profile degrees of freedom. Also: spline vs Lao-polynomial baseline (rank should be consistent across bases), noise sweep, sensor ablation — all repeated with the selected primary surrogate. At K=20, compute SVD of J and plot right singular vectors as profile shapes to identify the physically identifiable/non-identifiable profile modes directly.

## How to Run

```bash
# From project root
cd "Grad-Shafranov Solver"

# Run tests
pytest tests/ -v

# Run examples
python examples/demo_circular.py
python examples/demo_dshape.py
python examples/demo_solver.py

# HMC experiments (from project root)
python "HMC Tests/hmc_2d_gaussian.py"
```

## Dependencies

- Python 3.11+
- NumPy, SciPy (sparse solvers), Matplotlib
- pytest for testing
- chaospy (sparse adaptive PCE — primary candidate forward surrogate)
- JAX + Flax/Equinox (small MLP cross-check, DeepONet for Phase 13 sensor design)
- BlackJAX (NUTS/HMC posterior sampling — autodiff through the selected surrogate)
- Optax (optimizer for MAP estimation and MLP training)
- h5py (HDF5 dataset storage)

## Physics & Notation Conventions

**GS equation:**
Δ*ψ = -μ₀R² p'(ψ) - F(ψ)F'(ψ) = -μ₀R j_φ(ψ)

where Δ*ψ = R ∂_R(1/R ∂_R ψ) + ∂_Z² ψ

**Normalized flux:** ψ̄ = (ψ - ψ_axis)/(ψ_b - ψ_axis) ∈ [0,1], 0 at axis, 1 at boundary

**Magnetic field from ψ:**
- B_R = -(1/R) ∂ψ/∂Z
- B_Z = (1/R) ∂ψ/∂R
- B_φ = F(ψ)/R  (v1 does not model F(ψ); requires p'/FF' split in v2)

**Profile parameterization (inversion parameters θ):**
- Option A (current): j_φ(ψ̄) = (1 - ψ̄) Σ cₖ ψ̄ᵏ  (enforces j_φ(1) = 0)
- Option B (planned): separate p'(ψ̄) and FF'(ψ̄) as splines/polynomials

**Geometry:**
- D-shaped: R(ϑ) = R₀ + a·cos(ϑ + δ·sin ϑ), Z(ϑ) = κa·sin ϑ
- Default ITER-like: R₀=6.2m, a=2.0m, κ=1.7, δ=0.33

**Units:** SI throughout. ψ in Wb/rad (or Wb, context-dependent). μ₀ = 4π×10⁻⁷.

## Coding Rules

- **Correctness over performance.** This is a thesis, not production code. Get the physics right first.
- **NumPy/SciPy for the solver.** JAX comes later for the surrogate and inversion, not the FD solver.
- **All new solver code goes in `Grad-Shafranov Solver/gs_solver/`.** Follow the existing module structure.
- **Tests for every new module.** Follow existing pattern in `tests/`.
- **No unnecessary abstractions.** Only add complexity when the pipeline demands it.
- **Use existing config system.** GSConfig, GridConfig, etc. in config.py. Extend them, don't replace.
- **Profile models inherit from ProfileModel** (abstract base in profiles.py).
- **Solov'ev benchmark is the ground truth** for solver verification. Any solver change must still pass it.
- **Never modify files in `Research Papers/` or `Books, Paper, Study copy/`.**
- **Plots go in `Plots, Graphs, Results/`.** Use Matplotlib, publication quality (labeled axes, colorbars, legends).
- **When in doubt about physics, cite the source.** Reference Pataki, CHEASE paper, or textbook by name.

## Solver Architecture Decisions (Already Made)

- Fixed-boundary only (no free-boundary vacuum coupling in v1)
- Rectangular FD grid with interior mask for shaped boundaries
- Sparse direct solve (scipy.sparse.linalg) per Picard step
- Under-relaxation for stability
- No X-points or diverted equilibria in v1

## Key Reference Papers

1. **Pataki et al. (2013)** — Fast GS solver. Solov'ev benchmark formulas. U = ψ/√R trick.
2. **Wang et al.** — EKF for flux reconstruction. Confirms ψ_boundary and ψ_axis as key observables.
3. **Sánchez-Vizuet et al.** — HDG for GS. Rigorous weak form. Anderson acceleration alternative.
4. **CHEASE (Lütjens 1996)** — Canonical equilibrium code structure. Two free functions (p', FF').

## Key Design Documents

- **`Project Outline/Codebase Hygiene`** — Full API design for Phases 4-8: class signatures, method specs, test plans, and post-solver pipeline.
- **`Project Outline/Surrogate Strategy`** — Measurement-first surrogate plan: sparse adaptive PCE vs small MLP comparison protocol, pre-registered hypotheses (H1 smoothness, H2 sparsity, H3 noise floor), decision rule, and downstream identifiability pipeline.
- **`Project Outline/Grad-Shafranov Solver Build Spec`** — Original solver requirements and implementation spec.
- **`Project Outline/Updated Project Outline 2.0`** — Thesis outline, central claim, and scientific arc (Phases 0-14).
- **`Project Outline/PROJECT CONTEXT`** — Full pipeline overview and component-by-component assessment.
- **`Project Outline/TACC Maybe`** — Ambitious extensions if TACC (Lonestar6) access is secured: high-dim profiles, SBC at scale, identifiability phase diagram, realistic sensor geometries, multiple tokamak geometries, magnetics vs internal diagnostics comparison.

## Working With Me

- Use `ultrathink` (not `/think ultrathink` — that triggers an unknown command error) for algorithm design, debugging solver numerics, or planning new pipeline stages.
- When building a new module, first show the API design and get approval before writing implementation.
- When I ask about physics or math, give precise equations with variable definitions, not hand-wavy descriptions.
- Run `pytest tests/ -v` after any solver change to confirm nothing broke.
- This is a one-person thesis — keep solutions simple and direct.

## Files That Are NOT Thesis Code

- `falkner_skan.py` — coursework, ignore
- `hw4_problem1_fluids.py` — coursework, ignore
- `hw4p1_*.png`, `HW4 - Fluids.pdf` — coursework, ignore

