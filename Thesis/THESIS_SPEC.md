# Thesis Spec — DINO-Bayes for Grad-Shafranov

**Working title.** *Derivative-Informed Bayesian Equilibrium Reconstruction for the Grad-Shafranov Equation with Calibrated Uncertainty, PDE-Corrected Refinement, and Multiplicity-Aware Inference.*

**One-sentence claim.** A derivative-informed neural-operator surrogate for the Grad-Shafranov parameter-to-observable map enables fast, calibrated Bayesian reconstruction of tokamak equilibria from sparse noisy diagnostics, with a fenced chapter quantifying when the inverse problem fails identifiability due to PDE-induced multiplicity.

**Author.** Subash Sivakumar.
**Advisors (target).** Primary: Tan Bui-Thanh (UT Austin Oden). Secondary/informal: Joshua Burby (UT Austin).
**Timeline.** 12 months, June 2026 → May 2027.
**Primary publication target.** *SIAM/UQ* or *Inverse Problems*; workshop preprint at *NeurIPS ML4PS* / *AI4Science*.
**Secondary publication target.** *Nuclear Fusion* or *J. Comp. Phys.* for the multiplicity chapter.

---

## Table of contents

1. [Problem & scope](#1-problem--scope)
2. [Headline claims](#2-headline-claims)
3. [Mathematical setup](#3-mathematical-setup)
4. [Methodology](#4-methodology)
5. [Multiplicity chapter (fenced)](#5-multiplicity-chapter-fenced)
6. [Repo architecture](#6-repo-architecture)
7. [Coding conventions](#7-coding-conventions)
8. [Datasets](#8-datasets)
9. [Baselines](#9-baselines)
10. [Experiment catalog](#10-experiment-catalog)
11. [Evaluation metrics](#11-evaluation-metrics)
12. [Phase-by-phase plan + gates](#12-phase-by-phase-plan--gates)
13. [Risk register](#13-risk-register)
14. [Deliverables](#14-deliverables)
15. [Reading list](#15-reading-list)
16. [Outreach plan](#16-outreach-plan)
17. [Glossary](#17-glossary)
18. [Instructions for Claude Code](#18-instructions-for-claude-code)

---

## 1. Problem & scope

**The problem.** Tokamak equilibrium reconstruction is the inverse problem of recovering the poloidal flux function `ψ(R,Z)` and the free profile functions `p(ψ), F(ψ)` from sparse, noisy magnetic diagnostics, constrained by the nonlinear Grad-Shafranov PDE. Classical tools (EFIT) deliver point estimates; recent ML work delivers fast point estimates; neither delivers **calibrated, multimodal-aware uncertainty quantification** that is fast enough for repeated inference and grounded in the actual PDE structure.

**Why this thesis is the right shape.** The methodological gap in the fusion-SciML literature (as of mid-2026) is *not* speed. It is:
1. **Calibration**: posteriors that pass SBC and coverage tests, not just look right.
2. **Sensitivity-aware surrogates**: surrogates that learn Jacobians, not just outputs — required for gradient-based Bayesian inference.
3. **PDE-grounded inference**: a final PDE-correction loop so the posterior remains anchored to the governing equation.
4. **Multiplicity-aware inference**: explicit treatment of GS non-uniqueness, which silently breaks unimodal samplers.

This thesis closes those four gaps for one well-defined parameterized GS inverse problem.

**Out of scope.**
- Real device data (synthetic only; treat any public dataset use as bonus).
- Full free-boundary control loop (fixed-boundary core + free-boundary stretch).
- Transport, turbulence, kinetic effects.
- New plasma physics.
- New architectures invented from scratch (we *apply* DINO, FNO, DeepONet; we *combine* them).

---

## 2. Headline claims

The thesis will (in order of priority) demonstrate:

**C1.** A derivative-informed neural-operator (DINO) surrogate of the GS parameter-to-observable map achieves output and Jacobian accuracy targets at lower data cost than a non-derivative-informed baseline of equivalent size.

**C2.** Coupling that surrogate with delayed-acceptance MCMC (or, fallback, MAP + Laplace) yields posteriors that pass simulation-based calibration and credible-interval coverage tests against an HMC gold-standard reference on synthetic problems.

**C3.** A PDE-corrected refinement step (final FreeGS solve at posterior modes / accepted samples) ensures posterior samples satisfy `‖Δ*ψ − RHS‖ < ε` for a thesis-chosen `ε`.

**C4.** *(Fenced chapter.)* On a controlled multimodal regime, single-mode MCMC silently misses branches while a multiplicity-aware sampler (parallel tempering, surrogate-guided mode jumping) recovers all branches; a sensor-set ablation identifies when diagnostics actually distinguish branches.

**C5.** Speed: posterior samples in `O(10 ms)` (MAP) or `O(1 s)` (delayed-acceptance step), versus minutes-to-hours for naïve full-PDE HMC.

Each of C1–C4 is sufficient for one publishable chapter. C5 is supporting.

---

## 3. Mathematical setup

### 3.1 The PDE

Axisymmetric MHD equilibrium with poloidal flux `ψ(R,Z)`:

```
Δ*ψ = -μ₀ R² p'(ψ) - F(ψ) F'(ψ)
```

with

```
Δ*ψ ≡ R ∂_R (R⁻¹ ∂_R ψ) + ∂_Z² ψ.
```

Boundary conditions: Dirichlet (`ψ = 0` on a fixed boundary in the core thesis) or free-boundary determined by external coil currents (in the stretch chapter).

Magnetic field decomposition:
```
B = ∇ψ × ∇φ + (F(ψ)/R) φ̂
B_pol = (B_R, B_Z) = (-∂_Z ψ / R, ∂_R ψ / R)
B_tor = F(ψ) / R
```

### 3.2 Parameterization

Let `θ ∈ ℝ^d` be the inference target, comprising:

- `c_p ∈ ℝ^{N_p}` — coefficients of `p'(ψ̂)` in a basis (Legendre on `[0,1]` of `ψ̂ = (ψ − ψ_axis) / (ψ_bdy − ψ_axis)`); recommended `N_p = 4–6`.
- `c_F ∈ ℝ^{N_F}` — coefficients of `FF'(ψ̂)` in the same basis; recommended `N_F = 4–6`.
- `I_coils ∈ ℝ^{N_c}` — coil currents (free-boundary stretch only); `N_c ∈ {4, 6, 8}` depending on machine template.
- `I_p ∈ ℝ` — total plasma current.

Total dimension: `d ≈ 10–25`. **Deliberately low** so the inverse problem is tractable and the calibration story is clean. Function-space lift is *out of scope* for the core; can become a Phase-3 stretch.

### 3.3 Observation model

Observables `y ∈ ℝ^m` are a concatenation of:

- `y_FL ∈ ℝ^{m_FL}` — flux-loop signals (line integrals of `ψ` along loops).
- `y_BP ∈ ℝ^{m_BP}` — poloidal-field probe signals (B_pol at probe locations).
- `y_Rog ∈ ℝ` — Rogowski coil (total enclosed `I_p`).
- *(Optional)* `y_MSE ∈ ℝ^{m_MSE}` — motional-Stark-effect pitch-angle signals.

Forward map: `G : θ ↦ y` is the composition `θ → ψ(R,Z; θ) → y`. The first arrow is the GS solver (FreeGS or fixed-boundary). The second is a linear functional applied to `ψ` and its derivatives.

Recommended budget: `m ≈ 30–60` sensors (Rogowski + ~20 flux loops + ~15 B-probes; matches real machine inventories).

Noise model: additive heteroscedastic Gaussian,
```
y_obs = G(θ) + ε,    ε ~ N(0, Σ)
Σ = diag(σ_i²),    σ_i = σ_rel · |y_i| + σ_abs,i
```

with `σ_rel ≈ 1–3%` and small absolute floor.

### 3.4 Prior

Independent component priors (for the core; hierarchical Gaussian-process priors are a Phase-3 stretch):

- `c_p, c_F ~ N(0, σ_c² I)` with `σ_c` calibrated so that sampled profiles produce physically reasonable equilibria (`p'(ψ̂) > 0` enforced by reflecting / soft penalty).
- `I_coils ~ Uniform[I_min,j, I_max,j]` per coil, with limits from FreeGS machine template.
- `I_p ~ Uniform[I_p,min, I_p,max]`.

Reject samples for which the FreeGS solver fails to converge.

### 3.5 Posterior target

```
π(θ | y_obs) ∝ p(y_obs | θ) · π_0(θ)
            ∝ exp(-½ (y_obs - G(θ))ᵀ Σ⁻¹ (y_obs - G(θ))) · π_0(θ)
```

For the surrogate-based posterior, replace `G(θ)` with `G̃_NN(θ)`; for delayed-acceptance, use `G̃_NN` in stage 1 and `G` in stage 2.

---

## 4. Methodology

### 4.1 Forward surrogate: DINO

A derivative-informed neural operator `G̃_NN: ℝ^d → ℝ^m` that learns *both* outputs and a low-rank approximation of the Jacobian `J(θ) = ∂G/∂θ ∈ ℝ^{m×d}`.

**Reference.** O'Leary-Roseberry et al., *Derivative-informed neural operators for Bayesian inverse problems* (arXiv:2206.10745 and follow-ups). Match their training-loss formulation:

```
L(φ) = E_θ [ ‖G(θ) - G̃_NN(θ; φ)‖² + λ · ‖J(θ) Π_r - J̃_NN(θ; φ) Π_r‖_F² ]
```

where `Π_r` projects onto the top-`r` left singular subspace of `J` (computed offline). Typical `r ∈ {5, 10}`.

**Practical recipe.**
1. Sample `N_train` parameters from the prior; for each:
   - Run GS solver → get `ψ` → compute `y = G(θ)`.
   - Compute `J(θ)` via:
     - **Adjoint** if FreeGS is adjoint-capable (preferred). Implement via `jax-fem`-style adjoint or finite-difference fallback.
     - **Forward AD** with a JAX-reimplemented fixed-boundary solver (clean for core thesis).
     - **Finite differences** as last resort (`O(d)` extra solves, expensive but OK for small `d`).
2. Compress: per-sample randomized SVD of `J(θ)` → top-`r` singular triplets → store.
3. Train: dual-head NN with output head + low-rank Jacobian head.

**Architecture options** (try in this order):
- **MLP** with residual blocks (works for `d, m ≲ 50`; start here).
- **DeepONet** (branch on `θ`, trunk on output index): better when `m` is large.
- **FNO** is overkill for this finite-dim parameter-to-observable setting; skip in the core, revisit if lifting to function space.

### 4.2 Bayesian inversion

Three inference paths, in order of ambition:

**(a) MAP + Laplace.** Minimize `-log π(θ|y_obs)` with L-BFGS using DINO's gradient; Gaussian posterior approximation from Hessian at the mode. Cheap, fast, baseline. Use as warm start for (b).

**(b) Delayed-acceptance MCMC** (preferred for headline result). At each step:
1. Propose `θ'` from a preconditioned MALA or HMC kernel (using DINO Jacobian).
2. Stage 1: accept with surrogate likelihood ratio (uses `G̃_NN`).
3. Stage 2: if stage 1 accepted, compute full `G(θ')` via FreeGS; accept with the correction ratio (Christen-Fox-style).

This guarantees correct target distribution at FreeGS-cost-per-accepted-sample.

**(c) Parallel tempering / replica exchange** for multimodal cases (Phase 4 / multiplicity chapter).

**Tools.** BlackJAX for HMC/MALA. NumPyro for model specification if needed. Custom delayed-acceptance kernel.

### 4.3 PDE-corrected refinement

After Bayesian inversion, every posterior sample / mode receives a final pass through the full FreeGS solver. Reject samples whose GS residual `‖Δ*ψ − RHS‖_{L²} / ‖Δ*ψ‖_{L²}` exceeds a thesis-chosen threshold (start at 1%).

**Why this matters.** The surrogate-based posterior approximates the true posterior. The refinement step makes the approximation **honest**: every reported sample is a true GS equilibrium, not an NN hallucination.

### 4.4 Comparison protocol

For every claim, compare against:
- **Deterministic FNO/DeepONet** baseline (no Jacobian).
- **Deep ensemble** of deterministic surrogates (ensemble-UQ baseline; the analog of EFIT-Prime).
- **MAP + Laplace** (cheap Bayesian baseline).
- **HMC gold standard** on the *full* `G(θ)` (the reference posterior; slow, but only run on a small held-out set).
- **Classical EFIT-style** least-squares point estimate (off-the-shelf via FreeGS reconstruct mode).

---

## 5. Multiplicity chapter (fenced)

**Goal.** Quantify when GS non-uniqueness (Pentland et al., *PPCF* 2024, MAST-U) makes the inverse problem under-identified, and demonstrate that multiplicity-aware inference handles it honestly.

**Phase 4 only.** Core thesis (C1–C3) must already be banked before this chapter starts. If Phase 1–3 slip, the multiplicity chapter is pre-committed to being cut without remorse.

### 5.1 Multiplicity setup

Three layers of difficulty:

1. **Analytic toy.** Construct a 1-parameter family where Picard iteration on GS converges to two distinct fixed points from different initial guesses (e.g., a Solov'ev-like family with carefully chosen `FF'` so the operator has a known bifurcation).
2. **Simple FreeGS multi-solution.** Construct a low-dimensional family within a single machine template where free-boundary GS admits ≥2 distinct solutions for the same coil currents. Validate by running the solver from multiple seeds.
3. **Pentland-style realistic.** Reproduce the MAST-U geometry / regime from Pentland et al.; demonstrate multiplicity on a realistic case. This is optional / stretch within the chapter.

### 5.2 Multiplicity experiments

- **Demonstrate single-mode failure**: run plain HMC and DINO+MALA from random initial points; show they each pick one branch and report a tight (wrong) posterior around it.
- **Multiplicity-aware sampler**: parallel tempering with `K = 8–16` chains; alternatively, DINO-guided multi-start MAP followed by per-mode Laplace.
- **Identifiability map**: for each combination of (sensor subset, noise level), measure whether the posterior cleanly separates branches (mode KL > threshold) or doesn't.
- **Calibration on multimodal target**: SBC and coverage applied to the multimodal posterior; show that single-mode methods have systematically wrong rank statistics.

### 5.3 Multiplicity headline

> *"Standard ensemble/deterministic UQ methods are silently overconfident in the regime where the GS forward map has multiple branches. We characterize this regime, and we report calibrated multimodal posteriors with a derivative-informed surrogate + parallel tempering."*

---

## 6. Repo architecture

```
thesis-gs/
├── README.md                           # quick start, points at THESIS_SPEC.md
├── THESIS_SPEC.md                      # this document (master spec)
├── CLAUDE.md                           # conventions for Claude Code
├── pyproject.toml                      # python deps
├── environment.yml                     # conda env
├── Makefile                            # common entry points
│
├── data/
│   ├── README.md
│   ├── raw/                            # raw FreeGS outputs (gitignored)
│   ├── processed/                      # NPZ training-ready files
│   └── manifests/                      # CSV pointers to each dataset
│
├── configs/                            # hydra-style YAML configs
│   ├── default.yaml
│   ├── data/
│   ├── model/
│   ├── inference/
│   └── experiment/
│
├── src/thesis_gs/
│   ├── __init__.py
│   ├── geometry/
│   │   ├── machines.py                 # ITER-like, MAST-U-like templates
│   │   ├── sensors.py                  # flux loops, B probes, Rogowski, MSE
│   │   ├── basis.py                    # Legendre/Chebyshev basis for p', FF'
│   │   └── solovev.py                  # analytic GS for validation
│   │
│   ├── solver/
│   │   ├── freegs_wrap.py              # thin wrapper, deterministic seeds
│   │   ├── fixed_boundary.py           # JAX fixed-boundary solver (for AD)
│   │   ├── residual.py                 # GS residual, refinement gate
│   │   └── jacobian.py                 # forward AD / adjoint sensitivities
│   │
│   ├── forward/
│   │   ├── params.py                   # ParamVector ↔ FreeGS profile dataclasses
│   │   ├── observables.py              # ψ → y operators
│   │   └── noise.py                    # heteroscedastic noise model
│   │
│   ├── models/
│   │   ├── mlp.py                      # baseline MLP
│   │   ├── deeponet.py                 # DeepONet variant
│   │   ├── dino.py                     # derivative-informed operator
│   │   ├── ensemble.py                 # deep-ensemble wrapper
│   │   └── compress.py                 # active subspaces / randomized SVD
│   │
│   ├── inference/
│   │   ├── prior.py
│   │   ├── likelihood.py
│   │   ├── map_laplace.py              # L-BFGS + Hessian Gaussian
│   │   ├── hmc_gold.py                 # BlackJAX HMC on full G
│   │   ├── delayed_acceptance.py       # two-stage MCMC
│   │   ├── parallel_tempering.py
│   │   └── conformal.py                # OPTIONAL safety wrapper
│   │
│   ├── eval/
│   │   ├── sbc.py                      # simulation-based calibration
│   │   ├── coverage.py                 # credible-interval coverage
│   │   ├── crps.py                     # continuous ranked probability score
│   │   ├── physics_metrics.py          # magnetic axis err, q-profile, LCFS
│   │   └── plotting.py
│   │
│   ├── multiplicity/                   # FENCED CHAPTER
│   │   ├── toy.py                      # 1D analytic two-branch family
│   │   ├── freegs_multi.py             # low-dim multi-solution recipe
│   │   ├── pentland.py                 # MAST-U reproduction (stretch)
│   │   └── branch_diagnostics.py       # mode-distance, KL, branch detection
│   │
│   └── utils/
│       ├── seeds.py                    # PRNG hygiene
│       ├── logging.py                  # JAX-friendly logging
│       └── io.py                       # NPZ / HDF5 helpers
│
├── experiments/                        # one script per gate
│   ├── exp01_freegs_smoke.py
│   ├── exp02_dataset_generation.py
│   ├── exp03_solovev_validation.py
│   ├── exp04_fno_baseline.py
│   ├── exp05_deep_ensemble.py
│   ├── exp06_dino_training.py
│   ├── exp07_map_laplace.py
│   ├── exp08_hmc_gold_reference.py
│   ├── exp09_delayed_acceptance.py
│   ├── exp10_sbc_coverage.py
│   ├── exp11_pde_correction.py
│   ├── exp12_ood_stress.py
│   ├── exp13_multiplicity_toy.py       # phase 4
│   ├── exp14_multiplicity_freegs.py    # phase 4
│   ├── exp15_multiplicity_mastu.py     # phase 4 stretch
│   └── exp16_paper_figures.py
│
├── notebooks/                          # exploratory only, not load-bearing
│
├── reports/
│   ├── preprint/                       # arXiv source
│   └── thesis/                         # full thesis source
│
└── tests/
    ├── test_solver.py
    ├── test_forward.py
    ├── test_jacobian.py                # CRITICAL: verify gradients
    ├── test_dino.py
    └── test_inference.py
```

---

## 7. Coding conventions

(These also live in `CLAUDE.md` for quick access.)

### 7.1 Stack

- **JAX-first.** Default to JAX + Equinox. Use NumPy/SciPy for non-NN numerics.
- **MCMC**: BlackJAX. Probabilistic modeling: NumPyro if helpful, else custom.
- **Optim**: Optax for gradient-based; SciPy / JAXopt L-BFGS for MAP.
- **Config**: Hydra (`configs/`); every experiment script reads a config.
- **Logging**: stdlib `logging` + structured JSON to `experiments/<exp_id>/run.jsonl`.
- **Plots**: matplotlib only; no seaborn dependency.
- **Storage**: NPZ for arrays, HDF5 for large/structured, JSON for metadata.

### 7.2 Code style

- Type hints everywhere, including JAX arrays as `jax.Array` or shape-typed via `jaxtyping`.
- Pure functions where possible. PRNG passed explicitly via `jax.random.PRNGKey`; never read a global RNG.
- One module per concept; no god-files.
- Tests live in `tests/` mirroring the source layout. New module ⇒ new test file.
- Docstrings on every public function, brief but state inputs/outputs/units.
- Inline comments only where the *why* is non-obvious. No restating the code.

### 7.3 Reproducibility

- Every experiment script accepts `--seed` and `--out-dir`; writes a `manifest.json` with git SHA, config hash, seed, library versions, dataset hash.
- Datasets are versioned by a content hash; manifest CSV tracks which experiments consumed which dataset version.
- Never overwrite a results directory; append a timestamp suffix.

### 7.4 Math discipline

- **Verify every gradient.** For every Jacobian/gradient piece (especially the DINO loss), include a FD test in `tests/test_jacobian.py`. This is the most common bug source.
- Conventions:
  - `ψ` has shape `(N_R, N_Z)`. Always axis order `(R, Z)`.
  - `θ` is 1-D `(d,)`.
  - `y` is 1-D `(m,)`.
  - Batched: leading batch dimension first.

---

## 8. Datasets

### 8.1 Machine templates

Core thesis uses **one** machine template — pick one of FreeGS's built-in shapes (ITER, MAST, MAST-U). Default: **MAST-U** so the multiplicity chapter can re-use the geometry.

Stretch: cross-machine generalization in Phase 5 if time allows.

### 8.2 Synthetic dataset spec

For each dataset, fix:
- Machine template.
- Boundary type (fixed for the core).
- Parameter dimension `d`.
- Number of samples `N`.
- Noise model parameters.
- Random seed.

**Dataset sizes (planned):**

| Name | N | Purpose |
|---|---|---|
| `D_smoke` | 100 | end-to-end smoke test |
| `D_solovev` | 1000 | analytic ground-truth validation |
| `D_train_main` | 20 000 | DINO + baseline training |
| `D_val` | 2 000 | model selection |
| `D_test_id` | 1 000 | in-distribution test |
| `D_test_ood` | 1 000 | out-of-distribution (shifted prior) |
| `D_hmc_gold` | 200 cases × ~5000 HMC samples | reference posteriors |
| `D_multi_toy` | small | multiplicity Phase 4 |

Storage estimate: ~10–50 GB total, manageable on a lab workstation.

### 8.3 File format

Each dataset is a directory with:
- `meta.json` — config, seeds, generator code SHA.
- `theta.npz` — `(N, d)` float32 parameters.
- `y.npz` — `(N, m)` clean observables.
- `psi.npz` — `(N, N_R, N_Z)` flux fields (for diagnostics; not required for surrogate training).
- `jac.npz` — `(N, m, d)` Jacobians (or top-`r` SVD components only, to save space).
- `mask.npz` — `(N,)` bool, True if FreeGS converged.

### 8.4 Sensor configuration

Start with the canonical MAST-U sensor inventory exposed by FreeGS:
- 1 Rogowski coil (total `I_p`).
- ~20 flux loops at vessel positions.
- ~15 magnetic probes (B_pol).

Document positions in `geometry/sensors.py` as a serializable dataclass.

---

## 9. Baselines

Every claim is measured against at least one of:

| Baseline | Implementation | What it tests |
|---|---|---|
| Trivial mean predictor | constant `ȳ` | sanity floor |
| Classical EFIT-style LS | FreeGS' `reconstruct()` if available, else custom Picard | non-ML floor |
| Deterministic FNO/DeepONet | `models/deeponet.py` | "fast surrogate, no UQ" |
| Deep ensemble (`E=10`) | `models/ensemble.py` | "fast surrogate, ensemble UQ" (EFIT-Prime analog) |
| MAP + Laplace | `inference/map_laplace.py` | cheap Bayesian, Gaussian-approx |
| Surrogate-MCMC (no delayed acceptance) | DINO + MALA | shows DA matters |
| Full-PDE HMC | `inference/hmc_gold.py` | gold standard, slow |

---

## 10. Experiment catalog

Each row is one runnable script in `experiments/`. Number them so dependencies are clear.

| # | Script | Inputs | Outputs | Gate |
|---|---|---|---|---|
| 01 | FreeGS smoke test | machine config | passing equilibrium PNG, `ψ.npz` | none |
| 02 | Dataset generation | param sampler config | `D_train_main`, manifests | G0 |
| 03 | Solov'ev analytic validation | toy params | residuals, FD-checked gradients | G0 |
| 04 | Deterministic FNO/DeepONet baseline | `D_train_main` | trained model + held-out errors | G1 |
| 05 | Deep ensemble | (04) × 10 seeds | ensemble + UQ metrics | G1 |
| 06 | DINO training | `D_train_main` (with Jacobians) | DINO checkpoint + Jacobian-error report | G2 |
| 07 | MAP + Laplace inversion | DINO, `D_test_id` | posterior approxes + timing | G2 |
| 08 | Full-PDE HMC reference | `D_hmc_gold` cases | gold posteriors | G3 prep |
| 09 | Delayed-acceptance MCMC | DINO + FreeGS | full posterior + diagnostics | G3 |
| 10 | SBC + coverage | (09) + reference (08) | calibration curves | G3 |
| 11 | PDE-corrected refinement | (09) outputs | residual histograms, rejection rate | G3 |
| 12 | OOD stress tests | shifted-prior data | degradation curves | G3 |
| 13 | Multiplicity: toy demo | `D_multi_toy` | bimodal posterior figs | G4 (phase 4 only) |
| 14 | Multiplicity: FreeGS multi-solution | constructed regime | branch posteriors + sensor ablation | G4 |
| 15 | Multiplicity: MAST-U (stretch) | reproduce Pentland | realistic multi-branch UQ | G4 stretch |
| 16 | Paper figures | all of above | final preprint figures | none |

---

## 11. Evaluation metrics

### 11.1 Reconstruction accuracy

- Relative L² error in `ψ(R,Z)`: `‖ψ̂ − ψ_true‖₂ / ‖ψ_true‖₂`.
- LCFS / boundary overlap (Jaccard / Hausdorff).
- Magnetic axis (R₀, Z₀) error.
- q-profile relative error (only if MSE diagnostics included).

### 11.2 Physics fidelity

- GS residual `‖Δ*ψ̂ − RHS(ψ̂; θ̂)‖_{L²} / ‖Δ*ψ̂‖_{L²}` for every posterior sample.
- Acceptance rate of PDE-correction gate (target ≥ 90%).

### 11.3 Inverse / UQ quality

- **SBC rank statistics**: KS test for uniformity over a held-out prior-predictive set (≥200 cases).
- **Coverage** at 50%, 80%, 95% credible intervals; deviation from nominal ≤ 3%.
- **CRPS / log-score** on derived quantities (axis position, stored energy, separatrix area).
- **Posterior MMD** vs HMC gold standard on `D_hmc_gold` cases.
- **Mode recovery rate** (multiplicity chapter): fraction of multimodal cases for which both modes are recovered.

### 11.4 Efficiency

- Wall-clock per posterior sample (MAP, DA-MCMC, gold HMC).
- Number of full-FreeGS solves per accepted sample (target ≪ 1 for DA-MCMC).
- DINO inference latency.

### 11.5 Robustness

- Sensor-dropout sweep: random subset retained, measure posterior-coverage degradation.
- Noise sweep: `σ_rel ∈ {0.5%, 1%, 2%, 5%}`.
- OOD-prior sweep: shifted `c_p`, `c_F` distributions; degradation in coverage + CRPS.

---

## 12. Phase-by-phase plan + gates

Calendar starts **2026-06-01**. Gates are hard go/no-go. If a gate fails, follow the pre-committed fallback before continuing.

### Phase 0 — Foundation (months 1–2, Jun–Jul 2026)

- Set up repo, env, conventions.
- FreeGS smoke test.
- Implement Solov'ev analytic forward + verify GS residual.
- Define sensor + noise + parameter modules.
- Generate `D_smoke`, `D_solovev`.
- Validate `jacobian.py` against finite differences (`tests/test_jacobian.py`).

**Gate G0 (end of M2).** All of: (i) FreeGS reproducibly generates equilibria; (ii) forward observables match by-hand calculation on Solov'ev to `< 1e-6`; (iii) Jacobian FD-test passes to `< 1e-4`. If any fail, do **not** proceed to data generation.

### Phase 1 — Deterministic baselines (months 2–4, Jul–Sep 2026)

- Generate `D_train_main`, `D_val`, `D_test_id`.
- Train FNO/DeepONet baseline; report held-out errors.
- Train deep ensemble (10 seeds).
- Implement classical EFIT-style point-estimate baseline.

**Gate G1 (end of M4).** Deterministic surrogate beats classical baseline on held-out reconstruction accuracy by a meaningful margin (target: 2× lower L² error or 3× faster at equal accuracy). If fail → simplify parameterization, regenerate, retry once. If still fail → pivot to "calibration study of ensembles" thesis (smaller, still publishable).

### Phase 2 — DINO surrogate (months 3–6, Aug–Nov 2026, overlapping)

- Compute Jacobians for `D_train_main` (forward AD where possible, FD fallback).
- Active-subspaces / randomized-SVD compression.
- DINO architecture + training (dual head: output + low-rank Jacobian).
- Compare against deterministic surrogate on output AND Jacobian metrics.

**Gate G2 (end of M6).** DINO matches or beats the FNO baseline at output accuracy AND achieves Jacobian-subspace cosine similarity ≥ 0.95 on held-out data. If output match but Jacobian fails → still proceed but downgrade to "operator-learning for Bayesian inversion without explicit derivative supervision" framing (closer to Idea A).

### Phase 3 — Bayesian inversion + calibration (months 6–9, Nov 2026 – Feb 2027)

- MAP + Laplace pipeline.
- Full-PDE HMC reference on `D_hmc_gold`.
- Delayed-acceptance MCMC.
- SBC, coverage, CRPS evaluation.
- PDE-corrected refinement gate.
- OOD stress tests.

**Gate G3 (end of M9).** Delayed-acceptance MCMC posterior passes SBC (KS p > 0.05) and 95%-CI coverage within ±3%, on at least 80% of test cases. PDE-correction acceptance ≥ 90%. If fail → fall back to MAP+Laplace as the headline; SBC story still publishable on the Laplace approximation.

**At this gate the core thesis (Claims C1–C3, C5) is banked.**

### Phase 4 — Multiplicity chapter (months 7–10, Dec 2026 – Mar 2027, overlapping)

- Construct toy multimodal regime; demonstrate bimodal posterior.
- Single-mode failure demonstration.
- Parallel tempering / multi-start MAP recovers all modes.
- Identifiability map vs sensor subset and noise.
- *Stretch:* Pentland MAST-U reproduction.

**Gate G4 (end of M10).** Multimodal posterior reconstructed in toy + simple-FreeGS regime; single-mode methods demonstrably fail in measurable way. If fail → cut chapter, ship core thesis only. No remorse.

### Phase 5 — Writing + dissemination (months 10–12, Mar–May 2027)

- Workshop preprint (NeurIPS ML4PS deadline late Sep typically, so a Spring workshop instead, or an arXiv-only preprint).
- Thesis chapters; figures finalized.
- Journal submission target: *SIAM/UQ* or *Inverse Problems*.

---

## 13. Risk register

| Risk | Probability | Impact | Mitigation / fallback |
|---|---|---|---|
| FreeGS unstable on chosen geometry | low | high | Switch to fixed-boundary JAX solver for core; use FreeGS only for stretch. |
| Jacobian computation too expensive | medium | medium | Use FD with small `d`; or precompute once and cache. |
| DINO doesn't outperform plain FNO | medium | medium | Pivot framing to "operator learning for Bayesian inversion" (lose C1, keep C2–C5). |
| Delayed-acceptance MCMC unstable | medium | high | Fall back to MAP + Laplace; reframe headline. |
| Calibration fails on synthetic | low | catastrophic | Diagnose noise/prior/surrogate misspecification; the diagnosis itself is publishable. |
| Multiplicity regime hard to construct | medium | low (chapter is fenced) | Cut chapter; bank core. |
| Pentland reproduction infeasible | medium | low | Use simpler constructed multi-solution regime only. |
| Compute budget exhausted | low | medium | Reduce N_train; use lab workstation. |
| Bui-Thanh unavailable as advisor | low | high | Burby as backup; framing pivots toward structure preservation. |
| Scooped on amortized GS Bayesian inversion | low-medium | medium | Front-load arXiv preprint at end of Phase 3. |

---

## 14. Deliverables

| Deliverable | Month | Form |
|---|---|---|
| Reproducible benchmark code | M4 | GitHub repo, MIT license |
| Deterministic-baseline report | M4 | internal markdown + figures |
| DINO checkpoint + Jacobian report | M6 | internal report |
| Workshop preprint (core) | M9 | arXiv + workshop submission |
| Multiplicity chapter draft | M10 | internal draft |
| Journal submission | M11 | SIAM/UQ or Inverse Problems |
| Senior thesis manuscript | M12 | bound thesis |
| Public benchmark release | M12 | Zenodo DOI |

---

## 15. Reading list

Priority order. *Bold* = essential.

### Foundational

1. **O'Leary-Roseberry, Villa, Chen, Ghattas — "Derivative-informed neural operators."** arXiv:2206.10745 + 2304.07599. *The methodological core.*
2. **Bui-Thanh, Ghattas et al — Bayesian inverse problems for PDEs.** Any recent review by the Oden group.
3. **EFIT documentation** (Lao, Ferron, et al). Originals: Lao 1985, *Nuclear Fusion*. Modern: OMFIT EFIT module docs.
4. **FreeGS docs** + Dudson 2019 description paper.
5. **Pentland et al — Multiple free-boundary GS solutions in MAST-U.** *Plasma Physics and Controlled Fusion* 2024.

### Operator learning

6. Li et al — FNO. arXiv:2010.08895.
7. Lu et al — DeepONet. *Nat. Mach. Intell.* 2021.
8. Wang, Wang, Perdikaris — Physics-informed DeepONet. arXiv:2103.10974.

### Bayesian inversion machinery

9. Christen & Fox — delayed-acceptance MH. *J. Comp. Graph. Stat.* 2005.
10. Stuart — Bayesian inverse problems intro (Acta Numerica 2010).
11. Cui, Law, Marzouk — Dimension-independent likelihood-informed MCMC.
12. Talts, Betancourt et al — Simulation-based calibration. arXiv:1804.06788.

### Fusion-SciML competitors / context

13. EFITNN (HL-3). arXiv:2405.11221.
14. EFIT-mini. arXiv:2503.05674.
15. PINN/PINO for GS — 2024–2025 papers.
16. Romero & Svensson — TCV diagnostic optimization (for the OED stretch).

### Multimodal sampling

17. Swendsen-Wang / parallel tempering reviews.
18. Pompe et al — jumping algorithms for multimodal posteriors.

---

## 16. Outreach plan

### 16.1 Bui-Thanh outreach (target: month 1)

5-sentence email pitching:

> *Senior thesis pitch: derivative-informed neural-operator surrogate for the Grad-Shafranov parameter-to-observable map, coupled with delayed-acceptance MCMC and a PDE-corrected refinement gate, evaluated on simulation-based calibration and coverage against an HMC gold standard. Fenced final chapter on multiplicity-aware inference in the Pentland-style multi-solution regime. Twelve-month timeline, synthetic data via FreeGS, primary publication target SIAM/UQ. The methodology mirrors the DINO + Bayesian-inversion line directly; the multiplicity chapter is the differentiator. Would you be open to a 30-minute conversation about scope and supervision?*

### 16.2 Burby outreach (target: month 1)

Shorter, framing-light:

> *Senior thesis topic at the intersection of Bayesian inverse problems and tokamak equilibrium. Lead methodology is derivative-informed operator learning for the GS parameter-to-observable map; I'd value your input on the PDE-correction step and any structure-preservation angles I should fold in. Would a brief meeting be possible?*

### 16.3 Internal coordination

- Settle primary advisor by **end of month 1**.
- Confirm compute access (lab GPU) by **end of month 1**.
- Lock dataset spec by **end of month 2** (no re-architecting after that).

---

## 17. Glossary

| Term | Meaning |
|---|---|
| **GS** | Grad-Shafranov equation. |
| **ψ** | Poloidal flux function, the primary unknown. |
| **p(ψ), F(ψ)** | Free profile functions: pressure and toroidal-field function. |
| **Δ\*** | Grad-Shafranov operator (weighted Laplacian in cylindrical coordinates). |
| **EFIT** | Classical least-squares GS reconstruction code. |
| **EFIT-Prime / EFITNN / EFIT-mini** | Recent ML competitors; primarily deterministic. |
| **FreeGS** | Open-source free-boundary GS solver in Python. |
| **DINO** | Derivative-informed neural operator (O'Leary-Roseberry et al.). |
| **DA-MCMC** | Delayed-acceptance MCMC. |
| **SBC** | Simulation-based calibration (Talts et al.). |
| **CRPS** | Continuous ranked probability score. |
| **LCFS** | Last closed flux surface (plasma boundary). |
| **Multiplicity / branching** | Existence of multiple distinct equilibria for the same coil currents (Pentland et al.). |
| **Parallel tempering** | Replica-exchange MCMC for multimodal targets. |
| **MAP + Laplace** | Maximum a posteriori estimate plus Gaussian posterior approximation at the mode. |
| **Active subspaces** | Low-dim subspace capturing leading sensitivity directions of a map. |

---

## 18. Instructions for Claude Code

**Read this section before starting any new session.**

### 18.1 What this repo is

A 12-month senior thesis implementation, not a production codebase. Prioritize:
1. **Reproducibility** — every result must be re-runnable with one command.
2. **Mathematical correctness** — verify gradients with FD; verify forward maps against analytic Solov'ev.
3. **Calibrated UQ** — that is the thesis. Speed alone is not the thesis.

### 18.2 What you should and shouldn't do

**Do:**
- Default to JAX + Equinox.
- Write FD-tests for any new gradient/Jacobian code.
- Match the conventions in [§7](#7-coding-conventions).
- Reuse existing modules; don't fork a parallel implementation when extending is enough.
- Ask before changing the parameterization, sensor inventory, or noise model.
- Ask before adding a new dependency.

**Don't:**
- Don't introduce PyTorch unless forced by an unsupported model architecture.
- Don't refactor working code "for cleanliness" without a concrete need.
- Don't add abstraction layers for hypothetical future flexibility.
- Don't change the directory layout in [§6](#6-repo-architecture) without explicit user approval.
- Don't run multi-hour MCMC jobs without a clear gate-aligned reason.
- Don't write code that silently passes the FD-test by short-circuiting; the FD-test must FAIL when the gradient is wrong.

### 18.3 Each session

At session start, expect the user to point you at a specific gate or experiment script (e.g., `exp06_dino_training.py`). Confirm which phase / gate you are in; check the corresponding success criteria in [§11](#11-evaluation-metrics); only then begin work.

When done, summarize what was completed, which gate criteria are met, and what's next.

### 18.4 Sacred truths

- **Calibration is the headline. Speed is the cherry.**
- **The FD-test for gradients is non-negotiable.**
- **Phase-1 core (G0–G3) must finish before Phase 4 starts.**
- **If the multiplicity chapter slips, ship without it.**

---

*End of thesis spec. Version 0.1, 2026-06-01.*
