# Thesis Spec v4 — GS-NOIR: Neural Operator Inversion of Grad-Shafranov

**Version:** 4 (complete pivot from v3 DINO-Bayes).  
**Date:** 2026-06-01.  
**Status:** ACTIVE.

**Working title:** *Neural Operator Inversion of the Grad-Shafranov Equation: Full-Field Flux Reconstruction from Sparse Diagnostics with Calibrated Uncertainty.*

**Shorthand:** GS-NOIR.

**One-sentence claim:** A neural operator trained on synthetic Grad-Shafranov forward models learns to invert sparse noisy magnetic diagnostics to recover the hidden full-field poloidal flux ψ(R,Z), with honest calibrated uncertainty. A two-phase design (fixed-boundary toy model, free-boundary realistic) cleanly separates method validation from physics application.

---

## Table of contents

1. [Problem & motivation](#1-problem--motivation)
2. [Headline claims](#2-headline-claims)
3. [Mathematical setup](#3-mathematical-setup)
4. [Methodology](#4-methodology)
5. [Two-phase experimental design](#5-two-phase-experimental-design)
6. [Repo architecture](#6-repo-architecture)
7. [Coding conventions](#7-coding-conventions)
8. [Datasets](#8-datasets)
9. [Architectures & baselines](#9-architectures--baselines)
10. [Experiment catalog](#10-experiment-catalog)
11. [Evaluation metrics](#11-evaluation-metrics)
12. [Phase-by-phase plan + gates](#12-phase-by-phase-plan--gates)
13. [Risk register](#13-risk-register)
14. [Deliverables](#14-deliverables)
15. [Instructions for Claude Code](#15-instructions-for-claude-code)

---

## 1. Problem & motivation

### The classical problem

Tokamak equilibrium reconstruction is the inverse problem: given sparse, noisy magnetic diagnostic measurements from sensors around the vessel, recover the hidden poloidal flux field ψ(R,Z) and infer the free profile functions p(ψ), F(ψ).

**Classical approach (EFIT, ~1985):**
- Solve the GS equation with guessed p', F' via Picard iteration
- Minimize misfit between computed and observed diagnostics
- Output: point estimate of ψ and profiles
- No uncertainty quantification

**Recent ML approaches (2023–2026):**
- Train neural networks on synthetic GS data
- Fast point estimates (EFITNN, Lao EFIT-AI)
- Still no honest uncertainty quantification
- Architecture unclear (MLP vs DeepONet vs FNO?)

### The gap this thesis closes

**Central question:** Can a neural operator learn to invert the GS equation from sparse diagnostics, with calibrated uncertainty, and which architecture is best?

**Why this matters:**
1. **Diagnostics are sparse and noisy** → many equilibria fit the data equally well → uncertainty is real, not optional
2. **Practitioners want ψ(R,Z), not parameters** → inverse full-field approach is more natural than parameter inference
3. **Architecture question is open** → MLP? DeepONet? FNO? Which learns the inverse map best?
4. **Calibration is untested** → can you prove the NN's uncertainty estimates are honest?

### Out of scope

- Real device data (synthetic only)
- Transport, turbulence, kinetics
- New plasma physics
- New NN architectures (we apply and compare, don't invent)
- Full free-boundary control loop (fixed-boundary core, free-boundary extension)

---

## 2. Headline claims

The thesis will demonstrate (in priority order):

**C1.** Neural operator (DeepONet or ensemble) learns the inverse map (y, I_coil, geometry) → ψ(R,Z) on fixed-boundary geometry with L² field error and LCFS error below classical baselines.

**C2.** The same method extends to free-boundary (with I_coil as input) and recovers the same architecture ranking, validating Phase 1 findings on the harder problem.

**C3.** A calibrated uncertainty representation (deep ensemble or mean+variance output) produces credible intervals on ψ that pass coverage tests and SBC analogs on function spaces.

**C4.** PDE-corrected refinement (final FreeGS solve) improves fidelity: sampled fields have GS residual below threshold with ≥90% acceptance rate.

**C5.** *(Fenced.)* On a controlled multimodal regime, multiplicity-aware inference (ensemble + mode detection) recovers multiple equilibria where single-point methods fail.

Each of C1–C4 is publishable. C5 is bonus.

---

## 3. Mathematical setup

### 3.1 The forward model (data generation)

Given equilibrium parameters θ and geometry, solve the free-boundary GS equation to produce the full flux field, then sample synthetic diagnostics:

```
(θ, I_coil, geometry) 
  → [GS solver: Δ*ψ = -μ₀ R² p'(ψ) - FF'(ψ)]
  → ψ(R,Z) ∈ ℝ^{N_R × N_Z}
  → [Diagnostic operator H: sample fields + compute B_R, B_Z, ψ at sensor locations]
  → y_clean = H(ψ) ∈ ℝ^m
  → [Add noise η ~ N(0, Σ)]
  → y_diag = y_clean + η
```

**θ parameters (used only to generate training data):**
- Coefficients c_p ∈ ℝ^{N_p} for p'(ψ̂) (Legendre basis, N_p ≈ 4–6)
- Coefficients c_F ∈ ℝ^{N_F} for FF'(ψ̂) (Legendre basis, N_F ≈ 4–6)
- Plasma current I_p or similar constraint

**Observation operator H(ψ):**
```
y = [B_R(x_1), …, B_R(x_{m_B}) | B_Z(x_1), …, B_Z(x_{m_B}) | ψ(x_ℓ_1), … | Rogowski/flux-loop data]
```

m ≈ 30–60 total measurements.

**Noise model:** Heteroscedastic Gaussian,
```
σ_i = σ_rel · |y_i| + σ_abs,i,    σ_rel ≈ 1–3%, small σ_abs floor
```

### 3.2 The inverse map (what the NN learns)

**Phase 1 (fixed-boundary):**
```
(y_diag, geometry) → ψ̂(R,Z)
```
Boundary: ψ = 0 at vessel wall (fixed LCFS).

**Phase 2 (free-boundary):**
```
(y_diag, I_coil, geometry) → ψ̂(R,Z)
```
Boundary: ψ determined by coil currents via external vacuum field.

**Probabilistic version (ideal):**
```
(y_diag, I_coil, geometry) → q_φ(ψ(R,Z) | y_diag, I_coil, geometry)
```

Implemented as:
- **Option A:** Output mean μ_ψ(R,Z) and variance σ²_ψ(R,Z) (diagonal covariance)
- **Option B:** Deep ensemble {ψ̂_k}_{k=1}^K; ensemble mean and spread
- **Option C:** Output low-rank posterior structure (advanced; Phase 3 optional)

### 3.3 Prior

**Over θ (implicit, for data generation):**
```
c_p, c_F ~ N(0, σ_c² I),    σ_c calibrated to produce physical equilibria
I_coil ~ Uniform[I_min, I_max]
I_p ~ Uniform[I_p,min, I_p,max]
```
Reject samples where GS solver fails.

**Over ψ (implicit in learning):**
Regularized by GS physics: only ψ from valid GS solutions are in the training set.

---

## 4. Methodology

### 4.1 Forward pass (training data generation)

For each training sample:
1. Sample θ, I_coil from prior
2. Solve GS (fixed or free-boundary) → ψ_true(R,Z)
3. Compute y_clean = H(ψ_true)
4. Add noise → y_diag = y_clean + η
5. Store (y_diag, I_coil, geometry, ψ_true) as training tuple

### 4.2 Neural operator architecture options

All map (y, I_coil, geometry) → ψ̂(R,Z).

**MLP baseline:**
- Concatenate [y; I_coil; geometry_features] → hidden layers → flattened ψ → reshape to (N_R, N_Z)
- Simplest, interpretable baseline
- No spatial inductive bias

**DeepONet:**
- Branch net: [y; I_coil; geometry] → latent vector
- Trunk net: grid location (R_i, Z_j) → local feature
- Output net: branch output ⊗ trunk output → ψ(R_i, Z_j)
- Can query ψ at arbitrary locations
- Better for full-field problems

**FNO (Fourier Neural Operator):**
- Fourier-space convolutions in spectral domain
- Assumes periodic or compactly-supported domain
- Works if domain is Cartesian; trickier for free-boundary
- Good for function-to-function learning

**Ensemble:**
- Train K independent architectures
- Ensemble mean and spread → uncertainty
- Most robust UQ method; no need for explicit variance output

### 4.3 Loss functions

**Deterministic (Phase 1):**
```
L = ‖ψ̂(y) - ψ_true‖²_{L²(domain)} + λ · ‖∇ψ̂ - ∇ψ_true‖²
```

Second term supervises gradients (aids physical fidelity).

**With Jacobian supervision (optional, if pursuing DINO):**
```
L = ‖ψ̂ - ψ_true‖² + λ · ‖∂ψ̂/∂y - ∂ψ_true/∂y‖_F²
```
Supervises ∂ψ/∂y (sensitivity of field to sensor changes).

Cost: requires adjoint or m forward solves per training step.

**Probabilistic (Phase 2+):**
```
L = -log q_φ(ψ_true | y, I_coil) + β · KL(q_φ ‖ p_0)
```
Variational lower bound on negative log-likelihood + regularization.

### 4.4 Uncertainty quantification

**Deep ensemble (recommended):**
- Train K networks independently (same arch, different seeds)
- For input (y, I_coil, G), get K outputs {ψ̂_k}
- Mean: μ = (1/K) Σ ψ̂_k
- Variance: σ² = (1/K) Σ (ψ̂_k - μ)²
- Interpret as approximate posterior: p(ψ | y, I_coil, G) ≈ Mixture of Delta functions at {ψ̂_k}

**Mean + variance output:**
- Single network outputs (μ_ψ, σ²_ψ) as two channels
- Simpler, faster, but less robust
- Loss: Gaussian NLL + regularization

### 4.5 PDE-corrected refinement

After obtaining ψ̂ from the NN:
1. Use ψ̂ as initial guess for final GS solve (fine grid, higher tolerance)
2. Compute GS residual: r(ψ̂) = ‖Δ*ψ̂ - RHS(ψ̂; θ̂)‖_{L²} / ‖Δ*ψ̂‖_{L²}
3. Reject ψ̂ if r > ε_threshold (e.g., ε = 0.01 or 1%)
4. Track acceptance rate (goal ≥ 90%)

Ensures all reported samples are true GS equilibria.

---

## 5. Two-phase experimental design

### Phase 1 (Fixed-boundary, toy model)

**Goal:** Validate the inverse-problem methodology cleanly.

**Setup:**
- Boundary: ψ = 0 at vessel wall (fixed LCFS)
- Inputs: (y_diag, geometry)
- No I_coil yet (coil-free problem)

**Experiments:**
- Dataset generation (D_train_main ~15k, D_val ~2k, D_test_id ~1k)
- Train MLP, DeepONet, FNO baselines (deterministic)
- Train deep ensemble (10 seeds)
- Metrics: L² error on ψ, LCFS Jaccard overlap, magnetic-axis error
- Optional: Jacobian accuracy if pursuing DINO loss

**Gate G1:** Which architecture (MLP, DeepONet, FNO) wins on validation? Ensemble beats single? Jacobians (if supervised) match FD?

### Phase 2 (Free-boundary, realistic)

**Goal:** Test whether Phase 1 findings (architecture ranking) transfer to harder physics.

**Setup:**
- Boundary: free (determined by I_coil)
- Inputs: (y_diag, I_coil, geometry)
- Same dataset size and metrics

**Experiments:**
- Repeat Phase 1 experiments on free-boundary geometry
- Compare architecture rankings with Phase 1
- Add I_coil parameter sensitivity

**Gate G2:** Do Phase 1 winners still win? Does architecture transfer apply?

### Phase 3 (Uncertainty quantification + calibration)

**Goal:** Demonstrate calibrated UQ on the best-performing architecture(s).

**Experiments:**
- Ensemble uncertainty: coverage tests on ψ fields
- Mean + variance: diagonal covariance coverage
- PDE-correction gate: residual histograms, acceptance rates ≥ 90%
- SBC analog (if definable on function spaces)
- Stress tests: noisy sensors, sensor dropout, OOD geometry

**Gate G3:** Does calibration pass? PDE correction ≥ 90% acceptance?

### Phase 4 (Multiplicity, fenced)

**Goal:** Demonstrate when the inverse problem admits multiple solutions.

**Experiments:**
- Construct toy multimodal regime (e.g., parameter range where GS has 2 stable fixed points)
- Show ensemble finds multiple modes; single-point method doesn't
- Sensor ablation: which sensor subsets distinguish modes?

**Gate G4:** Multiple modes detected and characterized?

**Fallback:** Cut without remorse if Phase 3 slips.

---

## 6. Repo architecture

```
thesis-gs/
├── README.md
├── THESIS_SPEC_v4_INVERSE_FULLFIELD.md       ← this document
├── CLAUDE.md
├── pyproject.toml
├── environment.yml
├── Makefile
│
├── data/
│   ├── README.md
│   ├── raw/                         # FreeGS outputs (gitignored)
│   ├── processed/                   # Training-ready NPZ
│   └── manifests/                   # Dataset pointers
│
├── configs/
│   ├── default.yaml
│   ├── data/
│   ├── model/
│   ├── inference/
│   └── experiment/
│
├── src/thesis_gs/
│   ├── __init__.py
│   ├── geometry/
│   │   ├── machines.py              # MAST-U, DIII-D, ITER templates
│   │   ├── sensors.py               # Flux loops, B probes, Rogowski
│   │   └── basis.py                 # Legendre/Chebyshev
│   │
│   ├── solver/
│   │   ├── freegs_wrap.py           # FreeGS wrapper
│   │   ├── fixed_boundary.py        # JAX fixed-boundary (Phase 1)
│   │   ├── residual.py              # GS residual for PDE correction
│   │   └── jacobian.py              # Forward AD for ∂ψ/∂y
│   │
│   ├── forward/
│   │   ├── params.py                # Profile parameterization
│   │   ├── observables.py           # H(ψ) operator
│   │   └── noise.py                 # Noise model
│   │
│   ├── models/
│   │   ├── mlp.py                   # MLP inverse operator
│   │   ├── deeponet.py              # DeepONet inverse operator
│   │   ├── fno.py                   # FNO inverse operator
│   │   ├── ensemble.py              # Ensemble wrapper
│   │   └── compress.py              # SVD, active subspaces
│   │
│   ├── inference/
│   │   ├── uncertainty.py           # Ensemble UQ, mean+var
│   │   ├── pde_correction.py        # PDE refinement gate
│   │   └── calibration.py           # Coverage, SBC analogs
│   │
│   └── utils/
│       ├── seeds.py
│       ├── logging.py
│       └── io.py
│
├── experiments/
│   ├── exp01_freegs_smoke.py
│   ├── exp02_dataset_generation.py
│   ├── exp03_solovev_validation.py
│   ├── exp04_mlp_inverse.py         ← Phase 1
│   ├── exp05_deeponet_inverse.py    ← Phase 1
│   ├── exp06_fno_inverse.py         ← Phase 1
│   ├── exp07_ensemble_uq.py         ← Phase 1
│   ├── exp08_phase2_freebd.py       ← Phase 2 (repeat 04–07)
│   ├── exp09_calibration.py         ← Phase 3
│   ├── exp10_pde_correction.py      ← Phase 3
│   ├── exp11_multiplicity_toy.py    ← Phase 4
│   └── exp12_paper_figures.py
│
├── tests/
│   ├── test_solver.py
│   ├── test_forward.py
│   ├── test_jacobian.py
│   ├── test_inverse_models.py
│   └── test_calibration.py
│
└── reports/
    ├── preprint/
    └── thesis/
```

---

## 7. Coding conventions

**Stack:**
- JAX-first for NN and derivatives
- NumPy/SciPy for numerics
- Equinox for NN modules
- Optax for optimization
- Hydra for configs
- Matplotlib for plots

**Code style:**
- Type hints everywhere
- Pure functions, explicit PRNG
- One module per concept
- Test every Jacobian (FD-verified)

**Reproducibility:**
- Every script: `--seed`, `--out-dir`
- Write `manifest.json` with git SHA, config hash, dataset hash
- No overwrites; timestamp-suffix results dirs

---

## 8. Datasets

**Sizes:**

| Name | N | Purpose |
|---|---|---|
| D_smoke | 100 | Smoke test |
| D_solovev | 1000 | Analytic validation |
| D_train_main (fixed) | 15 000 | Phase 1 training |
| D_train_main (free) | 15 000 | Phase 2 training |
| D_val | 2 000 | Model selection |
| D_test_id | 1 000 | In-distribution test |
| D_test_ood | 1 000 | OOD (shifted prior) |

**Format:**
Each dataset is a directory with:
- `meta.json` — config, seed, generator code SHA
- `theta.npz` — (N, d) parameters (training-data generation only)
- `y_diag.npz` — (N, m) noisy observables
- `psi.npz` — (N, N_R, N_Z) true flux fields
- `I_coil.npz` — (N, N_c) coil currents (Phase 2 only)
- `mask.npz` — (N,) bool, True if GS converged

---

## 9. Architectures & baselines

### Inverse map candidates

| Architecture | Input | Output | Notes |
|---|---|---|---|
| **MLP** | [y; I_coil] ∈ ℝ^{m+n} | ψ ∈ ℝ^{N_R×N_Z} | Baseline, no spatial bias |
| **DeepONet** | y via branch, (R,Z) via trunk | ψ(R,Z) | Can query arbitrary locations |
| **FNO** | Spectral conv on y-space | ψ via inverse FFT | Cartesian-grid friendly |
| **Ensemble** | Any of above, K seeds | Mean + variance | Best UQ, most robust |

### UQ representations

| Method | Output | Cost | Robustness |
|---|---|---|---|
| Ensemble (K=10) | {ψ̂_k}, then μ & σ² | High (10 networks) | Highest |
| Mean + variance | (μ_ψ, σ²_ψ) | Low (1 network) | Lower, needs good loss |
| Low-rank posterior | (μ, {u_j}, {λ_j}) | Medium | Advanced |

---

## 10. Experiment catalog

| # | Script | Phase | Input | Output | Gate |
|---|---|---|---|---|---|
| 01 | FreeGS smoke | 0 | machine config | passing solve, ψ.npz | — |
| 02 | Dataset gen (fixed) | 0 | prior sampler | D_train_main, D_val, D_test | G0 |
| 03 | Solov'ev valid | 0 | analytic formula | residuals, FD-check | G0 |
| 04 | MLP inverse | 1 | D_train | trained MLP, errors | G1 |
| 05 | DeepONet inverse | 1 | D_train | trained DeepONet, errors | G1 |
| 06 | FNO inverse | 1 | D_train | trained FNO, errors | G1 |
| 07 | Ensemble UQ | 1 | 10× seeds of best | ensemble stats | G1 |
| 08 | Dataset gen (free) | 2 | free-BD prior | D_train (free), D_val, D_test | — |
| 09 | Phase 2 repeat | 2 | D_train (free) | rank best arch again | G2 |
| 10 | Calibration | 3 | best ensemble | coverage, SBC | G3 |
| 11 | PDE correction | 3 | samples, GS refine | residuals, accept rate | G3 |
| 12 | Multiplicity toy | 4 | constructed regime | bimodal posterior, mode sep | G4 |
| 13 | Paper figures | — | all above | final preprint figures | — |

---

## 11. Evaluation metrics

### Phase 1–2: Accuracy

- **L² field error:** ‖ψ̂ - ψ_true‖₂ / ‖ψ_true‖₂
- **LCFS error:** Jaccard index, Hausdorff distance (boundary overlap)
- **Magnetic axis:** (R₀_err, Z₀_err) in meters
- **B-field error (optional):** BR, BZ pointwise error at probe locations
- **Jacobian error (if DINO):** ‖∂ψ̂/∂y - FD truth‖_F / ‖FD truth‖_F

### Phase 3: Calibration

- **Coverage:** Fraction of ψ_true within credible interval at 50%, 80%, 95% levels; target deviation ≤ 3%
- **SBC analog (if definable):** Rank histograms of ψ components; should be uniform
- **PDE residual:** ‖Δ*ψ̂ − RHS‖_{L²} / ‖Δ*ψ̂‖_{L²}; track histogram, target max <1%
- **Acceptance rate:** Fraction of samples passing PDE-correction gate; target ≥ 90%

### Phase 4: Multiplicity

- **Mode recovery rate:** Fraction of multimodal cases where ensemble finds both branches
- **Mode separation:** KL(p₁ ‖ p₂) or mode-distance metric
- **Sensor ablation:** Which sensor subsets still distinguish modes?

---

## 12. Phase-by-phase plan + gates

Calendar starts **2026-06-01**. 12-month timeline.

### Phase 0 — Foundation (Jun–Jul, 2 months)

- FreeGS smoke test
- Solov'ev analytic validation
- Sensor layout + noise model definition
- Dataset generation: D_smoke, D_solovev
- Jacobian FD-test infrastructure

**Gate G0 (end of M2, Jul 31):** 
- (i) FreeGS reproducibly solves and outputs ψ
- (ii) Observables match hand-calculation on Solov'ev to <1e-6
- (iii) Jacobian FD-test passes to <1e-4
- **Fallback:** Do not proceed to Phase 1

### Phase 1 — Fixed-boundary inverse (Jul–Oct, 4 months)

- Generate D_train_main, D_val, D_test_id (15k + 2k + 1k samples)
- Train MLP inverse baseline
- Train DeepONet inverse
- Train FNO inverse
- Ensemble (K=10 of winner)
- Metrics: L², LCFS, axis error, Jacobian (if DINO)

**Gate G1 (end of M4, Sep 30):**
- Which architecture (MLP, DeepONet, FNO) achieves lowest L² on D_test_id?
- Does ensemble beat single model?
- (Optional) Do Jacobians match FD?
- **Fallback:** Simplify geometry; retry. If still fail → pivot to deterministic reconstruction only (drop calibration story)

### Phase 2 — Free-boundary inverse (Aug–Nov, overlapping 4 months)

- Generate D_train_main (free), D_val, D_test_id (free)
- Repeat Phase 1 experiments on free-boundary
- Compare architecture rankings with Phase 1
- I_coil sensitivity analysis

**Gate G2 (end of M6, Nov 30):**
- Do Phase 1 architecture winners still win on free-boundary?
- Is ranking consistent?
- **Fallback:** Fixed-boundary is sufficient; Phase 2 becomes optional

### Phase 3 — Uncertainty + Calibration (Nov 2026 – Feb 2027, 4 months)

- Deep ensemble UQ on both fixed- and free-boundary
- Coverage tests (50%, 80%, 95% CI)
- PDE-correction refinement (final GS solve + residual check)
- OOD stress tests (sensor dropout, noise sweep, shifted prior)

**Gate G3 (end of M9, Feb 28):**
- Coverage at 95% level within ±3% of nominal
- PDE-correction acceptance ≥ 90%
- **Core thesis (C1–C4) is BANKED here.**
- **Fallback:** Deterministic reconstruction + PDE correction. Calibration story deferred or dropped; SBC not required.

### Phase 4 — Multiplicity (Dec 2026 – Mar 2027, fenced, 4 months)

- Construct toy 1-parameter family with 2 equilibria
- Show single-point reconstruction picks one; ensemble picks both
- Sensor ablation for multiplicity
- (Stretch) MAST-U or free-boundary multimodal regime

**Gate G4 (end of M10, Mar 31):**
- Bimodal posterior recovered in toy + simple regime
- Single-mode method demonstrably misses a branch
- **Fallback:** Cut chapter; ship core thesis

### Phase 5 — Writing (Mar–May 2027, 3 months)

- Thesis manuscript
- Preprint (arXiv)
- Journal submission (SIAM/UQ or Inverse Problems)

---

## 13. Risk register

| Risk | Prob | Impact | Mitigation |
|---|---|---|---|
| FreeGS unstable on free-boundary | med | high | Use fixed-boundary core; free-B is stretch |
| Jacobian (∂ψ/∂y) too expensive to supervise | med | med | Pursue deep ensemble instead; DINO is optional |
| Architecture comparison inconclusive | med | med | Interpret as "problem is architecture-robust" (still publishable) |
| Calibration fails (coverage bad) | low | high | Diagnose noise/prior/data mismatch; diagnosis itself publishable |
| Phase 2 (free-boundary) slips | med | low | Phase 1 alone is solid paper; proceed to Phase 3 on fixed-boundary |
| Multiplicity regime hard to construct | med | low | Phase 4 is fenced; cut without remorse |
| Compute budget exhausted | low | med | Reduce dataset size; use lab GPU |

---

## 14. Deliverables

| Deliverable | Month | Form |
|---|---|---|
| Reproducible Phase 0 code | M2 | GitHub repo, MIT license |
| Phase 1 architecture comparison report | M4 | internal markdown + figures |
| Phase 2 free-boundary validation | M6 | same |
| Phase 3 calibration study | M9 | internal draft |
| Workshop preprint (core) | M9 | arXiv + workshop submission |
| Multiplicity chapter (if Phase 4 passes) | M10 | internal draft |
| Senior thesis manuscript | M12 | bound thesis |
| Public benchmark + code release | M12 | Zenodo DOI, GitHub tags |

---

## 15. Instructions for Claude Code

### Sacred rules

1. **Calibration is the headline. Speed is the cherry.** Don't optimize speed at the cost of honest UQ.
2. **The FD-test for gradients is non-negotiable.** Every Jacobian must have a test that fails when the gradient is wrong.
3. **Phase 1 (fixed-boundary) must succeed before Phase 2.** If Phase 1 slips, Phase 2 is at risk.
4. **If Phase 3 slips, cut Phase 4 without remorse.** The multiplicity chapter is fenced.

### At session start

1. Read THESIS_SPEC_v4_INVERSE_FULLFIELD.md (this document)
2. Confirm which phase / gate / experiment script the user is targeting
3. Check the success criteria in §12 for that phase
4. Only then begin work

### At session end

1. Summarize what was done
2. State which gate criteria are now met
3. State what's next

### Code rules (same as CLAUDE.md)

- JAX-first
- Type hints everywhere
- Test every Jacobian (FD-verified)
- No code reuse from old projects unless trivial
- Write fresh, clean code
- Reproducibility: `--seed`, `--out-dir`, `manifest.json`

---

*End of thesis spec v4. Version 0.1, 2026-06-01.*