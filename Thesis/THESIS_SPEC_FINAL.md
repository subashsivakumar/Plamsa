# Thesis Spec — Free-Boundary Full-Field GS Reconstruction with UQ

**Working title:** *Full-Field Tokamak Equilibrium Reconstruction from Sparse Diagnostics using Neural Operators and Bayesian Inference*

**One-sentence claim:** Neural operators (DeepONet, FNO) learn to map sparse noisy magnetic diagnostics to the full poloidal flux field ψ(R,Z) in free-boundary geometry, with calibrated uncertainty via Bayesian inference and comparison against HMC gold standard.

**Author:** Subash Sivakumar.  
**Timeline:** 12 months, June 2026 → May 2027.

---

## Overview

**What you're doing:**

1. **Generate synthetic data:** FreeGS solves for ψ(R,Z) given parameters and coil currents
2. **Observe:** Sample magnetic diagnostics (B_R, B_Z, flux loops, etc.)
3. **Learn neural operators:** DeepONet, FNO map (y_obs, I_coil, geometry) → ψ(R,Z)
4. **Do Bayesian inference:** Given y_obs, infer p(ψ | y_obs) using the neural operator
5. **Get UQ:** Posterior samples, credible intervals, uncertainty maps on ψ
6. **Compare:** Which architecture works best? How does uncertainty compare to HMC gold standard?

---

## Key design decisions (you decide)

### Architecture comparison

Compare these on the same data:

| Architecture | Why try it | Notes |
|---|---|---|
| **DeepONet** | Branch-trunk structure; interpretable; can query ψ anywhere | Start here |
| **FNO / U-FNO** | Spectral efficiency; handles Cartesian grids well | Try second |
| **DINO (optional)** | If time: supervise ∂ψ/∂y sensitivities | Enhancement, not required |

### Bayesian inference approach

**Simple path (recommended):**
- Learn deterministic ψ̂ from (y, I_coil, geometry)
- Ensemble UQ: train K networks, use spread as uncertainty
- MAP estimate: max-a-posteriori on (noisy) sensor data
- Coverage tests: credible intervals on ψ

**If you want to go deeper:**
- Bayesian inversion: p(θ | y_obs) where θ are free parameters
- Pushforward: map parameter posterior to ψ posterior
- Requires more machinery; optional

### Uncertainty quantification

**Primary:** Deep ensemble (K=5–10 independent networks)
- Fast: just run them all, take mean & variance
- Robust: works for any architecture
- Metrics: field uncertainty σ_ψ(R,Z), LCFS uncertainty, credible interval coverage

**Optional:** Variance output head
- Single network outputs (μ_ψ, σ²_ψ)
- Faster inference, but less robust

**Reference:** HMC on true FreeGS (small subset) for calibration check

---

## Phases

### Phase 0: Foundation (Jun–Jul, 2 months)

- Solov'ev analytic validation
- FreeGS smoke test on free-boundary geometry
- Define sensor layout (flux loops, B-probes, Rogowski)
- Noise model
- Generate training data: θ → ψ → y_diag

**Gate G0:** FreeGS works, data pipeline runs, Jacobian FD-test passes

### Phase 1: Neural operator training (Jul–Sep, 3 months)

- Generate D_train (~15k samples), D_val, D_test
- Train DeepONet baseline
- Train FNO
- Optional: MLP as baseline
- Metrics: L² error on ψ, B-field error, LCFS error

**Gate G1:** Which architecture (DeepONet vs FNO) has lower validation error?

### Phase 2: Ensemble UQ (Sep–Oct, 2 months)

- Train K=10 networks (best architecture from Phase 1)
- Compute ensemble mean μ_ψ and variance σ²_ψ
- Visualize uncertainty maps
- Compare against single-network variance output (if you try it)

**Gate G2:** Ensemble uncertainty is sensible (high where you expect it)?

### Phase 3: Bayesian inference + calibration (Oct–Dec, 3 months)

- MAP estimation: given y_obs, find max-a-posteriori ψ̂
- HMC gold standard: run HMC on true FreeGS for held-out test cases
- Coverage tests: do ensemble credible intervals contain truth?
- Noise sweep: how does uncertainty scale with noise level?
- Sensor ablation: drop sensors, measure posterior degradation

**Gate G3:** Coverage at 95% level within ±3% of nominal?

### Phase 4: Optional DINO + free-boundary extension (Nov–Jan, if time)

- Compute ∂ψ/∂y sensitivities (finite-difference or adjoint)
- Add DINO loss to best architecture
- Repeat Phase 1–3 on extended free-boundary geometry
- Compare: does DINO improve UQ?

**Gate G4:** DINO ψ sensitivities match FD truth to acceptable tolerance?

### Phase 5: Multiplicity + writing (Jan–May, 5 months)

- Explore if multiple ψ exist for same y (usually no, but check)
- Write thesis
- Prepare figures and preprint

---

## What you're NOT doing

- ❌ Inventing new architectures (apply existing DeepONet, FNO)
- ❌ Real experimental data (synthetic FreeGS only)
- ❌ Transport/turbulence physics
- ❌ Full control-loop feedback
- ❌ Deep theory on identifiability (just measure posterior variance)

---

## Success criteria

**By end of Phase 3 (core thesis):**

✅ DeepONet or FNO accurately reconstructs ψ(R,Z) from sparse noisy sensors  
✅ Ensemble produces honest uncertainty (coverage test passes)  
✅ LCFS, magnetic axis, and field uncertainties are well-calibrated  
✅ Posterior variance peaks in regions you expect (sparse sensor blind spots)  

**If Phase 4 works:**

✅ DINO improves sensitivity accuracy (∂ψ/∂y closer to truth)  
✅ Free-boundary geometry doesn't break the method  

---

## Experiments (in order)

1. **Solov'ev validation** — Analytic test case
2. **FreeGS pipeline** — Data generation, noise, sensors
3. **DeepONet training** — Architecture 1
4. **FNO training** — Architecture 2
5. **Architecture comparison** — Which is better on held-out data?
6. **Ensemble UQ** — Train K networks, compute mean/variance
7. **MAP + HMC** — Bayesian inference, gold-standard comparison
8. **Coverage tests** — Do credible intervals work?
9. **Noise sweep** — How does UQ degrade with more noise?
10. **Sensor ablation** — Drop sensors, measure posterior spread
11. *(Optional)* **DINO supervision** — Add Jacobian loss
12. **Free-boundary variant** — Repeat 3–10 on harder geometry

---

## Metrics

**Reconstruction accuracy:**
- L² field error: ‖ψ̂ − ψ_true‖₂ / ‖ψ_true‖₂
- B-field error: ‖B_R̂ − B_R‖, ‖B_Ẑ − B_Z‖
- LCFS error: boundary Jaccard overlap
- Magnetic axis: (R_axis, Z_axis) error in meters

**Uncertainty quality:**
- 50%, 80%, 95% credible interval coverage (target: within ±3% of nominal)
- Posterior variance σ_ψ(R,Z) — should be high where sensors can't see
- CRPS / log-score on test set

**Efficiency:**
- Time per inference (goal: <100 ms for ensemble of K=10)
- Number of solver calls (goal: 0 during inference, use only for dataset generation)

---

## Repo structure

```
thesis-gs/
├── THESIS_SPEC_FINAL.md
├── CLAUDE.md
├── data/
│   ├── raw/              # FreeGS outputs
│   └── processed/        # Training NPZ files
├── configs/              # Hydra YAML
├── src/thesis_gs/
│   ├── geometry/         # Machines, sensors
│   ├── solver/           # FreeGS wrapper, residuals
│   ├── forward/          # Diagnostics, noise
│   ├── models/           # DeepONet, FNO, ensemble
│   ├── inference/        # MAP, HMC, calibration
│   └── utils/
├── experiments/          # One script per phase
└── tests/                # Jacobian FD-tests, etc.
```

---

## Stack

- **JAX** + Equinox (neural networks)
- **FreeGS** (GS solver)
- **NumPy/SciPy** (numerics)
- **Optax** (optimization)
- **BlackJAX** (MCMC if you do HMC)
- **Matplotlib** (plots)
- **Hydra** (configs)

---

## Timeline (aggressive but doable)

| Month | Phase | Key deliverable |
|---|---|---|
| Jun | 0 | FreeGS + data pipeline working |
| Jul | 1 | DeepONet trained on 15k samples |
| Aug | 1 | FNO trained, compared |
| Sep | 2 | Ensemble (K=10) trained |
| Oct | 3 | Coverage tests pass, HMC baseline done |
| Nov | 3 | Noise/sensor sweeps complete |
| Dec | 4 | *(optional)* DINO supervision attempted |
| Jan | 4 | *(optional)* Free-boundary variant started |
| Feb–May | 5 | Writing, final figures, thesis |

---

## Fallbacks

- **If FreeGS is unstable:** Use fixed-boundary solver as the core geometry
- **If DINO is too expensive:** Skip it; ensemble UQ is sufficient
- **If HMC is slow:** Use MAP only; still a valid Bayesian study
- **If free-boundary slips:** Do Phase 0–3 on fixed-boundary; it's a clean result

---

## The claim (simple version)

> We show that neural operators (DeepONet, FNO) can reconstruct the full poloidal flux field from sparse noisy tokamak diagnostics with calibrated uncertainty, validated against HMC sampling on the true physics.

That's it. Clean, doable, publishable.

---

*End of spec. Version 1.0, 2026-06-01.*
