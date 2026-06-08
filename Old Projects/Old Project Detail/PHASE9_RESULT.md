# Phase 9 — Forward-Surrogate Bake-Off Result

**Primary surrogate:** **PCE** (sparse adaptive polynomial chaos expansion).
**Backup:** MLP (3×64 tanh, JAX/Equinox + Adam, 3 restarts).

**Run:** see `Forward Surrogate/artifacts/latest.json` for the full audit
record (timestamp, every random seed, package versions, CPU info, git-SHA,
the active threshold values, and both MetricsBundle dumps).

**Updated:** Tier 1 upgrades applied (larger 11,000-sample pilot, cached
PCE gradient polynomials, analytic PCE Sobol replacing Saltelli MC,
Saltelli truth at n_base=2048).  All headline criteria improved; PCE is
now production-ready for Phase 10 NUTS.

## How the verdict was reached

| Criterion | PCE | MLP |
|---|---|---|
| (a) lower test RMSE | **3.84 × 10⁻⁴** | 8.49 × 10⁻⁴ |
| (b) ≥10× below σ_med (7.00 × 10⁻³) | **✅** rmse / σ_med = 5.5% | ❌ 12.1% |
| (c1) max J col-norm rel-err ≤ 5% | **✅** 0.96% | ❌ 5.37% |
| (c2) Fisher eigvalue ordering preserved | **✅** | ✅ |
| (c3) max stiff principal angle ≤ 5° | **✅** 0.51° | ✅ 2.86° |
| **Qualified** | **YES** | NO (fails b and c1, just barely) |

PCE is the **only qualified candidate**; MLP misses (b) and (c1) — the latter
by 0.37 percentage points.  By the pre-registered decision rule, PCE is the
primary surrogate.

## Pre-registered hypotheses

| | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| **H1** | G is smooth over the prior support | **Confirmed** | PCE at degree 8 (q-norm 0.6, Hermite-on-N(0,1)) reaches train RMSE 8.0 × 10⁻⁵ and test RMSE 3.8 × 10⁻⁴ — i.e. excellent smooth-polynomial fit. |
| **H2** | Low-order θ-interactions dominate G | **Mixed** | At 11,000 samples LARS keeps 3,165 / 4,832 (≈ 66%) basis terms across the 32 sensors — *more* active terms than at 3,700 samples (where it kept ~48%). More data lets LARS confidently include more terms; the map is smooth but not extremely sparse at degree 8. |
| **H3** | At least one surrogate reaches ≥10× below σ_med | **Confirmed** | PCE held-out RMSE 3.84 × 10⁻⁴ vs σ_med = 7.00 × 10⁻³ → **~18× below noise floor**. MLP achieves 8.5 × 10⁻⁴ ≈ 8× below — just misses criterion (b). |

## Numbers at a glance (Tier 1)

| | PCE | MLP |
|---|---|---|
| held-out RMSE | 3.84 × 10⁻⁴ | 8.49 × 10⁻⁴ |
| RMSE / σ_med | **5.5%** | 12.1% |
| max per-sensor RMSE / σ | **5.6%** | 11.6% |
| max J col-norm rel-err | **0.96%** | 5.37% |
| stiff Fisher principal angle (max) | **0.51°** | 2.86° |
| Sobol L1 vs Saltelli (first-order) | **0.38** | 0.39 |
| Sobol L1 vs Saltelli (total) | **0.005** | 0.024 |
| sec / predict | 1.84 × 10⁻³ | 8.45 × 10⁻⁴ |
| sec / jacobian | 4.32 × 10⁻² | **7.39 × 10⁻³** |
| edge-of-prior (Mahalanobis 5%) RMSE | 1.79 × 10⁻³ | 3.50 × 10⁻³ |
| edge RMSE / σ_med | 0.256 | 0.499 |
| train RMSE | 8.0 × 10⁻⁵ | 5.4 × 10⁻⁴ |
| LOO/CV RMSE (PCE) | 1.0 × 10⁻⁴ | — |
| val RMSE (MLP) | — | 5.6 × 10⁻⁴ |
| fit time | 17 s | 99 s |
| active-term sparsity (PCE) | 65.5% | — |
| restart spread (MLP) | — | 4.71 / 4.93 / 5.47 × 10⁻³ (normalised) |

PCE wins predictive accuracy, Jacobian fidelity, **and** the stiff-subspace
Fisher comparison.  MLP's Jacobian per call (7.4 ms) remains faster than
PCE's (43 ms) because chaospy's polynomial evaluation has per-call overhead
relative to JIT-compiled MLP — but PCE's 43 ms is well within the affordable
range for Phase 10 NUTS (~1 h/chain at K=5, 10⁵ gradient calls).

## Tier 1 before/after — what the optimisations bought

| Metric | Original (3,700 samples, n_sobol=256, no PCE caches) | Tier 1 (11,000 samples, n_sobol=2,048, cached + analytic) | Improvement |
|---|---|---|---|
| PCE J col-norm max | 3.45% | **0.96%** | 3.6× better |
| PCE Fisher stiff angle (max) | 0.84° | **0.51°** | 1.6× better |
| PCE sec / jacobian | 0.42 s | **0.043 s** | 10× faster |
| PCE Sobol L1 (first-order) | 2.82 | **0.38** | 7× tighter |
| PCE Sobol L1 (total) | 2.80 | **0.005** | 560× tighter |
| MLP rmse_overall | 1.09 × 10⁻³ | 8.49 × 10⁻⁴ | 22% tighter |
| MLP J col-norm max | 8.43% | 5.37% | 36% tighter (still ↛ qualifying) |
| PCE edge RMSE / σ_med | 1.96 | 0.256 | **7.7× tighter** ← bigger dataset fixed this |
| MLP edge RMSE / σ_med | — | 0.499 | new (in-band) |

**Edge-of-prior is now in-band for PCE**: 0.256 × σ_med means the surrogate
remains valid on the prior tail.  This was the main concern in the
original run.

**Jacobian speed is now Phase-10-affordable**: 43 ms/call × 10⁵ NUTS
steps/chain × 4 chains ≈ 5 hours total.  At the original 420 ms, it would
have been 2 days.

**Sobol numbers now mean something**: the previous L1 of 2.8 was dominated
by Saltelli MC noise at n_base=256.  With n_base=2,048 and analytic PCE
Sobol, the surrogate-truth comparison has signal-to-noise on the order of
the actual approximation error.

## Caveats remaining

1. **MLP still misses qualification by a hair** — fails (b) at 12.1% vs
   the 10% target, and fails (c1) at 5.37% vs the 5% target.  At ~30,000+
   training samples the MLP would likely qualify; the architecture and
   training recipe seem sound, just under-trained.
2. **PCE Jacobian speed is "Good", not "Excellent."**  43 ms/call is
   acceptable for Phase 10 but a clear gap vs MLP's 7 ms.  A further
   optimisation (caching JAX-compatible polynomial-eval kernels, or
   re-exporting the chaospy polynomial coefficients to a custom NumPy
   loop) could close this gap.  Not needed for Phase 9 closure.
3. **Sobol L1 = 0.38 on first-order indices** is still measurably above
   zero — partly residual Saltelli MC noise even at n_base=2,048,
   partly genuine PCE Sobol bias from the q-norm truncation discarding
   small high-order interaction terms.  The total-order Sobol L1 = 0.005
   (560× better than the original) suggests the truncation discards
   harmless terms, not load-bearing ones.

## Resolution notes (recorded in the artifact)

- Strategy doc says "Legendre basis (Gaussian prior after
  reparameterization)". **Resolved to Hermite-on-N(0,1)** since
  Hermite is the orthogonal family for the standard-normal measure;
  Legendre is correct for a uniform measure.  Documented in
  `forward_surrogate/pce.py` and in the artifact `notes` field.
- Mahalanobis-ball edge definition (sign-off issue 5): outer 5% of the
  prior mass via χ²_K(0.95); independent of K, exact Gaussian quantile.
- Stiff subspace τ = 1 × 10⁻⁴ in `decision.py` (sign-off issue C).
- 60/20/20 split; PCE consumes train ∪ val with internal LarsCV; MLP
  keeps val for restart selection — documented asymmetry.
- Tier 1 (n=11,000 pilot, cached gradient polynomials, analytic PCE
  Sobol, n_sobol=2,048) applied as a post-hoc upgrade.  Decision rule
  unchanged; verdict same; metrics across the board improved.

## PCE variant sweep (post-hoc robustness check)

After the head-to-head result, the PCE candidate was swept over six
configurations to confirm the hyperparameter choice was the best
available within the locked PCE family.  The pre-registered decision
rule was NOT changed — this sweep only determines which PCE config
goes into the rule.

| Config | test RMSE | edge / σ_med-floor | J col-norm | stiff° | Qualified |
|---|---|---|---|---|---|
| **LARS-fixed (p=8, q=0.60)** | **3.73 × 10⁻⁴** | 1.96 | 3.5% | 0.84° | **✅** |
| LARS-fixed (p=6, q=0.45) | 9.40 × 10⁻⁴ | 4.20 | 10.1% | 3.78° | ❌ b,c1,c3 |
| LARS-fixed (p=10, q=0.60) | 6.12 × 10⁻⁴ | 3.27 | 3.5% | 1.41° | ✅ |
| **B-S adaptive (p≤8, q=0.60)** | 3.82 × 10⁻⁴ | 2.00 | **2.9%** | **0.72°** | ❌ c2 only |
| B-S adaptive (p≤10, q=0.60) | 1.04 × 10⁻³ | 5.72 | 2.4% | 1.43° | ❌ b |
| B-S adaptive (p≤6, q=0.45) | 2.41 × 10⁻³ | 8.35 | 21.9% | 15.67° | ❌ all |

(Sweep numbers are from the 3,700-sample original pilot.)

Take-aways:

1. **The original LARS-fixed (p=8, q=0.60) wins.**  It has the lowest
   edge-RMSE / noise-floor ratio (1.96) among the two qualified
   configs.  The choice is empirical, not assumed.
2. **B-S adaptive (p≤8) is *more* accurate on Jacobians** (2.9%
   col-norm and 0.72° stiff angle, both improvements over the baseline)
   but trips criterion (c2) — the integer stiff-dimension match
   between surrogate Fisher and true-solver Fisher.  With
   τ = 1 × 10⁻⁴ and rank-deficient Fisher matrices, the stiff/sloppy
   boundary is razor-thin; B-S's slightly different polynomial
   structure can flip a borderline eigenvalue across τ·λ_max.  This is
   a structural sensitivity of the (c2) criterion, not a B-S defect.
3. **Lower-degree variants underfit** (p=6, q=0.45 both modes); higher
   degree risks overfitting plus edge-tail blowup (B-S p≤10).
4. The proper Blatman–Sudret degree-wise adaptive scheme was
   implemented (replacing the LARS-on-fixed-basis approximation in the
   first run); the thesis can now honestly cite Blatman & Sudret 2011
   for the adaptive variant even though the head-to-head winner ended
   up being the simpler fixed-basis LARS.

## Where the outputs live

- `Forward Surrogate/artifacts/latest.json` — full machine-readable run
  record (current = Tier 1 result, written 2026-05-27 02:14).
- `Forward Surrogate/artifacts/phase9_run_20260527_002649.json` —
  original (pre-Tier-1) run, kept for the before/after comparison above.
- `Forward Surrogate/artifacts/pce/` and `…/mlp/` — saved surrogates
  (re-loadable via `PCESurrogate.load` / `MLPSurrogate.load`).
- `Plots, Graphs, Results/phase9_*.png` — five comparison figures.

## What feeds into Phase 10

PCE (LARS-fixed, p=8, q=0.6, with cached gradient polynomials) is the
surrogate that goes into the BlackJAX NUTS log-posterior.  Affordability:
~43 ms/Jacobian × 10⁵ NUTS steps/chain × 4 chains ≈ 5 h total per posterior.
MLP is kept as the documented backup and as the
smoothness/sparsity diagnostic for the basis-convergence sweep in Phase 11.
