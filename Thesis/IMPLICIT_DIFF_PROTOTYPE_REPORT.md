# Implicit Differentiation Prototype for FreeGS

**Date:** 2026-06-03  ·  **Machine:** Apple M1 Pro (8-core, 16 GB), macOS 13.0.1
**Stack:** Python 3.12.2, NumPy 2.4.0, SciPy 1.16.3, FreeGS 0.8.2 (patched `critical.py`). CPU only.
**Forward map:** ITER free boundary, frozen shape-controlled coils, 65×65 grid,
θ = (paxis, Ip, α_m, α_n) → y ∈ ℝ⁶⁴ (24 B_R + 24 B_Z + 16 flux sensors).

## Summary

- ✅ Wrapped FreeGS with implicit differentiation through its own Picard fixed
  point and computed the forward-model Jacobian `∂y/∂θ` without per-parameter
  re-solves.
- **Jacobian accuracy (rtol = 1e-8, n = 8):** median Frobenius rel. error
  **2.8e-6** (max 7.3e-6; target < 1e-5 ✅), including the near-null `paxis`/`Ip`
  "sloppy" columns.
- **Speed (rtol = 1e-8, n = 8):** median wall-clock ratio `t_implicit / t_fd` =
  **0.347** (≈ **2.9×** faster); **marginal** ratio (sharing the base solve) =
  **0.224** (≈ **4.5×** faster) vs. the 8-solve central-difference reference.
- **Conditioning:** Picard-map spectral radius ρ(∂M/∂ψ) ≈ **0.55**,
  cond(I − ∂M/∂ψ) ≈ **3.5** (well-conditioned).

> The "< 30 % wall-clock" target is **met on the marginal cost** (0.224 — the cost
> of adding a Jacobian to an equilibrium you have already solved, i.e. the
> dataset-generation scenario) and is **close on the total from-scratch cost**
> (0.347, ≈ 2.9× faster), which additionally pays the one-time forward solve. The
> margin is regime-dependent (see Key findings #1).

## Method

The forward map `F: θ → y` is defined implicitly by the converged Grad–Shafranov
equilibrium. FreeGS finds it by Picard iteration, so the converged flux `ψ*` is the
fixed point of a single Picard step `M` (one linear GS solve with the free-boundary
Green's-function condition):

```
ψ* = M(ψ*, θ)
(I − ∂M/∂ψ) · dψ*/dθ = ∂M/∂θ        (implicit function theorem)
dy/dθ = (∂y/∂ψ) · dψ*/dθ
```

Cost: **one** forward FreeGS solve for `ψ*`, then only *single* Picard-step
evaluations (≈ 1/2.6 of a warm full solve on ITER) to build the directional
derivatives `∂M/∂ψ · v` and `∂M/∂θ` by finite differences, a matrix-free linear
solve for `dψ*/dθ`, and a cheap observation-operator JVP for `dy/dψ`. The
reference `ForwardMap.jacobian` instead does `2·d = 8` **full** solves.

Two engineering decisions (documented in `src/thesis_gs/solver/implicit_diff.py`):

1. **No JAXopt in the hot path.** JAXopt's `implicit_diff` automates exactly this
   linear solve, but it needs the fixed-point residual to be **JAX-traceable** so it
   can take VJPs by autodiff. FreeGS is a black-box NumPy/SciPy solver (multigrid +
   critical-point root finding) and is not traceable. We implement the *identical*
   implicit function theorem explicitly, taking residual derivatives by finite
   differences on FreeGS's own Picard step. The mathematical content is the same;
   only the differentiation backend differs. (JAXopt is also not installed, and
   CLAUDE.md requires asking before adding a dependency.)

2. **Fixed-point linear solver, not GMRES.** Each `∂M/∂ψ · v` matvec is an FD
   directional derivative through FreeGS, whose critical-point search introduces
   small non-smoothness. GMRES stagnates at that matvec-noise floor — measured:
   **3 800+ non-converging iterations/column, 19 min, never reaching tol.** The
   stationary iteration `X ← (∂M/∂ψ) X + ∂M/∂θ` converges geometrically at the
   *same* contraction ρ(∂M/∂ψ) < 1 as the forward Picard solve and is noise-robust
   by construction (a stagnation watchdog stops it at the floor instead of
   thrashing).

## Validation results

ITER, 64 sensors, 65×65 grid. Implicit-diff Jacobian vs. `ForwardMap.jacobian`
(central differences, 8 full solves). Forward solves converged to `rtol`.

### Headline run — rtol = 1e-8, n = 8 samples (seed 1)

| # | err (Frobenius) | t_imp [s] | t_marginal [s] | t_fd [s] | ratio_total | ρ | cond | sens. iters |
|---|---|---|---|---|---|---|---|---|
| 0 | 7.29e-06 | 42.0 | 23.5 | 156.3 | 0.269 | 0.787 | 8.41 | 60 |
| 1 | 1.64e-06 | 14.8 | 9.6 | 43.1 | 0.343 | 0.492 | 2.94 | 23 |
| 2 | 1.77e-06 | 15.9 | 10.1 | 50.1 | 0.317 | 0.572 | 3.67 | 24 |
| 3 | 5.30e-06 | 27.7 | 18.3 | 73.7 | 0.376 | 0.526 | 3.22 | 39 |
| 4 | 3.54e-06 | 20.2 | 13.0 | 57.7 | 0.351 | 0.606 | 4.08 | 32 |
| 5 | 3.61e-06 | 31.5 | 18.9 | 100.0 | 0.315 | 0.714 | 6.00 | 44 |
| 6 | 2.11e-06 | 17.7 | 11.7 | 48.6 | 0.364 | 0.529 | 3.24 | 27 |
| 7 | 1.45e-06 | 17.1 | 11.7 | 43.1 | 0.395 | 0.495 | 2.96 | 27 |

**Medians:** Frobenius rel. err **2.8e-6** · ratio_total **0.347** · ratio_marginal
**0.224** · ρ **0.55** · cond **3.46** · sensitivity iters **30**. All 8 samples
converged; no warnings.
(`runs/implicit_diff_validation/2026-06-03_14-55-22/` — `results.json`,
`timing_comparison.png`, `manifest.json`.)

### Per-column accuracy (θ_ref = [1e5, 1.5e7, 1.0, 2.0], rtol = 1e-8)

| Column | ‖J_fd‖ | rel. err | note |
|---|---|---|---|
| paxis   | 9.54e-6 | 8.3e-7 | near-null "sloppy" direction (external field ≈ insensitive to pressure at fixed Ip) |
| Ip      | 5.20e-6 | 6.6e-7 | near-null at fixed coils |
| alpha_m | 6.50e0  | 3.3e-6 | resolvable |
| alpha_n | 4.05e0  | 4.4e-6 | resolvable |

The two near-null columns (magnitude ~1e-6 — six orders below the resolvable
`alpha` columns; the known sloppy directions) still agree to < 1e-6 relative:
implicit diff resolves them as cleanly as the stiff columns.

### Tolerance dependence (why rtol matters)

Accuracy is **solver-tolerance limited** — the FD *reference itself* is only as
accurate as the solve — and empirically tracks `error ≈ a few hundred × rtol`:

| rtol | Frobenius rel. err | ρ(∂M/∂ψ) | regime |
|---|---|---|---|
| 1e-9 | 5.1e-7 | 0.62 | exact agreement |
| 1e-8 | 3.6e-6 | 0.65 | **target met (< 1e-5)** |
| 1e-7 | 3.4e-5 | 0.56 | just above target |
| 5e-3 (dataset default) | 0.5 – 1.1 | **≥ 1** | both methods meaningless |

## Key findings

1. **Implicit diff computes `∂y/∂θ` in ≈ 35 % of the FD time (22 % marginal) at the
   tight tolerance accurate Jacobians require, and is *more* consistent.** The advantage
   is regime-dependent: it comes from FD paying `2·d` full solves while implicit diff
   pays one solve plus cheap single-step derivatives. When the forward solve is
   *cheap* (loose rtol, warm start → ~2–3 Picard iters), FD is already cheap and the
   margin shrinks; when accurate Jacobians demand a *tight* solve, FD becomes
   expensive (8 deep solves) and implicit diff wins clearly.

2. **Jacobian error vs. FD reference: median 2.8e-6 (max 7.3e-6) at rtol = 1e-8 —
   acceptable** (< 1e-5). At looser tolerances the *reference* is the limiting factor, not the
   implicit method; the implicit Jacobian differentiates the true fixed point and is
   arguably the cleaner of the two.

3. **The fixed point must be tightly converged.** At the dataset default rtol = 5e-3
   the Picard map is **not a contraction** (ρ ≥ 1, cond = ∞) and *both* FD and
   implicit Jacobians are meaningless (50–110 % disagreement between two noisy
   estimates). This is a property of the loosely-converged forward map, not of the
   differentiation method — a useful caveat for any future derivative-supervised
   training: **generate Jacobian labels from tightly-converged solves.**

4. **Conditioning is good where it matters.** At rtol = 1e-8, ρ(∂M/∂ψ) ≈ 0.56–0.65,
   so the sensitivity iteration converges in ~30–40 iterations and
   cond(I − ∂M/∂ψ) ≈ 3–5.

## Blockers / surprises

- **GMRES stagnation (solved).** Krylov solvers thrash against the FD-matvec noise
  floor (3 800+ iters). Replaced with the noise-robust fixed-point sensitivity
  iteration + stagnation watchdog. *Path to making GMRES viable later: an analytic
  Picard-step linearization (no FD, no critical-point re-search) would give smooth
  matvecs and a sparse, well-structured operator.*
- **Tolerance sensitivity (characterized).** The headline targets are only meaningful
  at tight rtol; documented above, not papered over.
- **`ForwardMap` location.** The task referenced `thesis_gs.solver.freegs_wrap`, which
  is still a Gate-G0 stub. The working `ForwardMap` lives in `free_boundary_gs`
  (the validated wrapper). The module imports the real one (with a path bootstrap
  mirroring the experiment scripts); a `tests/conftest.py` puts both packages on
  `sys.path` for a bare checkout.

## Next steps

- **If integrating into DIFNO derivative supervision:** generate Jacobian labels with
  tight forward solves (rtol ≤ 1e-8); implicit diff gives ~3× cheaper (≈4.5×
  marginal), consistent labels. This justifies turning on the DIFNO Jacobian head
  (`models/difno.py`).
- **To push speed further** (toward the d-independent ideal): replace the FD Picard
  matvec with an analytic linearization of `ConstrainPaxisIp.Jtor` + the GS operator,
  enabling a sparse direct factorization reused across the d RHS, and re-enabling
  GMRES with smooth matvecs.
- **Higher-d parameterizations** (e.g. the K-coefficient profile basis): the FD
  baseline scales as `2K` solves while implicit forward-sensitivity scales as `K`
  cheap solves and adjoint mode as `m` — the gap widens as K grows.

## How to reproduce

```bash
# Headline accuracy/timing study (writes results.json, timing_comparison.png, manifest.json)
python experiments/exp_implicit_diff_validation.py --n-samples 8 --rtol 1e-8 \
    --out-dir runs/implicit_diff_validation

# Production-regime negative control (shows the rtol=5e-3 breakdown)
python experiments/exp_implicit_diff_validation.py --n-samples 8 --rtol 5e-3 \
    --out-dir runs/implicit_diff_validation

# Tests (slow ones drive real FreeGS solves)
pytest tests/test_implicit_diff.py            # full
pytest tests/test_implicit_diff.py -m "not slow"   # fast subset
```
