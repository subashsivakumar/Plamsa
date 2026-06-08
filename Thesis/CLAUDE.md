# CLAUDE.md — Coding conventions for the thesis-gs repo

You are working in a senior-thesis SciML repo. **The master spec is `THESIS_SPEC_FINAL.md`**. Read it before starting any new session. This file is the always-on summary of how to write code here.

**Quick summary:** Free-boundary GS reconstruction ψ(R,Z) from sparse diagnostics using neural operators (DeepONet, FNO, optional DINO) with Bayesian inference and UQ. Compare architectures, validate against HMC gold standard.

## Core rule

**Calibration is the headline. Speed is the cherry. The FD-test for gradients is non-negotiable.**

## Stack

- **JAX-first.** Use NumPy/SciPy for non-NN numerics. Use PyTorch only if a library has no JAX equivalent.
- **NN modules**: Equinox.
- **MCMC**: BlackJAX.
- **Probabilistic models**: NumPyro if it helps; otherwise plain JAX.
- **Optim**: Optax for gradient; SciPy or JAXopt for L-BFGS.
- **Config**: Hydra; every experiment script reads a YAML.
- **Storage**: NPZ for arrays, HDF5 if large/structured, JSON for metadata.
- **Plots**: matplotlib only.

## Conventions

- Type hints on every public function. Use `jaxtyping` for shape-aware annotations where it adds clarity.
- Pure functions where possible. Pass `jax.random.PRNGKey` explicitly. Never read a global RNG.
- `ψ` arrays always shape `(N_R, N_Z)` with axis order `(R, Z)`. Batched: leading batch dim.
- `θ` is 1-D `(d,)`. `y` is 1-D `(m,)`. Document units in docstrings.
- One module per concept. No god-files. Mirror structure under `tests/`.
- Docstrings: brief, state inputs/outputs/units. Inline comments only for non-obvious *why*. No restating what the code does.

## Math discipline

- **Every new gradient or Jacobian gets an FD-test.** The test must fail when the gradient is wrong (verify this by deliberately breaking it once during dev).
- Verify forward operators against Solov'ev analytic equilibria before using them in surrogate training.
- GS residual `‖Δ*ψ − RHS‖_{L²} / ‖Δ*ψ‖_{L²}` is the universal physics sanity check. Use it.

## Reproducibility

- Every experiment script accepts `--seed` and `--out-dir`.
- Write a `manifest.json` with git SHA, config hash, seed, library versions, dataset hash.
- Never overwrite a results dir; append a timestamp suffix.
- Datasets are content-hashed; manifest CSV tracks which experiments consumed which version.

## What to do, what not to do

**Do:**
- Reuse existing modules; extend rather than fork.
- Match the directory layout in `THESIS_SPEC.md §6` exactly.
- Ask before changing the parameterization, sensor inventory, noise model, or adding a dependency.
- At session start, confirm which gate / experiment script the user is targeting; check success criteria in `THESIS_SPEC.md §11`.

**Don't:**
- Don't introduce PyTorch unless forced.
- Don't refactor working code without a concrete need.
- Don't add abstractions for hypothetical future flexibility.
- Don't change directory layout without explicit approval.
- Don't run multi-hour MCMC without a clear gate-aligned reason.
- Don't write code that silently passes the FD-test by short-circuiting.
- Don't reuse old code if it requires significant changes; better to write fresh JAX code from scratch. Use old projects only for physics logic, test patterns, and reference.

## Using memory

- **Paper summaries:** All papers you've read are indexed in memory (under `paper_*.md`). Use these summaries when designing experiments or choosing baselines; cite them as guidance.
- **Previous projects:** Memory holds context on the fixed-boundary and free-boundary old projects (phases, results, lessons learned). Use these **only for context and physics insight**, not for code reuse. Old code was NumPy-based; write new JAX code cleanly rather than porting.
- **Reading constraints:** The memory notes that you've read all of Kianmehr–Ghattas; don't suggest deep-reading function-space BIP papers — KS suffices for the thesis scope.

## Phase reminder

- **Phases 0–3 (G0–G3)** = core thesis. Must finish before Phase 4.
- **Phase 4** = multiplicity chapter. Fenced. Cut without remorse if Phase 3 slips.
- **Phase 5** = writing. Begin no later than month 10.

## Session protocol

At session start:
1. Read or re-read `THESIS_SPEC.md`.
2. Confirm with the user which phase / gate / experiment script is active.
3. Check the success criteria in `THESIS_SPEC.md §11` for that phase.
4. Only then begin work.

At session end:
1. Summarize what was done.
2. State which gate criteria are now met.
3. State what's next.
