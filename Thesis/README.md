# thesis-gs

Senior thesis: **Derivative-Informed Bayesian Equilibrium Reconstruction for the Grad-Shafranov Equation with Calibrated Uncertainty, PDE-Corrected Refinement, and Multiplicity-Aware Inference.**

Author: Subash Sivakumar.
Window: 2026-06 → 2027-05.

## Read these first

- `THESIS_SPEC.md` — the master spec. Problem, methodology, math, experiments, gates.
- `CLAUDE.md` — coding conventions for AI agents.

## Layout

See `THESIS_SPEC.md §6`. The key directories:

- `src/thesis_gs/` — library code.
- `experiments/` — one runnable script per gate / experiment.
- `tests/` — unit + FD-tests (gradient correctness is non-negotiable).
- `configs/` — Hydra YAMLs.
- `data/` — synthetic datasets (raw outputs gitignored).
- `reports/` — preprint + thesis source.

## Phase map

| Phase | Window | Output | Gate |
|---|---|---|---|
| 0 Foundation | M1–M2 | Solov'ev validation, FreeGS wrapper, FD-tested gradients | G0 |
| 1 Deterministic baselines | M2–M4 | FNO/DeepONet + deep ensemble | G1 |
| 2 DINO | M3–M6 | Derivative-informed surrogate | G2 |
| 3 Bayesian inversion | M6–M9 | DA-MCMC + SBC + PDE correction | G3 |
| 4 Multiplicity (fenced) | M7–M10 | Multimodal posteriors | G4 |
| 5 Writing | M10–M12 | Preprint + thesis | — |

## Setup

```bash
# env (TBD pyproject.toml)
mamba env create -f environment.yml
mamba activate thesis-gs
pip install -e .
```

Quick smoke test:

```bash
python experiments/exp01_freegs_smoke.py --seed 0 --out-dir runs/smoke
```

## Outputs

Every run writes to `runs/<exp>/<timestamp>/` with a `manifest.json` (git SHA, config hash, seed, dataset hash).

## License

MIT.
