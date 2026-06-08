# experiments/

One runnable script per gate (THESIS_SPEC.md §10). Each reads a Hydra config from
`configs/`, writes a `manifest.json`, and never overwrites a results dir.

## Status

Only the Phase-0 scripts exist as scaffolding stubs so far. Later-phase scripts
(exp04–exp16) are created when their phase begins, to avoid premature stubs.

| # | Script | Phase | Gate | Status |
|---|---|---|---|---|
| 01 | `exp01_freegs_smoke.py` | 0 | G0 | stub |
| 02 | `exp02_dataset_generation.py` | 0/1 | G0/G1 | stub |
| 03 | `exp03_solovev_validation.py` | 0 | G0 | stub |
| 04 | `exp04_fno_baseline.py` | 1 | G1 | not created |
| 05 | `exp05_deep_ensemble.py` | 1 | G1 | not created |
| 06 | `exp06_dino_training.py` | 2 | G2 | not created |
| 07 | `exp07_map_laplace.py` | 3 | G2/G3 | not created |
| 08 | `exp08_hmc_gold_reference.py` | 3 | G3 | not created |
| 09 | `exp09_delayed_acceptance.py` | 3 | G3 | not created |
| 10 | `exp10_sbc_coverage.py` | 3 | G3 | not created |
| 11 | `exp11_pde_correction.py` | 3 | G3 | not created |
| 12 | `exp12_ood_stress.py` | 3 | G3 | not created |
| 13 | `exp13_multiplicity_toy.py` | 4 | G4 | not created |
| 14 | `exp14_multiplicity_freegs.py` | 4 | G4 | not created |
| 15 | `exp15_multiplicity_mastu.py` | 4 | G4 stretch | not created |
| 16 | `exp16_paper_figures.py` | 5 | — | not created |

## Convention

```bash
python experiments/exp01_freegs_smoke.py seed=0 out_dir=runs/smoke
```

`seed` and `out_dir` are Hydra config keys (override as `key=value`). Outputs land
in `${out_dir}/<job>/<timestamp>/`.
