"""exp02 — Dataset generation (Phase 0 -> Phase 1).

Goal: sample theta ~ prior, solve GS, evaluate observables + noise, and write a
versioned dataset directory (THESIS_SPEC.md §8.3). Produces D_smoke / D_solovev in
Phase 0 and D_train_main in Phase 1.
Gate contribution: G0 (datasets exist + reproducible).

Run:
    python experiments/exp02_dataset_generation.py data=mastu_smoke seed=0 out_dir=data/raw

STATUS: STUB. Depends on solve_equilibrium + observe + the prior.
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig, OmegaConf

from thesis_gs.utils.io import write_manifest
from thesis_gs.utils.logging import get_logger

log = get_logger("exp02")


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    out_dir = hydra.core.hydra_config.HydraConfig.get().run.dir
    write_manifest(out_dir, config=OmegaConf.to_container(cfg, resolve=True), seed=cfg.seed)
    log.info("exp02 dataset=%s, N=%d, seed=%d", cfg.data.name, cfg.data.n_samples, cfg.seed)

    raise NotImplementedError(
        "Gate-G0/G1 (exp02): sample theta ~ prior, solve, observe+noise, write "
        "theta/y/psi/jac/mask + meta.json to a content-hashed dataset dir."
    )


if __name__ == "__main__":
    main()
