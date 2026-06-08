"""exp03 — Solov'ev analytic validation (Phase 0).

Goal: build the Cerfon-Freidberg analytic equilibrium, confirm its GS residual is
~machine-epsilon, and confirm the forward observables match a by-hand calculation
to < 1e-6.
Gate contribution: G0-(ii) forward observables match Solov'ev to < 1e-6.

Run:
    python experiments/exp03_solovev_validation.py seed=0 out_dir=runs/solovev

STATUS: STUB. Depends on geometry.solovev + forward.observables + solver.residual.
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig, OmegaConf

from thesis_gs.utils.io import write_manifest
from thesis_gs.utils.logging import get_logger

log = get_logger("exp03")


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    out_dir = hydra.core.hydra_config.HydraConfig.get().run.dir
    write_manifest(out_dir, config=OmegaConf.to_container(cfg, resolve=True), seed=cfg.seed)
    log.info("exp03 Solov'ev validation — machine=%s", cfg.data.machine)

    raise NotImplementedError(
        "Gate-G0 (exp03): construct Solov'ev equilibrium, assert GS residual ~ eps, "
        "assert observe(psi) matches analytic observables to < 1e-6. Report both."
    )


if __name__ == "__main__":
    main()
