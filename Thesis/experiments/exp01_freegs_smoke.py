"""exp01 — FreeGS smoke test (Phase 0).

Goal: reproducibly produce a single converged equilibrium and save psi + a PNG.
Gate contribution: G0-(i) FreeGS reproducibly generates equilibria.

Run:
    python experiments/exp01_freegs_smoke.py seed=0 out_dir=runs/smoke

STATUS: STUB. Fill in once thesis_gs.solver.freegs_wrap.solve_equilibrium lands.
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig, OmegaConf

from thesis_gs.utils.io import write_manifest
from thesis_gs.utils.logging import get_logger

log = get_logger("exp01")


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    out_dir = hydra.core.hydra_config.HydraConfig.get().run.dir
    write_manifest(out_dir, config=OmegaConf.to_container(cfg, resolve=True), seed=cfg.seed)
    log.info("exp01 smoke test — machine=%s, seed=%d", cfg.data.machine, cfg.seed)

    raise NotImplementedError(
        "Gate-G0 (exp01): build the machine, solve one equilibrium via "
        "solve_equilibrium(...), save psi.npz + an equilibrium PNG to out_dir."
    )


if __name__ == "__main__":
    main()
