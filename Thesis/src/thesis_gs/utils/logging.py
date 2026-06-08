"""Logging helpers: stdlib logger + structured JSONL run logs (THESIS_SPEC.md §7.1)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_CONFIGURED = False


def get_logger(name: str = "thesis_gs", level: int = logging.INFO) -> logging.Logger:
    """Return a configured stdlib logger (idempotent across calls)."""
    global _CONFIGURED
    if not _CONFIGURED:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        _CONFIGURED = True
    return logging.getLogger(name)


class JsonlLogger:
    """Append structured records to ``<run_dir>/run.jsonl``.

    One JSON object per line; each record is timestamped. Use for metrics that a
    later analysis script will parse (loss curves, gate checks, timings).
    """

    def __init__(self, run_dir: str | Path, filename: str = "run.jsonl") -> None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        self.path = run_dir / filename

    def log(self, **record: Any) -> None:
        """Append one record."""
        record = {"t": datetime.now(timezone.utc).isoformat(), **record}
        with self.path.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")
