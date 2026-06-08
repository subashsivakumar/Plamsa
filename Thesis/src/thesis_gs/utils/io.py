"""IO helpers: NPZ for arrays, JSON for metadata, plus run manifests.

Reproducibility rule (THESIS_SPEC.md §7.3): every experiment writes a
``manifest.json`` with git SHA, config hash, seed, library versions; results
directories are never overwritten.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def save_npz(path: str | Path, **arrays: Any) -> Path:
    """Save named arrays to a ``.npz`` file, creating parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Load all arrays from a ``.npz`` file into a dict."""
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def save_json(path: str | Path, obj: Any) -> Path:
    """Write ``obj`` as pretty JSON, creating parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str))
    return path


def load_json(path: str | Path) -> Any:
    """Read JSON from ``path``."""
    return json.loads(Path(path).read_text())


def config_hash(config: Any) -> str:
    """Stable short hash of a config (anything JSON-serializable)."""
    blob = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def _git_sha() -> str | None:
    """Current git commit SHA, or ``None`` if not in a git repo."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def write_manifest(
    out_dir: str | Path,
    *,
    config: Any,
    seed: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a ``manifest.json`` capturing provenance for one run.

    Args:
        out_dir: run directory (created if missing).
        config: the resolved experiment config (JSON-serializable).
        seed: the run seed.
        extra: optional extra fields (e.g. dataset hash).

    Returns:
        Path to the written manifest.
    """
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "config_hash": config_hash(config),
        "seed": seed,
        "python": sys.version.split()[0],
        "config": config,
    }
    if extra:
        manifest.update(extra)
    return save_json(Path(out_dir) / "manifest.json", manifest)
