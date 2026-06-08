"""Cross-cutting utilities: PRNG hygiene, IO, logging."""

from thesis_gs.utils.seeds import key_chain, split_key
from thesis_gs.utils.io import save_npz, load_npz, save_json, load_json, write_manifest

__all__ = [
    "key_chain",
    "split_key",
    "save_npz",
    "load_npz",
    "save_json",
    "load_json",
    "write_manifest",
]
