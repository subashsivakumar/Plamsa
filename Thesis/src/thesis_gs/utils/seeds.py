"""PRNG hygiene. Pass keys explicitly; never read a global RNG (CLAUDE.md)."""

from __future__ import annotations

from collections.abc import Iterator

import jax


def split_key(key: jax.Array, n: int = 2) -> tuple[jax.Array, ...]:
    """Split ``key`` into ``n`` independent subkeys.

    Args:
        key: a ``jax.random.PRNGKey``.
        n: number of subkeys to produce.

    Returns:
        Tuple of ``n`` subkeys.
    """
    return tuple(jax.random.split(key, n))


def key_chain(seed: int) -> Iterator[jax.Array]:
    """Yield an unbounded stream of independent subkeys from an integer ``seed``.

    Usage::

        keys = key_chain(0)
        k1 = next(keys); k2 = next(keys)

    Each ``next`` consumes the carry and returns a fresh subkey, so consecutive
    draws are independent and the whole stream is deterministic in ``seed``.
    """
    carry = jax.random.PRNGKey(seed)
    while True:
        carry, subkey = jax.random.split(carry)
        yield subkey
