"""Profile bases for ``p'(psi_hat)`` and ``FF'(psi_hat)`` on ``psi_hat in [0, 1]``.

The default basis is the *shifted* Legendre family ``P_k(2*psi_hat - 1)``, which is
orthogonal on ``[0, 1]`` and well conditioned (unlike a raw monomial basis). The
design matrix ``B`` has shape ``(len(psi_hat), n)`` with columns ``P_0..P_{n-1}``;
a profile is then ``B @ coeffs``.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float


def _shifted_legendre_design(psi_hat: Float[Array, " k"], n: int) -> Float[Array, "k n"]:
    """Design matrix of shifted Legendre polynomials ``P_0..P_{n-1}`` on ``[0, 1]``.

    Uses the three-term recurrence ``(j+1) P_{j+1} = (2j+1) t P_j - j P_{j-1}`` with
    ``t = 2*psi_hat - 1``.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    t = 2.0 * jnp.asarray(psi_hat) - 1.0
    cols = [jnp.ones_like(t)]
    if n >= 2:
        cols.append(t)
    for j in range(1, n - 1):
        nxt = ((2 * j + 1) * t * cols[j] - j * cols[j - 1]) / (j + 1)
        cols.append(nxt)
    return jnp.stack(cols, axis=-1)


_BASES = {
    "legendre": _shifted_legendre_design,
}


def basis_design(
    psi_hat: Float[Array, " k"], n: int, basis: str = "legendre"
) -> Float[Array, "k n"]:
    """Return the ``(k, n)`` design matrix for ``basis`` evaluated at ``psi_hat``.

    Args:
        psi_hat: normalized flux values in ``[0, 1]``.
        n: number of basis functions (columns).
        basis: basis name; currently only ``"legendre"``.

    Returns:
        Design matrix ``B`` with ``B[:, k]`` the k-th basis function.
    """
    try:
        fn = _BASES[basis]
    except KeyError as e:
        raise ValueError(f"unknown basis {basis!r}; available: {sorted(_BASES)}") from e
    return fn(psi_hat, n)


def eval_profile(
    coeffs: Float[Array, " n"], psi_hat: Float[Array, " k"], basis: str = "legendre"
) -> Float[Array, " k"]:
    """Evaluate the profile ``sum_k coeffs[k] * B_k(psi_hat)``.

    Args:
        coeffs: basis coefficients, length ``n``.
        psi_hat: normalized flux values in ``[0, 1]``.
        basis: basis name.

    Returns:
        Profile values at ``psi_hat``.
    """
    B = basis_design(psi_hat, coeffs.shape[-1], basis=basis)
    return B @ coeffs
