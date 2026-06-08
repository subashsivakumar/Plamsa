"""Jacobians of the forward map ``G: R^d -> R^m`` (THESIS_SPEC.md §4.1, §7.4).

Three routes, matching the spec:
  - ``fd_jacobian``      central finite differences. The *reference* the FD-test
                         checks against; deliberately AD-independent (plain NumPy).
  - ``ad_jacobian``      forward-mode autodiff (``jax.jacfwd``) for any JAX-traceable
                         forward map (e.g. the fixed-boundary solver).
  - ``adjoint_jacobian`` adjoint/sensitivity route for the FreeGS path (STUB, G0+).

SACRED RULE (CLAUDE.md): every gradient/Jacobian gets an FD-test, and that test
must FAIL when the gradient is wrong. ``fd_jacobian`` is the trusted oracle.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import numpy as np
from jaxtyping import Array, Float

ArrayLike = np.ndarray | Float[Array, " ..."]


def fd_jacobian(
    fn: Callable[[np.ndarray], ArrayLike],
    theta: ArrayLike,
    eps: float = 1.0e-6,
) -> np.ndarray:
    """Central-difference Jacobian ``J[i, k] = d fn_i / d theta_k``.

    Step size is relative: ``h_k = eps * max(1, |theta_k|)``. This is the reference
    used to validate AD/adjoint Jacobians; keep it dependency-light and obvious.

    Args:
        fn: forward map ``R^d -> R^m`` (returns array-like).
        theta: evaluation point, shape ``(d,)``.
        eps: relative step size.

    Returns:
        Jacobian as a NumPy array of shape ``(m, d)``.
    """
    theta = np.asarray(theta, dtype=float)
    d = theta.shape[0]
    f0 = np.asarray(fn(theta), dtype=float).ravel()
    m = f0.shape[0]
    J = np.zeros((m, d), dtype=float)
    for k in range(d):
        h = eps * max(1.0, abs(theta[k]))
        tp = theta.copy()
        tm = theta.copy()
        tp[k] += h
        tm[k] -= h
        fp = np.asarray(fn(tp), dtype=float).ravel()
        fm = np.asarray(fn(tm), dtype=float).ravel()
        J[:, k] = (fp - fm) / (2.0 * h)
    return J


def ad_jacobian(
    fn: Callable[[Float[Array, " d"]], Float[Array, " m"]],
    theta: Float[Array, " d"],
) -> Float[Array, "m d"]:
    """Forward-mode autodiff Jacobian of a JAX-traceable ``fn`` at ``theta``.

    Suitable for the JAX fixed-boundary solver path. Not usable through FreeGS
    (which is not JAX-traceable) — use :func:`adjoint_jacobian` there.
    """
    return jax.jacfwd(fn)(theta)


def adjoint_jacobian(*args, **kwargs):  # noqa: ANN001, ANN201
    """Adjoint/sensitivity Jacobian for the FreeGS forward path.

    STATUS: STUB (Gate G0+). Implement once the FreeGS wrapper exposes the linearized
    GS operator, or fall back to :func:`fd_jacobian` for small ``d``.
    """
    raise NotImplementedError(
        "Implement the FreeGS adjoint/sensitivity Jacobian, or use fd_jacobian for small d."
    )
