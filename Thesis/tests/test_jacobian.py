"""FD-Jacobian tests — the non-negotiable gradient checks (CLAUDE.md, THESIS_SPEC.md §7.4).

These exercise the *machinery* (``fd_jacobian`` vs ``ad_jacobian`` on a known map) and,
critically, prove the FD-test has teeth: it must DISAGREE with a deliberately wrong
gradient. The forward-map (G) Jacobian check lands here once ``observe`` is implemented.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from thesis_gs.solver.jacobian import ad_jacobian, adjoint_jacobian, fd_jacobian


def _fn(theta):
    # R^3 -> R^3 with a known analytic Jacobian.
    t0, t1, t2 = theta[0], theta[1], theta[2]
    return jnp.array([t0**2 + t1, jnp.sin(t2), t0 * t2])


def _analytic_jac(theta):
    t0, t1, t2 = float(theta[0]), float(theta[1]), float(theta[2])
    return np.array(
        [
            [2 * t0, 1.0, 0.0],
            [0.0, 0.0, np.cos(t2)],
            [t2, 0.0, t0],
        ]
    )


def test_fd_jacobian_matches_analytic():
    theta = np.array([1.3, -0.7, 0.4])
    J = fd_jacobian(_fn, theta)
    assert J.shape == (3, 3)
    assert np.allclose(J, _analytic_jac(theta), atol=1e-5)


def test_ad_matches_fd():
    theta = jnp.array([1.3, -0.7, 0.4])
    J_ad = np.asarray(ad_jacobian(_fn, theta))
    J_fd = fd_jacobian(_fn, np.asarray(theta))
    assert np.allclose(J_ad, J_fd, atol=1e-5)


def test_fd_test_has_teeth():
    # A wrong analytic Jacobian must be CAUGHT (FD disagrees). If this ever passes
    # silently, the FD-test is worthless. See CLAUDE.md "math discipline".
    theta = np.array([1.3, -0.7, 0.4])
    J = fd_jacobian(_fn, theta)
    wrong = _analytic_jac(theta).copy()
    wrong[0, 0] += 0.5  # corrupt one entry
    assert not np.allclose(J, wrong, atol=1e-5)


def test_adjoint_jacobian_is_stub():
    with pytest.raises(NotImplementedError):
        adjoint_jacobian()
