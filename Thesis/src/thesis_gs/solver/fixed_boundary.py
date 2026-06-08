"""JAX fixed-boundary Grad-Shafranov solver (THESIS_SPEC.md §4.1 "Forward AD").

A clean, JAX-traceable fixed-boundary solver is the preferred Jacobian route for the
core thesis: it makes ``ad_jacobian`` (forward-mode AD) exact and cheap, avoiding
finite-difference cost through FreeGS.

Plan (implemented at Gate G0 / early Phase 2):
  - Discretize ``Delta*`` on the (R, Z) grid (5-point stencil, Dirichlet psi=0 on the
    fixed boundary).
  - Picard / Newton iteration on ``Delta* psi = -mu0 R^2 p'(psi_hat) - FF'(psi_hat)``,
    re-normalizing ``psi_hat`` from the running (psi_axis, psi_bdy) each sweep.
  - Solve the linear system each iteration with a JAX-compatible solver so the whole
    map is differentiable end to end (use ``jax.scipy.linalg`` / implicit-diff via the
    fixed-point condition rather than unrolling).

STATUS: STUB.
"""

from __future__ import annotations

from jaxtyping import Array, Float

from thesis_gs.forward.params import GSParams


def solve_fixed_boundary(
    params: GSParams,
    R: Float[Array, " n_r"],
    Z: Float[Array, " n_z"],
    *,
    max_iter: int = 100,
    tol: float = 1.0e-8,
) -> Float[Array, "n_r n_z"]:
    """Solve fixed-boundary GS for ``params`` on the (R, Z) grid, returning ``psi``.

    STATUS: STUB (Gate G0 / Phase 2). See module docstring for the discretization
    and the differentiability requirement (implicit-diff at the fixed point).
    """
    raise NotImplementedError(
        "Implement the JAX fixed-boundary GS solver with implicit-diff so ad_jacobian "
        "is exact. See module docstring."
    )
