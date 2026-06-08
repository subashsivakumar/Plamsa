"""GS solvers and differentiation: FreeGS wrapper, JAX fixed-boundary, residual, Jacobian."""

from thesis_gs.solver.residual import delta_star, gs_residual
from thesis_gs.solver.jacobian import fd_jacobian

__all__ = ["delta_star", "gs_residual", "fd_jacobian"]
