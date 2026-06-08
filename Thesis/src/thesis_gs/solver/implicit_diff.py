"""Implicit differentiation through FreeGS via the implicit function theorem.

The free-boundary forward map ``F: theta -> y`` is defined *implicitly* by the
converged Grad-Shafranov equilibrium. FreeGS finds that equilibrium by Picard
iteration, so the converged flux ``psi*`` is the fixed point of a single Picard
step ``M``::

    psi* = M(psi*, theta)              (one Picard step = one linear GS solve)

Differentiating the fixed-point condition (the implicit function theorem) gives
the state sensitivity without re-solving the nonlinear problem per parameter::

    (I - dM/dpsi) dpsi*/dtheta = dM/dtheta
    dy/dtheta = (dy/dpsi) dpsi*/dtheta

This module assembles ``dy/dtheta`` from:
  * one forward FreeGS solve (to get ``psi*``),
  * a handful of *single* Picard-step evaluations (cheap relative to a full
    solve) to form the directional derivatives ``dM/dpsi @ v`` and ``dM/dtheta``,
  * a matrix-free linear solve for ``dpsi*/dtheta``,
  * a cheap observation-operator JVP for ``dy/dpsi @ dpsi*/dtheta``.

Why not JAXopt's ``implicit_diff`` decorator?
---------------------------------------------
JAXopt automates exactly this linear solve, but it requires the optimality /
fixed-point residual to be a **JAX-traceable** function so it can take its VJPs
by autodiff. FreeGS is a black-box NumPy/SciPy solver (multigrid + critical-point
root finding); it is not traceable. We therefore implement the *same* implicit
function theorem explicitly, taking the residual derivatives by finite
differences on FreeGS's own Picard step. The mathematical content is identical;
only the differentiation backend differs.

Why a fixed-point (Picard) linear solver rather than GMRES?
-----------------------------------------------------------
Each ``dM/dpsi @ v`` matvec is a finite-difference directional derivative through
FreeGS, whose internal critical-point search introduces small non-smoothness.
Krylov methods (GMRES) then stagnate at that matvec-noise floor (observed: 1000s
of non-converging iterations). The stationary iteration
``X <- (dM/dpsi) X + dM/dtheta`` converges geometrically at the *same* contraction
factor ``rho(dM/dpsi) < 1`` as the forward Picard solve and is noise-robust by
construction (it stops improving at the floor instead of thrashing).

See ``tests/test_implicit_diff.py`` for the FD-validation (CLAUDE.md sacred rule:
every Jacobian gets an FD-test) and ``experiments/exp_implicit_diff_validation.py``
for the accuracy / timing study.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


# --------------------------------------------------------------------------- #
# free_boundary_gs lives at the repo root ("Free Boundary GS/"), off the default
# import path; mirror the bootstrap used by the experiment scripts.
# --------------------------------------------------------------------------- #
def _ensure_free_boundary_gs_on_path() -> None:
    try:
        import free_boundary_gs  # noqa: F401

        return
    except ModuleNotFoundError:
        pass
    # implicit_diff.py -> solver -> thesis_gs -> src -> <repo root>
    repo_root = Path(__file__).resolve().parents[3]
    fbgs = repo_root / "Free Boundary GS"
    if fbgs.is_dir():
        sys.path.insert(0, str(fbgs))
    import free_boundary_gs  # noqa: F401  (raise a clear ImportError if still missing)


_ensure_free_boundary_gs_on_path()

from freegs import boundary, equilibrium, jtor  # noqa: E402
from free_boundary_gs.forward import observe  # noqa: E402
from free_boundary_gs.solver import Theta, solve_equilibrium  # noqa: E402

THETA_LABELS = ("paxis", "Ip", "alpha_m", "alpha_n")


@dataclass
class ImplicitDiffInfo:
    """Diagnostics from one implicit-differentiation Jacobian computation.

    Attributes:
        converged: forward FreeGS solve converged and the Jacobian is finite.
        fp_residual: ``||M(psi*) - psi*|| / ||psi*||`` (how close psi* is to the
            Picard fixed point; the IFT is exact only at the fixed point).
        rho: estimated spectral radius of the Picard map ``dM/dpsi`` (power
            iteration). Governs the linear-solve conditioning; must be < 1.
        cond_estimate: proxy condition number of ``(I - dM/dpsi)``, ``(1+rho)/(1-rho)``.
        sens_iters: fixed-point sensitivity iterations used.
        sens_final_inc: final relative increment of the sensitivity iteration.
        sens_converged: sensitivity solve reached ``lin_tol``, or plateaued at the
            matvec-noise floor with the increment already below ``sens_floor``.
        n_picard_steps: number of single Picard-step evaluations consumed
            (the cost currency; compare to ``2*d`` *full* solves for FD).
    """

    converged: bool
    fp_residual: float = float("nan")
    rho: float = float("nan")
    cond_estimate: float = float("nan")
    sens_iters: int = 0
    sens_final_inc: float = float("nan")
    sens_converged: bool = False
    n_picard_steps: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "converged": bool(self.converged),
            "fp_residual": float(self.fp_residual),
            "rho": float(self.rho),
            "cond_estimate": float(self.cond_estimate),
            "sens_iters": int(self.sens_iters),
            "sens_final_inc": float(self.sens_final_inc),
            "sens_converged": bool(self.sens_converged),
            "n_picard_steps": int(self.n_picard_steps),
        }


@dataclass
class _PicardStepper:
    """Reusable evaluator of a single FreeGS Picard step ``M(psi_total, theta)``.

    One :class:`freegs.equilibrium.Equilibrium` (and hence one multigrid V-cycle
    and one set of cached coil Green's functions) is built once and reused for
    every step, so directional-derivative matvecs avoid rebuilding solver state.

    A Picard step takes a *total* flux guess, computes the toroidal current from
    the profiles, applies the free-boundary condition, does one linear GS solve,
    and returns the updated total flux. This is exactly the body of
    ``freegs.picard.solve``'s loop, so its fixed point is the converged
    equilibrium and the derivatives below are derivatives of the true forward map.
    """

    ctx: Any  # free_boundary_gs.solver.DeviceContext
    n_steps: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        device = self.ctx.device
        psi_init = (
            self.ctx._psi_warm.copy()
            if getattr(self.ctx, "_psi_warm", None) is not None
            else None
        )
        self._eq = equilibrium.Equilibrium(
            tokamak=self.ctx.tokamak,
            Rmin=device.R_min,
            Rmax=device.R_max,
            Zmin=device.Z_min,
            Zmax=device.Z_max,
            nx=self.ctx.nx,
            ny=self.ctx.ny,
            psi=psi_init,
            boundary=boundary.freeBoundary,
        )
        # Frozen-coil flux (coils fixed after shape control); constant across steps.
        self._coil_psi = np.asarray(
            self._eq.tokamak.calcPsiFromGreens(self._eq._pgreen), dtype=float
        )
        self._fvac = device.fvac
        self.shape = (self.ctx.nx, self.ctx.ny)

    @property
    def eq(self) -> Any:
        return self._eq

    def step(self, psi_total: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """One Picard step: total flux guess -> updated total flux."""
        self.n_steps += 1
        e = self._eq
        # Set plasma_psi so that eq.psi() == psi_total at entry (psi = plasma + coils).
        e.plasma_psi = np.ascontiguousarray(psi_total - self._coil_psi)
        profiles = jtor.ConstrainPaxisIp(
            e, theta[0], theta[1], self._fvac, alpha_m=theta[2], alpha_n=theta[3]
        )
        e.solve(profiles, psi=np.ascontiguousarray(psi_total), psi_bndry=None)
        return np.asarray(e.psi(), dtype=float).copy()

    def observe(self, psi_total: np.ndarray, layout: Any) -> np.ndarray:
        """Read sensors from a total flux field (no solve)."""
        e = self._eq
        e.plasma_psi = np.ascontiguousarray(psi_total - self._coil_psi)
        return observe(e, layout)


def _coerce_theta(theta: Any) -> np.ndarray:
    arr = np.asarray(theta, dtype=float).ravel()
    if arr.size != 4:
        raise ValueError(f"theta must have 4 components, got {arr.size}.")
    return arr


def _compute(
    theta: np.ndarray,
    forward_map: Any,
    stepper: _PicardStepper,
    *,
    eps_fd: float,
    eps_theta: float,
    eps_obs: float,
    rtol_solve: float | None,
    maxits_solve: int,
    max_sens_iter: int,
    lin_tol: float,
    stagnation_patience: int,
    sens_floor: float,
    rho_iters: int,
) -> tuple[np.ndarray, ImplicitDiffInfo]:
    """Core IFT Jacobian for one theta, reusing a (possibly shared) stepper."""
    ctx = forward_map.ctx
    layout = forward_map.layout
    m = layout.m
    d = theta.size

    # 1. Forward solve -> psi* (the validated free-boundary solve).
    eq = solve_equilibrium(ctx, Theta(*theta), rtol=rtol_solve, maxits=maxits_solve)
    if eq is None:
        return np.full((m, d), np.nan), ImplicitDiffInfo(converged=False)
    psi_star = np.asarray(eq.psi(), dtype=float).copy()
    if not np.all(np.isfinite(psi_star)):
        return np.full((m, d), np.nan), ImplicitDiffInfo(converged=False)
    nx, ny = psi_star.shape
    psi_scale = float(np.linalg.norm(psi_star))

    # 2. Picard-step value at the fixed point (cached; M(psi*) ~ psi*).
    m0 = stepper.step(psi_star, theta).ravel()
    fp_residual = float(np.linalg.norm(m0 - psi_star.ravel()) / (psi_scale + 1e-30))

    # Directional derivative of the Picard map: (dM/dpsi) @ v, FD step scaled to v.
    def jvp_psi(v: np.ndarray) -> np.ndarray:
        nv = float(np.linalg.norm(v))
        if nv == 0.0:
            return np.zeros_like(v)
        s = eps_fd * psi_scale / nv
        mp = stepper.step((psi_star + s * v.reshape(nx, ny)), theta).ravel()
        return (mp - m0) / s

    # 3. Spectral radius of dM/dpsi (power iteration) — conditioning diagnostic.
    #    Pure diagnostic overhead (rho_iters Picard steps); set rho_iters=0 to skip.
    rho = float("nan")
    if rho_iters > 0:
        rng = np.random.default_rng(0)
        v = rng.standard_normal(psi_star.size)
        v /= np.linalg.norm(v) + 1e-30
        for _ in range(rho_iters):
            w = jvp_psi(v)
            rho = float(np.linalg.norm(w))
            v = w / (rho + 1e-30)

    # 4. dM/dtheta (central FD on the Picard step; psi held at psi*).
    B = np.zeros((psi_star.size, d))
    for k in range(d):
        h = eps_theta * max(abs(theta[k]), 1.0)
        tp = theta.copy()
        tp[k] += h
        tm = theta.copy()
        tm[k] -= h
        B[:, k] = (stepper.step(psi_star, tp).ravel() - stepper.step(psi_star, tm).ravel()) / (
            2.0 * h
        )

    # 5. Fixed-point sensitivity: solve (I - dM/dpsi) X = B by stationary iteration.
    #    Converges at rate rho(dM/dpsi) < 1, then plateaus at the matvec FD-noise
    #    floor; a stagnation watchdog stops us thrashing there (see module docstring).
    X = B.copy()
    inc = float("inf")
    best_inc = float("inf")
    stall = 0
    it = 0
    sens_converged = False
    for it in range(1, max_sens_iter + 1):
        JX = np.column_stack([jvp_psi(X[:, k]) for k in range(d)])
        X_new = JX + B
        denom = np.linalg.norm(X_new) + 1e-30
        inc = float(np.linalg.norm(X_new - X) / denom)
        X = X_new
        if inc < lin_tol:
            sens_converged = True
            break
        if inc < best_inc * (1.0 - 1.0e-3):  # meaningful improvement
            best_inc = inc
            stall = 0
        else:  # increment no longer shrinking -> hit the noise floor
            stall += 1
            if stall >= stagnation_patience:
                # Converged "well enough" if the increment got small before plateauing.
                sens_converged = best_inc < sens_floor
                break

    # 6. dy/dtheta = (dy/dpsi) X via central observation-operator JVP (cheap, no solve).
    J = np.zeros((m, d))
    for k in range(d):
        dpsi = X[:, k]
        nd = float(np.linalg.norm(dpsi))
        if nd == 0.0:
            continue
        s = eps_obs * psi_scale / nd
        yp = stepper.observe(psi_star + s * dpsi.reshape(nx, ny), layout)
        ym = stepper.observe(psi_star - s * dpsi.reshape(nx, ny), layout)
        J[:, k] = (yp - ym) / (2.0 * s)

    if not np.isfinite(rho):
        cond_estimate = float("nan")
    elif rho < 1.0:
        cond_estimate = float((1.0 + rho) / (1.0 - rho))
    else:
        cond_estimate = float("inf")
    info = ImplicitDiffInfo(
        converged=bool(np.all(np.isfinite(J))),
        fp_residual=fp_residual,
        rho=rho,
        cond_estimate=cond_estimate,
        sens_iters=it,
        sens_final_inc=inc,
        sens_converged=sens_converged,
        n_picard_steps=stepper.n_steps,
    )
    return J, info


def implicit_jacobian(
    theta: np.ndarray,
    forward_map: Any,
    *,
    eps_fd: float = 1.0e-7,
    eps_theta: float = 1.0e-6,
    eps_obs: float = 1.0e-6,
    rtol_solve: float | None = None,
    maxits_solve: int = 300,
    max_sens_iter: int = 60,
    lin_tol: float = 1.0e-7,
    stagnation_patience: int = 5,
    sens_floor: float = 1.0e-5,
    rho_iters: int = 6,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, ImplicitDiffInfo]:
    """Compute ``dy/dtheta`` via the implicit function theorem through FreeGS.

    Cost: 1 forward FreeGS solve + ``O((sens_iters + 1) * d)`` *single* Picard
    steps (each ~1/2.6 of a warm full solve on ITER) + cheap observation JVPs.
    Contrast with :meth:`free_boundary_gs.forward.ForwardMap.jacobian`, which does
    ``2*d`` *full* solves.

    Args:
        theta: ``(4,)`` array ``[paxis, Ip, alpha_m, alpha_n]``.
        forward_map: a ``ForwardMap`` exposing ``.ctx`` (DeviceContext) and
            ``.layout`` (SensorLayout).
        eps_fd: relative step for the ``dM/dpsi`` directional derivative (scaled to
            ``||psi*||``).
        eps_theta: relative step for the central-difference ``dM/dtheta``.
        eps_obs: relative step for the observation-operator JVP.
        rtol_solve: forward-solve relative tolerance. Defaults to the forward
            map's ``rtol`` (else the DeviceContext default). A tight tolerance
            makes psi* a true fixed point and the Jacobian exact.
        maxits_solve: forward-solve Picard iteration cap.
        max_sens_iter: cap on fixed-point sensitivity iterations.
        lin_tol: relative-increment stopping tolerance for the sensitivity solve.
        stagnation_patience: stop the sensitivity iteration after this many
            iterations without the increment shrinking (it has reached the
            matvec FD-noise floor; further iterations are wasted).
        sens_floor: increment level below which a stagnated sensitivity solve is
            still considered converged (the state sensitivity is well-resolved).
        rho_iters: power-iteration count for the spectral-radius estimate (set 0
            to skip this pure-diagnostic overhead).
        return_info: if True, also return an :class:`ImplicitDiffInfo`.

    Returns:
        ``J`` of shape ``(m, 4)`` (``dy_i/dtheta_k``); NaN-filled if the forward
        solve fails. With ``return_info=True``, ``(J, info)``.
    """
    theta = _coerce_theta(theta)
    if rtol_solve is None:
        rtol_solve = getattr(forward_map, "rtol", None) or getattr(
            forward_map.ctx, "rtol", None
        )
    stepper = _PicardStepper(forward_map.ctx)
    J, info = _compute(
        theta,
        forward_map,
        stepper,
        eps_fd=eps_fd,
        eps_theta=eps_theta,
        eps_obs=eps_obs,
        rtol_solve=rtol_solve,
        maxits_solve=maxits_solve,
        max_sens_iter=max_sens_iter,
        lin_tol=lin_tol,
        stagnation_patience=stagnation_patience,
        sens_floor=sens_floor,
        rho_iters=rho_iters,
    )
    return (J, info) if return_info else J


def implicit_jacobian_batch(
    thetas: np.ndarray,
    forward_map: Any,
    *,
    return_info: bool = False,
    **kwargs: Any,
) -> np.ndarray | tuple[np.ndarray, list[ImplicitDiffInfo]]:
    """Vectorize :func:`implicit_jacobian` over a batch of theta samples.

    One :class:`_PicardStepper` (one Equilibrium / multigrid V-cycle) is built
    once and reused across the whole batch; each sample still does its own
    forward solve for its ``psi*``.

    Args:
        thetas: ``(n, 4)`` array of parameter vectors.
        forward_map: as in :func:`implicit_jacobian`.
        return_info: if True, also return the per-sample info list.
        **kwargs: forwarded to the per-sample computation (``eps_fd`` etc.).

    Returns:
        ``J`` of shape ``(n, m, 4)``. With ``return_info=True``, ``(J, infos)``.
    """
    thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
    if thetas.shape[1] != 4:
        raise ValueError(f"thetas must be (n, 4); got {thetas.shape}.")

    # Pull the per-sample knobs out of kwargs (defaults mirror implicit_jacobian).
    rtol_solve = kwargs.pop("rtol_solve", None)
    if rtol_solve is None:
        rtol_solve = getattr(forward_map, "rtol", None) or getattr(
            forward_map.ctx, "rtol", None
        )
    compute_kwargs = dict(
        eps_fd=kwargs.pop("eps_fd", 1.0e-7),
        eps_theta=kwargs.pop("eps_theta", 1.0e-6),
        eps_obs=kwargs.pop("eps_obs", 1.0e-6),
        rtol_solve=rtol_solve,
        maxits_solve=kwargs.pop("maxits_solve", 300),
        max_sens_iter=kwargs.pop("max_sens_iter", 60),
        lin_tol=kwargs.pop("lin_tol", 1.0e-7),
        stagnation_patience=kwargs.pop("stagnation_patience", 5),
        sens_floor=kwargs.pop("sens_floor", 1.0e-5),
        rho_iters=kwargs.pop("rho_iters", 6),
    )
    if kwargs:
        raise TypeError(f"unexpected kwargs: {sorted(kwargs)}")

    stepper = _PicardStepper(forward_map.ctx)
    m = forward_map.layout.m
    Js = np.empty((thetas.shape[0], m, 4))
    infos: list[ImplicitDiffInfo] = []
    for i in range(thetas.shape[0]):
        J, info = _compute(thetas[i], forward_map, stepper, **compute_kwargs)
        Js[i] = J
        infos.append(info)
    return (Js, infos) if return_info else Js


__all__ = [
    "ImplicitDiffInfo",
    "implicit_jacobian",
    "implicit_jacobian_batch",
    "THETA_LABELS",
]
