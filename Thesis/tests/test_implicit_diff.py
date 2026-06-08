"""Tests for implicit-differentiation Jacobians through FreeGS.

The non-negotiable FD-test (CLAUDE.md): the implicit-function-theorem Jacobian
``dy/dtheta`` must match the central-difference reference ``ForwardMap.jacobian``,
and a deliberately corrupted Jacobian must be CAUGHT.

These drive real ITER free-boundary solves, so they are slow (each FD reference is
``2*d`` full solves). To stay tractable we use *small* sample counts and a tight
solver tolerance only where accuracy is asserted; the thorough multi-sample study
lives in ``experiments/exp_implicit_diff_validation.py``. The heavy cases are
marked ``slow`` (deselect with ``-m 'not slow'``).

Accuracy note: the agreement is solver-tolerance limited (error ~ a few hundred x
rtol), because the FD *reference itself* is only as accurate as the solve. Hence
``RTOL_ACC = 1e-8`` for the accuracy assertions and a looser tolerance for the
purely structural (shape/conditioning/consistency) checks.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

# free_boundary_gs lives at the repo root, off the default path.
_THESIS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_THESIS / "Free Boundary GS"))

pytest.importorskip("freegs")

from free_boundary_gs import DeviceContext, ForwardMap, iter_lit_config, wall_sensors  # noqa: E402
from free_boundary_gs.solver import Theta  # noqa: E402

from thesis_gs.solver.implicit_diff import (  # noqa: E402
    ImplicitDiffInfo,
    implicit_jacobian,
    implicit_jacobian_batch,
)

RTOL_ACC = 1e-8  # tight: where we assert < 1e-5 accuracy
RTOL_FAST = 1e-7  # looser: structural checks (shapes, conditioning, batch consistency)

# Sensitivity-solve headroom for the accuracy assertions: enough iterations that
# even a higher-rho theta fully converges, so the asserted error is limited by FD
# step size, not by an early sensitivity cap (the production default is smaller).
_ACC_KW = dict(max_sens_iter=150, lin_tol=1e-8)

# Two parameter points inside the ITER sampling box (paxis, Ip, alpha_m, alpha_n).
THETAS = [
    np.array([1.0e5, 1.5e7, 1.0, 2.0]),
    np.array([8.0e4, 1.45e7, 1.2, 1.8]),
]


def _build_fm(rtol: float) -> ForwardMap:
    ctx = DeviceContext(iter_lit_config(), nx=65, ny=65, rtol=rtol, maxits=300)
    layout = wall_sensors(ctx, n_bprobes=24, n_flux_loops=16)
    return ForwardMap(ctx, layout, rtol=rtol)


@pytest.fixture(scope="module")
def acc_results():
    """Tight-tolerance implicit vs FD Jacobians for the two THETAS (computed once).

    Returns a dict with the forward map, per-theta implicit/FD Jacobians and info,
    and a single timed implicit/FD pair on THETAS[0].
    """
    fm = _build_fm(RTOL_ACC)
    # Warm-up so the timed pair is not charged first-call overhead.
    _ = implicit_jacobian(THETAS[0], fm, return_info=False, **_ACC_KW)

    J_imp, infos, J_fd = [], [], []
    t_imp = t_fd = float("nan")
    for i, th in enumerate(THETAS):
        t0 = time.perf_counter()
        Ji, info = implicit_jacobian(th, fm, return_info=True, **_ACC_KW)
        dt_i = time.perf_counter() - t0

        t0 = time.perf_counter()
        Jf = fm.jacobian(Theta(*th), eps_rel=1e-4)
        dt_f = time.perf_counter() - t0

        J_imp.append(Ji)
        infos.append(info)
        J_fd.append(Jf)
        if i == 0:
            t_imp, t_fd = dt_i, dt_f
    return {
        "fm": fm,
        "J_imp": J_imp,
        "J_fd": J_fd,
        "infos": infos,
        "t_imp": t_imp,
        "t_fd": t_fd,
    }


# ── (a) accuracy vs the FD reference ─────────────────────────────────────────


@pytest.mark.slow
@pytest.mark.parametrize("i", range(len(THETAS)))
def test_implicit_matches_fd(acc_results, i):
    J_imp = acc_results["J_imp"][i]
    J_fd = acc_results["J_fd"][i]
    assert J_imp.shape == (acc_results["fm"].layout.m, 4)
    assert np.all(np.isfinite(J_imp))
    rel = np.linalg.norm(J_imp - J_fd) / np.linalg.norm(J_fd)
    assert rel < 1e-5, f"Frobenius rel err {rel:.3e} exceeds 1e-5 at rtol={RTOL_ACC:.0e}"


@pytest.mark.slow
def test_fd_test_has_teeth(acc_results):
    # A corrupted Jacobian must be CAUGHT by the same comparison (CLAUDE.md).
    J_imp = acc_results["J_imp"][0].copy()
    J_fd = acc_results["J_fd"][0]
    base = np.linalg.norm(J_imp - J_fd) / np.linalg.norm(J_fd)
    assert base < 1e-5
    wrong = J_imp.copy()
    # Corrupt the largest-magnitude column so the corruption is not lost in noise.
    k = int(np.argmax(np.linalg.norm(J_fd, axis=0)))
    wrong[:, k] *= 1.10
    rel_wrong = np.linalg.norm(wrong - J_fd) / np.linalg.norm(J_fd)
    assert rel_wrong > 1e-5, "FD-test failed to catch a 10% column corruption"


# ── (b) timing: implicit must be faster than the 2K-solve FD reference ───────


@pytest.mark.slow
def test_timing_speedup(acc_results):
    t_imp = acc_results["t_imp"]
    t_fd = acc_results["t_fd"]
    assert t_imp < t_fd, f"no speedup: t_implicit={t_imp:.2f}s >= t_fd={t_fd:.2f}s"


# ── (c) conditioning: the Picard map must be a contraction ───────────────────


@pytest.mark.slow
def test_conditioning(acc_results):
    for info in acc_results["infos"]:
        assert isinstance(info, ImplicitDiffInfo)
        assert info.converged
        assert 0.0 < info.rho < 1.0, f"rho={info.rho} not a contraction"
        assert 1.0 <= info.cond_estimate < 1e4, f"cond={info.cond_estimate} out of range"
        assert info.fp_residual < 1e-5, f"psi* not at fixed point (res={info.fp_residual:.2e})"


# ── (d) batch: shapes, consistency with the single-sample path, distinctness ──


@pytest.mark.slow
def test_batch_shapes_and_consistency():
    fm = _build_fm(RTOL_FAST)
    thetas = np.stack(THETAS)
    Js, infos = implicit_jacobian_batch(thetas, fm, rtol_solve=RTOL_FAST, return_info=True)
    assert Js.shape == (len(THETAS), fm.layout.m, 4)
    assert np.all(np.isfinite(Js))
    assert len(infos) == len(THETAS)

    # Batch reuses a single stepper but is deterministic, so each batch entry must
    # equal the single-sample path for the same theta.
    J_single = implicit_jacobian(THETAS[0], fm, rtol_solve=RTOL_FAST)
    np.testing.assert_allclose(Js[0], J_single, rtol=1e-6, atol=1e-12)

    # Different parameter points must give different Jacobians (no silent constant).
    assert np.linalg.norm(Js[0] - Js[1]) > 1e-6 * np.linalg.norm(Js[0])


def test_bad_theta_shape_raises():
    # Cheap: no solve. A wrong-length theta is rejected before forward_map is touched.
    with pytest.raises(ValueError):
        implicit_jacobian(np.array([1.0, 2.0, 3.0]), forward_map=None)
