"""metrics.py — Five-test measurement protocol and the MetricsBundle dataclass.

This module hosts:
1. The MetricsBundle dataclass — symmetric container that ``measure`` fills
   for each surrogate.  ``decide`` reads this and applies the pre-registered
   criteria.
2. The MeasurementContext dataclass — shared expensive precomputations
   (FD step calibration + true-solver Saltelli Sobol indices) that are
   computed ONCE per run, not once per surrogate.
3. The ``measure(surrogate, data, true_forward_model, context)`` function —
   the five Surrogate Strategy tests on the held-out test set.

Tests (per Surrogate Strategy §"Measurement protocol")
-----------------------------------------------------
(1) Predictive accuracy: overall + per-sensor RMSE on y_test_clean,
    ratios to σ_median and per-sensor σ.
(2) Jacobian fidelity: column relative error and Fisher eigenspectrum
    agreement vs. the true-solver FD Jacobian at LHS-sampled θ points.
    Stiff/sloppy subspace separation (issue C from sign-off).
(3) Sobol indices: surrogate-derived vs. Saltelli MC on the true solver.
(4) Evaluation cost: wall time per call and per Jacobian.
(5) Edge-of-prior stress: RMSE on the Mahalanobis-ball outer 5% of the
    prior (issue 5 from sign-off).

LHS points: drawn from the prior via Latin Hypercube on standard normal
ξ, then affine-transformed by Cholesky of C₀ — covers the bulk of the prior
support, not a single mode (issue D from sign-off).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, TYPE_CHECKING

import numpy as np
from scipy.stats import chi2, norm, qmc
from scipy.linalg import subspace_angles

from forward_surrogate.decision import _STIFF_SUBSPACE_TAU

if TYPE_CHECKING:
    from forward_surrogate.base import ForwardSurrogate
    from forward_surrogate.data import TrainingData
    from gs_solver.forward_model import ForwardModel


# ── MetricsBundle ────────────────────────────────────────────────────────────

@dataclass
class MetricsBundle:
    """All measurement results for ONE surrogate.

    Symmetric across PCE and MLP — ``decide`` reads two bundles and applies
    the pre-registered criteria.  Every field needed for either a criterion
    or a diagnostic / plot is captured here so the artifact is self-contained.
    """
    surrogate_name: str

    # ── (1) Predictive accuracy ────────────────────────────────────────────
    rmse_overall:              float
    rmse_per_sensor:           np.ndarray
    rmse_over_noise_median:    float
    rmse_over_sigma_per_sensor: np.ndarray
    rmse_over_sigma_max:       float
    residual_mean:             float
    residual_std:              float
    residual_max_abs:          float

    # ── (2) Jacobian fidelity ──────────────────────────────────────────────
    n_jacobian_points:         int
    jacobian_points_theta:     np.ndarray            # (n_jac, K)
    fd_step_h:                 float
    j_col_norm_relerr:         np.ndarray            # (n_jac, K)
    j_col_norm_relerr_max:     float

    # ── (3) Fisher spectrum agreement ──────────────────────────────────────
    fisher_stiff_tau:                 float
    fisher_stiff_dim_per_point:       np.ndarray    # (n_jac,) int
    fisher_eigvals_surr_per_point:    np.ndarray    # (n_jac, K)
    fisher_eigvals_true_per_point:    np.ndarray    # (n_jac, K)
    fisher_eigvals_spearman_rho:      np.ndarray    # (n_jac,)
    fisher_eigvals_ordering_preserved: bool
    fisher_principal_angle_stiff_per_dir: np.ndarray  # (n_jac, max_stiff_dim) rad
    fisher_principal_angle_stiff_max_rad: float
    fisher_principal_angle_sloppy_max_rad: float

    # ── (4) Sobol indices ──────────────────────────────────────────────────
    sobol_first_order_surr:           np.ndarray    # (K,)
    sobol_total_surr:                 np.ndarray    # (K,)
    sobol_first_order_true:           np.ndarray    # (K,)
    sobol_total_true:                 np.ndarray    # (K,)
    sobol_first_order_l1:             float
    sobol_total_l1:                   float
    n_sobol_samples_saltelli:         int

    # ── (5) Evaluation cost ────────────────────────────────────────────────
    sec_per_call:                     float
    sec_per_jacobian:                 float

    # ── (6) Edge-of-prior stress ───────────────────────────────────────────
    edge_definition:                  str
    n_edge_points:                    int
    rmse_edge:                        float
    rmse_edge_over_noise_median:      float

    # ── (7) Provenance ─────────────────────────────────────────────────────
    seeds: dict = field(default_factory=dict)


# ── Measurement context ──────────────────────────────────────────────────────

@dataclass
class MeasurementContext:
    """Shared, expensive precomputations done ONCE per Phase 9 run.

    These are surrogate-independent — they depend only on the prior, the
    diagnostic noise model, and the true forward model.  Computing them
    once and re-using them across the PCE and MLP measure() calls keeps
    the budget within ~minute scale.
    """
    fd_step_h:                 float          # calibrated relative FD step
    sobol_first_order_true:    np.ndarray     # (K,)
    sobol_total_true:          np.ndarray     # (K,)
    n_sobol_samples_saltelli:  int
    seeds: dict = field(default_factory=dict)  # calib_seed, sobol_seed


# ── Helper: LHS over the prior ───────────────────────────────────────────────

def _lhs_prior_sample(n: int, prior, seed: int) -> np.ndarray:
    """Latin Hypercube over the prior.

    Returns ``(n, K)`` θ samples covering the bulk of the prior support
    (no clumping near θ_mean).  Uses ``scipy.stats.qmc.LatinHypercube`` on
    unit-cube, transformed to standard normal via inverse CDF (clipped
    away from the tails), then to θ-space by Cholesky of C₀.
    """
    K = prior.n_params
    sampler = qmc.LatinHypercube(d=K, seed=int(seed))
    u = sampler.random(n=int(n))
    u = 0.01 + 0.98 * u                              # keep away from {0, 1} tails
    z = norm.ppf(u)                                  # standard normal samples
    L = np.linalg.cholesky(np.asarray(prior.cov, dtype=float))
    theta = prior.mean + z @ L.T                     # μ₀ + L · z affine map
    return theta


# ── Helper: FD step calibration ──────────────────────────────────────────────

def _calibrate_fd_step(
    true_forward_model: "ForwardModel",
    theta_calib: np.ndarray,
    eps_candidates: tuple = (1e-3, 1e-4, 1e-5, 1e-6),
) -> float:
    """Pick the FD relative step that minimises the discrete second-derivative
    proxy ``|J(eps) - J(eps/10)|_F / |J(eps)|_F``.

    Idea: the FD error curve is V-shaped in ``log h``: O(h²) truncation
    on the right, O(σ_solver / h) cancellation on the left.  The minimum
    sits at the elbow.  We approximate by sweeping a small set of candidate
    relative steps and picking the one with the smallest difference to
    its decade neighbour.
    """
    Js = {}
    for eps in eps_candidates:
        try:
            J = true_forward_model.jacobian(theta_calib, eps=eps)
        except Exception:
            continue
        if np.all(np.isfinite(J)):
            Js[eps] = J
    if len(Js) < 2:
        # Could not sweep — fall back to the gs_solver default
        return 1e-5

    # Score each candidate by closeness to the next-smaller step's J
    eps_sorted = sorted(Js.keys(), reverse=True)            # largest eps first
    best_eps   = eps_sorted[0]
    best_score = math.inf
    for i in range(len(eps_sorted) - 1):
        e0, e1 = eps_sorted[i], eps_sorted[i + 1]
        J0, J1 = Js[e0], Js[e1]
        denom = np.linalg.norm(J0) + 1e-300
        score = np.linalg.norm(J0 - J1) / denom
        if score < best_score:
            best_score = score
            best_eps = e0
    return float(best_eps)


# ── Helper: principal angles in a subspace ───────────────────────────────────

def _principal_angles(U_a: np.ndarray, U_b: np.ndarray) -> np.ndarray:
    """Principal angles in radians between two equal-dimensional subspaces
    spanned by the columns of U_a and U_b.

    Uses scipy.linalg.subspace_angles, returning a vector of length k
    in non-decreasing order.  If the column counts differ, the smaller
    is used (this is the standard "common dimension" treatment).
    """
    if U_a.ndim != 2 or U_b.ndim != 2:
        raise ValueError("U_a and U_b must be 2-D matrices.")
    if U_a.shape[0] != U_b.shape[0]:
        raise ValueError("U_a and U_b must have the same row count.")
    k = min(U_a.shape[1], U_b.shape[1])
    if k == 0:
        return np.zeros(0)
    return subspace_angles(U_a[:, :k], U_b[:, :k])


# ── Helper: Saltelli Sobol on a forward function ─────────────────────────────

def _saltelli_sobol(
    forward_fn: Callable[[np.ndarray], np.ndarray],
    prior,
    n_base: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Saltelli's two-matrix Sobol-index estimator (vector output).

    Aggregates per-output Sobol indices to a length-K vector via
    output-variance weighting (Hooker decomposition convention).

    Cost: ``n_base * (K + 2)`` forward evaluations.  Skips any sample
    whose forward returns NaN — but NaN evals contaminate the mean, so
    we replace NaN rows with the column-mean of A before aggregating.
    """
    rng = np.random.default_rng(int(seed))
    K   = prior.n_params

    A = prior.sample_batch(n_base, rng)
    B = prior.sample_batch(n_base, rng)

    def _eval(M):
        out = []
        for i in range(M.shape[0]):
            try:
                y = forward_fn(M[i])
                if not np.all(np.isfinite(y)):
                    y = None
            except Exception:
                y = None
            out.append(y)
        return out

    yA_list = _eval(A)
    yB_list = _eval(B)

    # Figure out m from the first non-None y_A
    m = None
    for y in yA_list:
        if y is not None:
            m = len(y); break
    if m is None:
        raise RuntimeError("Saltelli: every forward eval on matrix A failed.")

    nan_vec = np.full(m, np.nan)
    yA = np.stack([y if y is not None else nan_vec for y in yA_list], axis=0)
    yB = np.stack([y if y is not None else nan_vec for y in yB_list], axis=0)

    # Variance per output computed on (A ∪ B) mean
    yA_filled = np.where(np.isnan(yA), np.nanmean(yA, axis=0, keepdims=True), yA)
    yB_filled = np.where(np.isnan(yB), np.nanmean(yB, axis=0, keepdims=True), yB)
    combined  = np.concatenate([yA_filled, yB_filled], axis=0)
    var_out   = np.var(combined, axis=0, ddof=0) + 1e-300

    # f(C_i) for each input i
    S1 = np.zeros((K, m))
    ST = np.zeros((K, m))
    for i in range(K):
        C = A.copy()
        C[:, i] = B[:, i]
        yC_list = _eval(C)
        yC = np.stack(
            [y if y is not None else nan_vec for y in yC_list], axis=0
        )
        yC = np.where(np.isnan(yC), np.nanmean(yC, axis=0, keepdims=True), yC)
        for k in range(m):
            S1[i, k] = np.mean(yB_filled[:, k] * (yC[:, k] - yA_filled[:, k])) / var_out[k]
            ST[i, k] = 0.5 * np.mean((yA_filled[:, k] - yC[:, k]) ** 2) / var_out[k]

    # Aggregate per output → scalar length-K Sobol via variance weighting
    weights = var_out / var_out.sum()
    S1_vec = (S1 * weights).sum(axis=1)
    ST_vec = (ST * weights).sum(axis=1)
    return S1_vec, ST_vec


# ── Helper: Fisher eigen comparison at one θ ────────────────────────────────

def _fisher_eigen_compare(
    I_surr: np.ndarray,
    I_true: np.ndarray,
    tau: float = _STIFF_SUBSPACE_TAU,
) -> dict:
    """Eigendecompose surrogate and true Fisher matrices at one θ point and
    package the comparison metrics.

    Returns dict with:
      ``eigvals_surr`` (K,), ``eigvals_true`` (K,) — descending
      ``stiff_dim_compare`` int — min(stiff dims) used for principal angles
      ``stiff_dim_surr``, ``stiff_dim_true`` int
      ``spearman_rho`` float — rank correlation on eigenvalue order
      ``principal_angles_stiff`` (k_compare,) — radians
      ``principal_angle_sloppy_max`` float — informational, sloppy subspace
      ``ordering_ok`` bool — dim_stiff(surr) == dim_stiff(true)

    Used by ``measure()`` inside a loop over LHS θ; exposed as a helper so
    the rank-deficient unit test in test_metrics.py can drive it directly.
    """
    w_s, V_s = np.linalg.eigh(I_surr)
    w_t, V_t = np.linalg.eigh(I_true)

    order_s = np.argsort(-w_s);  w_s = w_s[order_s]; V_s = V_s[:, order_s]
    order_t = np.argsort(-w_t);  w_t = w_t[order_t]; V_t = V_t[:, order_t]

    # Spearman ρ on the eigenvalue rank vectors
    rank_s = np.argsort(np.argsort(-w_s))
    rank_t = np.argsort(np.argsort(-w_t))
    if w_s.size > 1 and np.std(rank_s) > 0 and np.std(rank_t) > 0:
        rho = float(np.corrcoef(rank_s, rank_t)[0, 1])
    else:
        rho = 1.0

    # Stiff subspace at τ · λ_max
    lam_max_s = w_s[0] if w_s[0] > 0 else 1.0
    lam_max_t = w_t[0] if w_t[0] > 0 else 1.0
    k_s = int((w_s >= tau * lam_max_s).sum())
    k_t = int((w_t >= tau * lam_max_t).sum())
    k_compare = min(k_s, k_t)

    # Principal angles in stiff subspace
    if k_compare >= 1:
        pa_stiff = _principal_angles(V_s[:, :k_compare], V_t[:, :k_compare])
    else:
        pa_stiff = np.zeros(0)

    # Sloppy subspace (informational only)
    sloppy_dim_s = w_s.size - k_s
    sloppy_dim_t = w_t.size - k_t
    sloppy_k = min(sloppy_dim_s, sloppy_dim_t)
    if sloppy_k >= 1:
        pa_sloppy = _principal_angles(
            V_s[:, k_s:k_s + sloppy_k],
            V_t[:, k_t:k_t + sloppy_k],
        )
        pa_sloppy_max = float(pa_sloppy.max()) if pa_sloppy.size else 0.0
    else:
        pa_sloppy_max = 0.0

    return {
        "eigvals_surr": w_s,
        "eigvals_true": w_t,
        "stiff_dim_compare": k_compare,
        "stiff_dim_surr":    k_s,
        "stiff_dim_true":    k_t,
        "spearman_rho":      rho,
        "principal_angles_stiff": pa_stiff,
        "principal_angle_sloppy_max": pa_sloppy_max,
        "ordering_ok": bool(k_s == k_t),
    }


# ── Helper: Mahalanobis-ball edge mask ───────────────────────────────────────

def _mahalanobis_edge_mask(
    theta: np.ndarray,
    prior,
    chi2_quantile: float = 0.95,
) -> tuple[np.ndarray, float]:
    """Boolean mask selecting θ with Mahalanobis distance² ≥ χ²_K(quantile).

    For a Gaussian prior, this carves out the outer ``1 - quantile`` mass of
    the prior, independent of K.
    """
    diff = theta - prior.mean
    d2 = np.einsum("ij,jk,ik->i", diff, prior.cov_inv, diff)
    threshold = float(chi2.ppf(chi2_quantile, df=prior.n_params))
    return d2 >= threshold, threshold


# ── Public: build the measurement context ────────────────────────────────────

def prepare_context(
    data: "TrainingData",
    true_forward_model: "ForwardModel",
    n_sobol_samples_saltelli: int = 256,
    calibration_seed: int = 0,
    sobol_seed: int = 1,
) -> MeasurementContext:
    """Precompute the surrogate-independent measurement inputs.

    Done ONCE per Phase 9 run.  Both subsequent ``measure(...)`` calls
    (one per surrogate) reuse the same FD step and the same Saltelli
    true-solver Sobol reference, so the comparison is symmetric.
    """
    # FD step calibration at the prior mean
    h = _calibrate_fd_step(true_forward_model, theta_calib=data.prior.mean.copy())

    # Saltelli true-solver Sobol — n_base * (K + 2) true-solver evaluations
    S1_true, ST_true = _saltelli_sobol(
        forward_fn=lambda t: true_forward_model(t),
        prior=data.prior,
        n_base=int(n_sobol_samples_saltelli),
        seed=int(sobol_seed),
    )

    return MeasurementContext(
        fd_step_h=h,
        sobol_first_order_true=S1_true,
        sobol_total_true=ST_true,
        n_sobol_samples_saltelli=int(n_sobol_samples_saltelli),
        seeds={"calibration_seed": int(calibration_seed),
               "sobol_seed":       int(sobol_seed)},
    )


# ── Public: measure one surrogate ────────────────────────────────────────────

def measure(
    surrogate: "ForwardSurrogate",
    data: "TrainingData",
    true_forward_model: "ForwardModel",
    context: MeasurementContext,
    n_jacobian_points:     int = 15,
    lhs_seed:              int = 100,
    edge_seed:             int = 200,
    timing_batch_size:     int = 32,
    timing_repeats:        int = 5,
    edge_chi2_quantile:    float = 0.95,
) -> MetricsBundle:
    """Run the five-test measurement protocol on one surrogate.

    Parameters
    ----------
    surrogate : ForwardSurrogate (already fitted)
    data : TrainingData (used for the held-out test set and prior info)
    true_forward_model : the gs_solver ForwardModel for FD Jacobians and
        Saltelli Sobol reference (the latter is reused from ``context``
        across surrogates).
    context : MeasurementContext from ``prepare_context``.
    n_jacobian_points : number of LHS θ points for Jacobian validation.
        Each costs 2K true-solver solves at the calibrated step.
    timing_batch_size, timing_repeats : control the wall-time measurement
        for predict / jacobian.

    Returns
    -------
    MetricsBundle filled for one surrogate.
    """
    K        = data.K
    m        = data.m
    sigma    = data.noise_model.sigma
    sigma_sq = sigma * sigma
    sigma_med = data.sigma_median

    # ── (1) Predictive accuracy on the held-out test set ─────────────────
    y_pred = np.asarray(surrogate.predict(data.theta_test), dtype=float)
    if y_pred.ndim == 1:
        y_pred = y_pred[None, :]
    resid  = y_pred - data.y_test_clean
    rmse_per_sensor = np.sqrt(np.mean(resid ** 2, axis=0))
    rmse_overall    = float(np.sqrt(np.mean(resid ** 2)))

    rmse_over_sigma_per_sensor = rmse_per_sensor / sigma
    rmse_over_sigma_max        = float(np.max(rmse_over_sigma_per_sensor))
    rmse_over_noise_median     = float(rmse_overall / sigma_med)

    residual_mean    = float(np.mean(resid))
    residual_std     = float(np.std(resid))
    residual_max_abs = float(np.max(np.abs(resid)))

    # ── (2)+(3) Jacobian + Fisher at LHS-sampled θ points ─────────────────
    theta_jac = _lhs_prior_sample(n_jacobian_points, data.prior, seed=lhs_seed)
    h         = context.fd_step_h

    j_col_relerr   = np.zeros((n_jacobian_points, K))
    eigvals_surr   = np.zeros((n_jacobian_points, K))
    eigvals_true   = np.zeros((n_jacobian_points, K))
    spearman_rho   = np.zeros(n_jacobian_points)
    stiff_dim      = np.zeros(n_jacobian_points, dtype=int)
    pa_stiff_per_dir_rows: list[np.ndarray] = []
    pa_sloppy_max  = 0.0
    ordering_ok_all = True

    for i, theta_i in enumerate(theta_jac):
        J_surr = np.asarray(surrogate.jacobian(theta_i), dtype=float)
        J_fd   = true_forward_model.jacobian(theta_i, eps=h)

        for j in range(K):
            denom = np.linalg.norm(J_fd[:, j]) + 1e-300
            j_col_relerr[i, j] = np.linalg.norm(J_surr[:, j] - J_fd[:, j]) / denom

        # Fisher = J^T Σ⁻¹ J (symmetrised against numerical noise)
        I_surr = J_surr.T @ (J_surr / sigma_sq[:, None])
        I_true = J_fd.T   @ (J_fd   / sigma_sq[:, None])
        I_surr = 0.5 * (I_surr + I_surr.T)
        I_true = 0.5 * (I_true + I_true.T)

        cmp = _fisher_eigen_compare(I_surr, I_true, tau=_STIFF_SUBSPACE_TAU)
        eigvals_surr[i] = cmp["eigvals_surr"]
        eigvals_true[i] = cmp["eigvals_true"]
        spearman_rho[i] = cmp["spearman_rho"]
        stiff_dim[i]    = cmp["stiff_dim_compare"]
        if not cmp["ordering_ok"]:
            ordering_ok_all = False
        pa_stiff_per_dir_rows.append(cmp["principal_angles_stiff"])
        pa_sloppy_max = max(pa_sloppy_max, cmp["principal_angle_sloppy_max"])

    # Pad stiff principal-angle rows to a rectangular matrix with NaN
    max_stiff = max((len(r) for r in pa_stiff_per_dir_rows), default=0)
    pa_stiff_mat = np.full((n_jacobian_points, max(max_stiff, 1)), np.nan)
    for i, row in enumerate(pa_stiff_per_dir_rows):
        if row.size:
            pa_stiff_mat[i, :row.size] = row
    pa_stiff_max = float(np.nanmax(pa_stiff_mat)) if np.any(np.isfinite(pa_stiff_mat)) else 0.0

    j_col_relerr_max = float(j_col_relerr.max())

    # ── (4) Sobol indices ────────────────────────────────────────────────
    # Prefer the surrogate's native analytic Sobol if available (PCE does;
    # chaospy.Sens_m / Sens_t are closed-form from the polynomial
    # coefficients).  Fall back to Saltelli MC through the surrogate
    # otherwise (MLP).  Tier 1 optimisation: PCE Sobol now exact, not MC.
    sobol_method_surr = "saltelli_mc"
    if hasattr(surrogate, "sobol_indices") and callable(
        getattr(surrogate, "sobol_indices")
    ):
        try:
            S1_surr, ST_surr = surrogate.sobol_indices()
            S1_surr = np.asarray(S1_surr, dtype=float).ravel()
            ST_surr = np.asarray(ST_surr, dtype=float).ravel()
            sobol_method_surr = "analytic"
        except Exception:
            S1_surr, ST_surr = _saltelli_sobol(
                forward_fn=lambda t: surrogate.predict(t),
                prior=data.prior,
                n_base=context.n_sobol_samples_saltelli,
                seed=int(lhs_seed + 31),
            )
    else:
        S1_surr, ST_surr = _saltelli_sobol(
            forward_fn=lambda t: surrogate.predict(t),
            prior=data.prior,
            n_base=context.n_sobol_samples_saltelli,
            seed=int(lhs_seed + 31),
        )
    S1_true = context.sobol_first_order_true
    ST_true = context.sobol_total_true
    sobol_first_order_l1 = float(np.sum(np.abs(S1_surr - S1_true)))
    sobol_total_l1       = float(np.sum(np.abs(ST_surr - ST_true)))

    # ── (5) Evaluation cost ──────────────────────────────────────────────
    theta_batch = data.theta_test[:timing_batch_size]
    # predict cost: timed over a batch (per-sample)
    _ = surrogate.predict(theta_batch[0])  # warm
    t0 = time.perf_counter()
    for _ in range(timing_repeats):
        _ = surrogate.predict(theta_batch)
    t_total_pred = time.perf_counter() - t0
    sec_per_call = t_total_pred / (timing_repeats * timing_batch_size)

    # jacobian cost
    _ = surrogate.jacobian(data.theta_test[0])
    t0 = time.perf_counter()
    for _ in range(timing_repeats):
        for theta_i in data.theta_test[:timing_batch_size]:
            _ = surrogate.jacobian(theta_i)
    t_total_jac = time.perf_counter() - t0
    sec_per_jacobian = t_total_jac / (timing_repeats * timing_batch_size)

    # ── (6) Edge-of-prior stress (Mahalanobis ball) ──────────────────────
    edge_mask, _thr = _mahalanobis_edge_mask(
        data.theta_test, data.prior, chi2_quantile=edge_chi2_quantile,
    )
    n_edge = int(edge_mask.sum())
    if n_edge >= 1:
        y_pred_edge = surrogate.predict(data.theta_test[edge_mask])
        if np.asarray(y_pred_edge).ndim == 1:
            y_pred_edge = y_pred_edge[None, :]
        resid_edge = y_pred_edge - data.y_test_clean[edge_mask]
        rmse_edge = float(np.sqrt(np.mean(resid_edge ** 2)))
    else:
        rmse_edge = float("nan")
    rmse_edge_over_noise_median = (
        float(rmse_edge / sigma_med) if n_edge >= 1 else float("nan")
    )

    return MetricsBundle(
        surrogate_name=type(surrogate).__name__,

        rmse_overall=rmse_overall,
        rmse_per_sensor=rmse_per_sensor,
        rmse_over_noise_median=rmse_over_noise_median,
        rmse_over_sigma_per_sensor=rmse_over_sigma_per_sensor,
        rmse_over_sigma_max=rmse_over_sigma_max,
        residual_mean=residual_mean,
        residual_std=residual_std,
        residual_max_abs=residual_max_abs,

        n_jacobian_points=int(n_jacobian_points),
        jacobian_points_theta=theta_jac,
        fd_step_h=float(h),
        j_col_norm_relerr=j_col_relerr,
        j_col_norm_relerr_max=j_col_relerr_max,

        fisher_stiff_tau=float(_STIFF_SUBSPACE_TAU),
        fisher_stiff_dim_per_point=stiff_dim,
        fisher_eigvals_surr_per_point=eigvals_surr,
        fisher_eigvals_true_per_point=eigvals_true,
        fisher_eigvals_spearman_rho=spearman_rho,
        fisher_eigvals_ordering_preserved=bool(ordering_ok_all),
        fisher_principal_angle_stiff_per_dir=pa_stiff_mat,
        fisher_principal_angle_stiff_max_rad=pa_stiff_max,
        fisher_principal_angle_sloppy_max_rad=float(pa_sloppy_max),

        sobol_first_order_surr=S1_surr,
        sobol_total_surr=ST_surr,
        sobol_first_order_true=S1_true,
        sobol_total_true=ST_true,
        sobol_first_order_l1=sobol_first_order_l1,
        sobol_total_l1=sobol_total_l1,
        n_sobol_samples_saltelli=int(context.n_sobol_samples_saltelli),

        sec_per_call=float(sec_per_call),
        sec_per_jacobian=float(sec_per_jacobian),

        edge_definition=f"mahalanobis_ball_outer_{int((1 - edge_chi2_quantile) * 100)}pct",
        n_edge_points=n_edge,
        rmse_edge=rmse_edge,
        rmse_edge_over_noise_median=rmse_edge_over_noise_median,

        seeds={
            "lhs_seed":              int(lhs_seed),
            "edge_seed":             int(edge_seed),
            "sobol_seed_surr":       int(lhs_seed + 31),
            "sobol_method_surr":     sobol_method_surr,
            **context.seeds,
        },
    )
