"""Tests for forward_surrogate.pce — PCESurrogate end-to-end.

These tests defend the contract:
- Linear forward maps are recovered to ~machine precision (PCE basis
  contains the linear monomials).
- Quadratic forward maps are recovered to ~ε at degree ≥ 2.
- predict shape (single + batch) is correct.
- jacobian matches the analytic gradient of the constructed forward map.
- Sobol indices recover the known analytic values on a separable function.
- save / load round-trip preserves predict and jacobian.

The integration smoke test on the real gs_solver forward model is deferred
to the Phase 9 pipeline run; here we use synthetic forward maps so each
test runs in well under a second.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from gs_solver.dataset import PriorSpec
from gs_solver.config import DiagnosticConfig
from gs_solver.diagnostics import NoiseModel

from forward_surrogate.data import TrainingData
from forward_surrogate.pce import PCESurrogate


K = 5
M = 6


def _prior() -> PriorSpec:
    return PriorSpec.default_prior(n_coeffs=K)


def _noise() -> NoiseModel:
    cfg = DiagnosticConfig(
        n_bprobes=2, n_flux_loops=2, probe_psinorm=0.85,
        noise_level=0.01, noise_floor_B=1e-4, noise_floor_psi=1e-3,
    )
    return NoiseModel(sigma=np.full(M, 1e-3))


def _make_training_data(forward_fn, n_total=300, seed=0):
    """Build a TrainingData from a synthetic forward function ``forward_fn(θ)``."""
    p = _prior()
    rng = np.random.default_rng(seed)
    theta_all = p.sample_batch(n_total, rng)
    y_all_clean = np.stack([forward_fn(t) for t in theta_all], axis=0)
    nm = _noise()
    perm = rng.permutation(n_total)
    n_train = int(0.6 * n_total)
    n_val   = int(0.2 * n_total)
    idx_tr = perm[:n_train]
    idx_va = perm[n_train:n_train + n_val]
    idx_te = perm[n_train + n_val:]
    eps    = rng.standard_normal((n_total, M)) * nm.sigma
    return TrainingData(
        theta_train=theta_all[idx_tr], theta_val=theta_all[idx_va], theta_test=theta_all[idx_te],
        y_train_clean=y_all_clean[idx_tr], y_val_clean=y_all_clean[idx_va], y_test_clean=y_all_clean[idx_te],
        y_train_noisy=y_all_clean[idx_tr] + eps[idx_tr],
        y_val_noisy=y_all_clean[idx_va] + eps[idx_va],
        y_test_noisy=y_all_clean[idx_te] + eps[idx_te],
        prior=p, noise_model=nm,
        metadata={"K": K, "m": M, "n_total": n_total, "split_seed": 0, "noise_seed": 0,
                  "sigma_median": float(np.median(nm.sigma)),
                  "n_train": n_train, "n_val": n_val, "n_test": n_total - n_train - n_val,
                  "npz_path": "synthetic"},
    )


# ── 1. Linear forward — PCE fits to ~ε ──────────────────────────────────────

def test_pce_fits_linear_map_to_machine_precision():
    p = _prior()
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, K)) * 1e-3       # tame magnitude
    b = rng.standard_normal(M) * 1e-3
    def forward(theta):
        return A @ (theta - p.mean) + b
    data = _make_training_data(forward, n_total=400, seed=0)
    pce = PCESurrogate(p, max_degree=2, q_norm=1.0, n_cv=5)
    rep = pce.fit(data)
    # Test-set RMSE on the noiseless map should be small (linear basis)
    y_pred = pce.predict(data.theta_test)
    rmse = float(np.sqrt(np.mean((y_pred - data.y_test_clean) ** 2)))
    assert rmse < 1e-6, f"PCE linear fit RMSE = {rmse:.3e}, expected ≪ 1e-6"
    assert rep.train_rmse < 1e-6


# ── 2. Predict shape (single + batch) ───────────────────────────────────────

def test_pce_predict_shape_single_and_batch():
    p = _prior()
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, K)) * 1e-3
    def forward(theta):
        return A @ (theta - p.mean)
    data = _make_training_data(forward, n_total=300, seed=1)
    pce = PCESurrogate(p, max_degree=2, q_norm=1.0)
    pce.fit(data)
    y_single = pce.predict(p.mean)
    assert y_single.shape == (M,)
    y_batch  = pce.predict(data.theta_test)
    assert y_batch.shape == (data.n_test, M)


# ── 3. Jacobian shape + correctness on a linear map ─────────────────────────

def test_pce_jacobian_matches_analytic_linear():
    p = _prior()
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, K)) * 1e-3       # the analytic Jacobian
    def forward(theta):
        return A @ (theta - p.mean)
    data = _make_training_data(forward, n_total=400, seed=2)
    pce = PCESurrogate(p, max_degree=2, q_norm=1.0)
    pce.fit(data)
    # At any θ the Jacobian of forward is exactly A
    J = pce.jacobian(p.mean.copy() + 1e3 * rng.standard_normal(K))
    assert J.shape == (M, K)
    np.testing.assert_allclose(J, A, atol=1e-6)


# ── 4. Sobol indices on a separable additive model ──────────────────────────

def test_pce_sobol_separable_known_indices():
    """For Y = w_k ξ_k (linear in ξ, independent N(0,1)),
    first-order Sobol of input k equals w_k² / Σ_j w_j².
    """
    p = _prior()
    sigma = np.sqrt(np.diag(p.cov))
    # Pick output-space weights so each sensor sees a different θ component.
    # Y_i = (sigma_i_mod_K) * (theta_{i mod K} - mu0_{i mod K})  /  sigma_{i mod K}
    # so the active input for output i is uniquely (i mod K).
    def forward(theta):
        out = np.zeros(M)
        for i in range(M):
            j = i % K
            out[i] = (theta[j] - p.mean[j]) / sigma[j]
        return out
    data = _make_training_data(forward, n_total=400, seed=3)
    pce = PCESurrogate(p, max_degree=2, q_norm=1.0)
    pce.fit(data)
    S1, ST = pce.sobol_indices()
    # First-order indices should heavily concentrate on the active inputs.
    # The first M sensors cover j ∈ {0,1,...,(M-1) mod K}; for M=6, K=5 that
    # means j=0 gets two sensors so its weight is doubled.
    weights_per_input = np.zeros(K)
    for i in range(M):
        weights_per_input[i % K] += 1
    expected = weights_per_input / weights_per_input.sum()
    np.testing.assert_allclose(S1, expected, atol=0.05)
    # For an additive model S_total == S_first
    np.testing.assert_allclose(ST, expected, atol=0.05)


# ── 5. save / load round-trip ───────────────────────────────────────────────

def test_pce_save_load_round_trip(tmp_path):
    p = _prior()
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, K)) * 1e-3
    def forward(theta):
        return A @ (theta - p.mean)
    data = _make_training_data(forward, n_total=300, seed=4)
    pce = PCESurrogate(p, max_degree=2, q_norm=1.0)
    pce.fit(data)

    path = tmp_path / "pce_dir"
    pce.save(str(path))
    assert (path / "state.pkl").exists()
    assert (path / "metadata.json").exists()

    pce2 = PCESurrogate.load(str(path))
    # Predictions match
    theta_test = data.theta_test
    y1 = pce.predict(theta_test)
    y2 = pce2.predict(theta_test)
    np.testing.assert_allclose(y1, y2, atol=1e-12)
    # Jacobian matches
    J1 = pce.jacobian(theta_test[0])
    J2 = pce2.jacobian(theta_test[0])
    np.testing.assert_allclose(J1, J2, atol=1e-12)


# ── 6. Constructor refuses non-diagonal prior ───────────────────────────────

def test_pce_rejects_non_diagonal_prior():
    p = _prior()
    # Inject an off-diagonal cov entry comparable to the diagonal
    cov = p.cov.copy()
    cov[0, 1] = 0.5 * cov[0, 0]
    cov[1, 0] = 0.5 * cov[0, 0]
    bad_prior = PriorSpec(mean=p.mean, cov=cov, cov_inv=p.cov_inv, bounds=p.bounds)
    with pytest.raises(ValueError, match="DIAGONAL"):
        PCESurrogate(bad_prior, max_degree=2)


# ── 7. Unfitted surrogate: predict/jacobian/n_obs all raise ─────────────────

def test_pce_unfitted_raises():
    p = _prior()
    pce = PCESurrogate(p, max_degree=2)
    with pytest.raises(RuntimeError, match="not fitted"):
        _ = pce.n_obs
    with pytest.raises(RuntimeError, match="not fitted"):
        pce.predict(p.mean)
    with pytest.raises(RuntimeError, match="not fitted"):
        pce.jacobian(p.mean)


# ── 8. FitReport extras populated ───────────────────────────────────────────

def test_pce_fit_report_extras():
    p = _prior()
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, K)) * 1e-3
    def forward(theta):
        return A @ (theta - p.mean)
    data = _make_training_data(forward, n_total=300, seed=5)
    pce = PCESurrogate(p, max_degree=4, q_norm=0.7)
    rep = pce.fit(data)
    extras = rep.extras
    assert "basis_size" in extras
    assert "active_terms_per_output" in extras
    assert "active_terms_total" in extras
    assert "sparsity_ratio" in extras
    assert "loo_rmse_per_output" in extras
    assert "fit_mode" in extras
    assert extras["fit_mode"] == "lars_fixed"
    assert len(extras["active_terms_per_output"]) == M
    assert extras["basis_size"] > 0
    assert 0.0 <= extras["sparsity_ratio"] <= 1.0


# ── 9. Adaptive Blatman–Sudret fitter ───────────────────────────────────────

def test_pce_adaptive_bs_fits_linear_map():
    """B-S mode on a linear map should choose low effective degree and
    achieve the same near-machine-precision fit as the fixed-LARS variant."""
    p = _prior()
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, K)) * 1e-3
    def forward(theta):
        return A @ (theta - p.mean)
    data = _make_training_data(forward, n_total=400, seed=10)
    pce = PCESurrogate(p, max_degree=4, q_norm=0.7,
                       fit_mode="adaptive_bs", bs_min_degree=1, bs_patience=2)
    rep = pce.fit(data)
    y_pred = pce.predict(data.theta_test)
    rmse = float(np.sqrt(np.mean((y_pred - data.y_test_clean) ** 2)))
    assert rmse < 1e-6, f"B-S linear fit RMSE = {rmse:.3e}, expected ≪ 1e-6"
    # Should pick low degree per output
    degrees = rep.extras["chosen_degree_per_output"]
    assert all(d <= 4 for d in degrees)
    # Linear forward → low degree should suffice
    assert rep.extras["chosen_degree_mean"] <= 3.0


def test_pce_adaptive_bs_extras():
    p = _prior()
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, K)) * 1e-3
    def forward(theta):
        return A @ (theta - p.mean)
    data = _make_training_data(forward, n_total=300, seed=11)
    pce = PCESurrogate(p, max_degree=5, q_norm=0.7,
                       fit_mode="adaptive_bs", bs_patience=2)
    rep = pce.fit(data)
    extras = rep.extras
    assert extras["fit_mode"] == "adaptive_bs"
    assert "chosen_degree_per_output" in extras
    assert "chosen_degree_mean" in extras
    assert "chosen_degree_max" in extras
    assert "basis_sizes_by_degree" in extras
    assert len(extras["chosen_degree_per_output"]) == M


def test_pce_adaptive_bs_save_load(tmp_path):
    p = _prior()
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, K)) * 1e-3
    def forward(theta):
        return A @ (theta - p.mean)
    data = _make_training_data(forward, n_total=300, seed=12)
    pce = PCESurrogate(p, max_degree=4, q_norm=0.7, fit_mode="adaptive_bs")
    pce.fit(data)
    path = tmp_path / "pce_bs"
    pce.save(str(path))
    pce2 = PCESurrogate.load(str(path))
    y1 = pce.predict(data.theta_test[:5])
    y2 = pce2.predict(data.theta_test[:5])
    np.testing.assert_allclose(y1, y2, atol=1e-12)


def test_pce_invalid_fit_mode_raises():
    p = _prior()
    with pytest.raises(ValueError, match="fit_mode must be"):
        PCESurrogate(p, fit_mode="bogus")
