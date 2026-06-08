"""Tests for forward_surrogate.mlp — MLPSurrogate end-to-end.

Same test design as test_pce.py — exercise the public ABC contract on
synthetic forward maps so each test runs in seconds.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from gs_solver.dataset import PriorSpec
from gs_solver.config import DiagnosticConfig
from gs_solver.diagnostics import NoiseModel

from forward_surrogate.data import TrainingData
from forward_surrogate.mlp import MLPSurrogate


K = 5
M = 4


def _prior() -> PriorSpec:
    return PriorSpec.default_prior(n_coeffs=K)


def _noise() -> NoiseModel:
    return NoiseModel(sigma=np.full(M, 1e-3))


def _make_training_data(forward_fn, n_total=300, seed=0):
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


def _make_linear_data(seed=0, scale=1.0):
    p = _prior()
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((M, K)) * scale
    sigma0 = np.sqrt(np.diag(p.cov))
    def forward(theta):
        xi = (theta - p.mean) / sigma0      # standard-normal-scaled inputs, shape K
        return A @ xi * 1e-3                # shape M
    data = _make_training_data(forward, n_total=400, seed=seed)
    return data, A


# ── 1. Predict shape ────────────────────────────────────────────────────────

def test_mlp_predict_shape_single_and_batch():
    data, _ = _make_linear_data(seed=0)
    mlp = MLPSurrogate(data.prior, n_hidden=16, n_layers=2,
                       n_restarts=1, max_steps=200, val_eval_every=50)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mlp.fit(data)
    y1 = mlp.predict(data.theta_test[0])
    assert y1.shape == (M,)
    y2 = mlp.predict(data.theta_test)
    assert y2.shape == (data.n_test, M)


# ── 2. Fits a linear forward to a useful accuracy ───────────────────────────

def test_mlp_fits_linear_map_below_noise_floor():
    """With 240 train + 80 val samples and a generous step budget, the MLP
    should fit a clean linear map well below the σ=1e-3 noise floor."""
    data, _ = _make_linear_data(seed=1)
    mlp = MLPSurrogate(data.prior, n_hidden=32, n_layers=2,
                       n_restarts=1, max_steps=4000, lr=2e-3, batch_size=64,
                       val_eval_every=200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = mlp.fit(data)
    # train RMSE in physical units should be small compared to typical |y|
    # The linear forward has |y| ~ 1e-3, so we expect RMSE ≲ 1e-4
    assert rep.train_rmse < 1e-4
    assert rep.val_rmse is not None and rep.val_rmse < 2e-4


# ── 3. Jacobian shape and finiteness ────────────────────────────────────────

def test_mlp_jacobian_shape_and_finite():
    data, _ = _make_linear_data(seed=2)
    mlp = MLPSurrogate(data.prior, n_hidden=16, n_layers=2,
                       n_restarts=1, max_steps=200, val_eval_every=50)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mlp.fit(data)
    J = mlp.jacobian(data.prior.mean.copy())
    assert J.shape == (M, K)
    assert np.all(np.isfinite(J))


# ── 4. Determinism with a fixed seed ────────────────────────────────────────

def test_mlp_deterministic_with_seed():
    data, _ = _make_linear_data(seed=3)
    common = dict(n_hidden=16, n_layers=2, n_restarts=1, max_steps=200,
                  val_eval_every=50, seed_base=11)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m1 = MLPSurrogate(data.prior, **common); m1.fit(data)
        m2 = MLPSurrogate(data.prior, **common); m2.fit(data)
    y1 = m1.predict(data.theta_test[:5])
    y2 = m2.predict(data.theta_test[:5])
    np.testing.assert_allclose(y1, y2, atol=1e-6)


# ── 5. Restart selection picks the best val RMSE ────────────────────────────

def test_mlp_restart_selection_picks_lowest_val_rmse():
    data, _ = _make_linear_data(seed=4)
    mlp = MLPSurrogate(data.prior, n_hidden=16, n_layers=2,
                       n_restarts=3, max_steps=200, val_eval_every=50, seed_base=21)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = mlp.fit(data)
    per = rep.extras["per_restart_val_rmse_normalised"]
    assert len(per) == 3
    best_idx = rep.extras["best_restart_index"]
    assert 0 <= best_idx < 3
    assert per[best_idx] == min(per)


# ── 6. Save / load round-trip ───────────────────────────────────────────────

def test_mlp_save_load_round_trip(tmp_path):
    data, _ = _make_linear_data(seed=5)
    mlp = MLPSurrogate(data.prior, n_hidden=16, n_layers=2,
                       n_restarts=1, max_steps=200, val_eval_every=50)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mlp.fit(data)
    path = tmp_path / "mlp_dir"
    mlp.save(str(path))
    assert (path / "state.pkl").exists()
    assert (path / "metadata.json").exists()
    mlp2 = MLPSurrogate.load(str(path))
    y1 = mlp.predict(data.theta_test[:5])
    y2 = mlp2.predict(data.theta_test[:5])
    np.testing.assert_allclose(y1, y2, atol=1e-10)
    J1 = mlp.jacobian(data.theta_test[0])
    J2 = mlp2.jacobian(data.theta_test[0])
    np.testing.assert_allclose(J1, J2, atol=1e-10)


# ── 7. Unfitted surrogate raises on predict/jacobian/n_obs ─────────────────

def test_mlp_unfitted_raises():
    p = _prior()
    mlp = MLPSurrogate(p, n_hidden=8, n_layers=2, n_restarts=1, max_steps=50)
    with pytest.raises(RuntimeError, match="not fitted"):
        _ = mlp.n_obs
    with pytest.raises(RuntimeError, match="not fitted"):
        mlp.predict(p.mean)
    with pytest.raises(RuntimeError, match="not fitted"):
        mlp.jacobian(p.mean)


# ── 8. FitReport extras populated ───────────────────────────────────────────

def test_mlp_fit_report_extras():
    data, _ = _make_linear_data(seed=6)
    mlp = MLPSurrogate(data.prior, n_hidden=16, n_layers=2,
                       n_restarts=2, max_steps=200, val_eval_every=50)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = mlp.fit(data)
    extras = rep.extras
    for key in [
        "n_hidden", "n_layers", "n_restarts", "max_steps", "batch_size",
        "lr", "seed_base", "best_restart_index",
        "per_restart_val_rmse_normalised", "best_val_rmse_normalised",
    ]:
        assert key in extras
    assert len(extras["per_restart_val_rmse_normalised"]) == 2
