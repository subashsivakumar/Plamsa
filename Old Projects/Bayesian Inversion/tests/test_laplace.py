"""Tests for laplace_approximation."""
from __future__ import annotations

import warnings

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from bayesian_inversion import _config  # noqa: F401
from gs_solver.dataset       import PriorSpec
from gs_solver.diagnostics   import NoiseModel
from forward_surrogate.data  import TrainingData
from forward_surrogate.pce   import PCESurrogate

from bayesian_inversion.log_posterior import make_log_posterior
from bayesian_inversion.laplace       import laplace_approximation


K = 5
M = 6


def _prior() -> PriorSpec:
    return PriorSpec.default_prior(n_coeffs=K)


def _make_linear_pce(seed=0):
    """Linear forward map → degree-2 PCE fits exactly → second-order
    residual term is zero → H_exact = H_gn (within numerical noise)."""
    p = _prior()
    rng = np.random.default_rng(seed)
    sigma0 = np.sqrt(np.diag(p.cov))
    A = rng.standard_normal((M, K)) * 1e-3
    def forward(theta):
        xi = (theta - p.mean) / sigma0
        return A @ xi
    n_total = 600
    theta_all = p.sample_batch(n_total, rng)
    y_all = np.stack([forward(t) for t in theta_all], axis=0)
    nm = NoiseModel(sigma=np.full(M, 1e-3))
    perm = rng.permutation(n_total)
    n_tr = int(0.6 * n_total); n_va = int(0.2 * n_total)
    data = TrainingData(
        theta_train=theta_all[perm[:n_tr]],
        theta_val  =theta_all[perm[n_tr:n_tr + n_va]],
        theta_test =theta_all[perm[n_tr + n_va:]],
        y_train_clean=y_all[perm[:n_tr]],
        y_val_clean  =y_all[perm[n_tr:n_tr + n_va]],
        y_test_clean =y_all[perm[n_tr + n_va:]],
        y_train_noisy=y_all[perm[:n_tr]],
        y_val_noisy  =y_all[perm[n_tr:n_tr + n_va]],
        y_test_noisy =y_all[perm[n_tr + n_va:]],
        prior=p, noise_model=nm,
        metadata={"K": K, "m": M, "n_total": n_total,
                  "split_seed": 0, "noise_seed": 0,
                  "sigma_median": float(np.median(nm.sigma)),
                  "n_train": n_tr, "n_val": n_va,
                  "n_test": n_total - n_tr - n_va,
                  "npz_path": "synthetic"},
    )
    pce = PCESurrogate(p, max_degree=2, q_norm=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pce.fit(data)
    return pce, p, nm, A, forward


# ── 1. H_gn = I_fisher + C₀⁻¹ identity holds exactly ────────────────────────

def test_laplace_h_gn_identity():
    pce, p, nm, _A, fwd = _make_linear_pce(seed=0)
    rng = np.random.default_rng(0)
    theta_star = p.sample(rng)
    y_obs = fwd(theta_star)
    logp = make_log_posterior(pce, p, y_obs, nm.sigma)

    out = laplace_approximation(logp, p.mean.copy(), p, pce, y_obs, nm.sigma)
    np.testing.assert_allclose(
        out["H_gn"],
        out["I_fisher"] + np.asarray(p.cov_inv),
        atol=1e-10,
    )


# ── 2. For a LINEAR forward, H_exact ≈ H_gn (no second-order residual) ─────

def test_laplace_h_exact_matches_h_gn_for_linear():
    """For a linear G(θ), the negative-log-likelihood is quadratic in θ;
    H_exact = H_gn exactly.  Tolerance allows small PCE-fit residual."""
    pce, p, nm, _A, fwd = _make_linear_pce(seed=1)
    rng = np.random.default_rng(0)
    theta_star = p.sample(rng)
    y_obs = fwd(theta_star)
    logp = make_log_posterior(pce, p, y_obs, nm.sigma)

    out = laplace_approximation(logp, theta_star, p, pce, y_obs, nm.sigma)
    # Relative Frobenius norm
    rel = np.linalg.norm(out["H_exact"] - out["H_gn"]) / np.linalg.norm(out["H_gn"])
    assert rel < 1e-3, f"H_exact and H_gn differ by {rel:.3e} for linear G; expected ≪ 1e-3"


# ── 3. cov_exact is SPD when H_exact is SPD ─────────────────────────────────

def test_laplace_cov_exact_spd_when_h_spd():
    pce, p, nm, _A, fwd = _make_linear_pce(seed=2)
    rng = np.random.default_rng(0)
    theta_star = p.sample(rng)
    y_obs = fwd(theta_star)
    logp = make_log_posterior(pce, p, y_obs, nm.sigma)
    out = laplace_approximation(logp, theta_star, p, pce, y_obs, nm.sigma)
    if out["spd_exact"]:
        assert out["cov_exact"] is not None
        eigs = np.linalg.eigvalsh(out["cov_exact"])
        assert np.all(eigs > 0), \
            f"cov_exact eigenvalues: min={eigs.min():.3e}; expected all > 0"


# ── 4. cov_gn is SPD under proper Gaussian prior ────────────────────────────

def test_laplace_cov_gn_always_spd():
    pce, p, nm, _A, fwd = _make_linear_pce(seed=3)
    rng = np.random.default_rng(0)
    theta_star = p.sample(rng)
    y_obs = fwd(theta_star)
    logp = make_log_posterior(pce, p, y_obs, nm.sigma)
    out = laplace_approximation(logp, theta_star, p, pce, y_obs, nm.sigma)
    assert out["cov_gn"] is not None
    eigs = np.linalg.eigvalsh(out["cov_gn"])
    assert np.all(eigs > 0)


# ── 5. Shape contracts ──────────────────────────────────────────────────────

def test_laplace_shapes():
    pce, p, nm, _A, fwd = _make_linear_pce(seed=4)
    rng = np.random.default_rng(0)
    y_obs = fwd(p.sample(rng))
    logp = make_log_posterior(pce, p, y_obs, nm.sigma)
    out = laplace_approximation(logp, p.mean.copy(), p, pce, y_obs, nm.sigma)
    for key in ("H_exact", "H_gn", "cov_gn", "I_fisher"):
        arr = out[key]
        assert arr is not None and arr.shape == (K, K), f"{key} shape mismatch"


# ── 6. Returned matrices are symmetric ──────────────────────────────────────

def test_laplace_matrices_symmetric():
    pce, p, nm, _A, fwd = _make_linear_pce(seed=5)
    rng = np.random.default_rng(0)
    y_obs = fwd(p.sample(rng))
    logp = make_log_posterior(pce, p, y_obs, nm.sigma)
    out = laplace_approximation(logp, p.mean.copy(), p, pce, y_obs, nm.sigma)
    for key in ("H_exact", "H_gn", "I_fisher"):
        arr = out[key]
        np.testing.assert_allclose(arr, arr.T, atol=1e-12)
    if out["cov_exact"] is not None:
        np.testing.assert_allclose(out["cov_exact"], out["cov_exact"].T, atol=1e-12)


# ── 7. Shape validation ─────────────────────────────────────────────────────

def test_laplace_prior_dim_mismatch_raises():
    pce, p, nm, _A, fwd = _make_linear_pce(seed=6)
    y_obs = fwd(p.sample(np.random.default_rng(0)))
    logp = make_log_posterior(pce, p, y_obs, nm.sigma)
    bad_theta = np.zeros(K - 1)
    with pytest.raises(ValueError, match="prior.n_params"):
        laplace_approximation(logp, bad_theta, p, pce, y_obs, nm.sigma)
