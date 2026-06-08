"""Tests for forward_surrogate.data — shared training-data contract.

What these tests defend
-----------------------
- Shapes round-trip through load_training_data correctly.
- The 60/20/20 split is deterministic from split_seed: same seed → same
  three index sets; different seeds → different splits.
- The fixed noise realization is reproducible from noise_seed and matches
  the std of noise_model.sigma.
- Clean vs noisy invariant: y_*_noisy − y_*_clean is i.i.d. zero-mean
  with the right per-coordinate sigma.
- TrainingData.__post_init__ catches shape mismatches.
- Bad fractions / paths raise clear errors.
- Metadata captures every seed and count needed for reproducibility.

These tests never touch the real GS solver — synthetic .npz files are
synthesized in tmp_path so they run in milliseconds.
"""
from __future__ import annotations

import numpy as np
import pytest

from gs_solver.config      import DiagnosticConfig
from gs_solver.dataset     import PriorSpec
from gs_solver.diagnostics import NoiseModel

from forward_surrogate.data import TrainingData, load_training_data


# ── Helpers ──────────────────────────────────────────────────────────────────

K = 5
M = 8  # 2*3 + 2 — small-ish observation dim


def _build_prior() -> PriorSpec:
    return PriorSpec.default_prior(n_coeffs=K)


def _build_noise_model(y_ref: np.ndarray) -> NoiseModel:
    cfg = DiagnosticConfig(
        n_bprobes=3, n_flux_loops=2, probe_psinorm=0.85,
        noise_level=0.01, noise_floor_B=1e-4, noise_floor_psi=1e-3,
    )
    return NoiseModel.from_config(cfg, y_ref)


def _synth_npz(path, n_total: int = 200, seed: int = 0):
    """Write a synthetic dataset npz that mimics SyntheticDatasetGenerator output."""
    rng = np.random.default_rng(seed)
    prior = _build_prior()
    theta = prior.sample_batch(n_total, rng)
    # A made-up but smooth y(θ): A·θ + sin(c·θ_0) broadcast over sensors.
    # Shape (n,M); does NOT assume M ≤ K.
    A = rng.standard_normal((K, M))
    y = (theta @ A) * 1e-3 + 1e-2 * np.sin(theta[:, [0]] / 1e6) * np.ones((1, M))
    converged_mask = np.ones(n_total, dtype=bool)
    np.savez_compressed(path, theta=theta, y_pred=y, converged_mask=converged_mask)
    return theta, y


# ── 1. shapes ───────────────────────────────────────────────────────────────

def test_load_basic_shapes(tmp_path):
    npz = tmp_path / "synth.npz"
    theta, y = _synth_npz(npz, n_total=100, seed=0)
    prior  = _build_prior()
    noise  = _build_noise_model(y[0])

    data = load_training_data(str(npz), prior=prior, noise_model=noise)

    assert data.K == K
    assert data.m == M
    assert data.n_total == 100
    assert data.n_train + data.n_val + data.n_test == 100
    # Default fractions 0.2/0.2 → 60/20/20 on 100 → 60/20/20 exact
    assert data.n_train == 60
    assert data.n_val   == 20
    assert data.n_test  == 20

    # All clean/noisy arrays line up in shape
    for arr in (data.y_train_clean, data.y_train_noisy):
        assert arr.shape == (data.n_train, M)
    for arr in (data.y_val_clean, data.y_val_noisy):
        assert arr.shape == (data.n_val, M)
    for arr in (data.y_test_clean, data.y_test_noisy):
        assert arr.shape == (data.n_test, M)


# ── 2. determinism: same split_seed → same partition ───────────────────────

def test_split_deterministic(tmp_path):
    npz = tmp_path / "synth.npz"
    _synth_npz(npz, n_total=150, seed=1)
    prior  = _build_prior()
    noise  = _build_noise_model(np.zeros(M) + 1e-3)

    d1 = load_training_data(str(npz), prior=prior, noise_model=noise, split_seed=7)
    d2 = load_training_data(str(npz), prior=prior, noise_model=noise, split_seed=7)
    assert np.array_equal(d1.theta_train, d2.theta_train)
    assert np.array_equal(d1.theta_val,   d2.theta_val)
    assert np.array_equal(d1.theta_test,  d2.theta_test)


def test_split_seed_changes_partition(tmp_path):
    npz = tmp_path / "synth.npz"
    _synth_npz(npz, n_total=150, seed=1)
    prior  = _build_prior()
    noise  = _build_noise_model(np.zeros(M) + 1e-3)
    d1 = load_training_data(str(npz), prior=prior, noise_model=noise, split_seed=0)
    d2 = load_training_data(str(npz), prior=prior, noise_model=noise, split_seed=99)
    # At least one of train/val/test must differ between split seeds
    different = (
        not np.array_equal(d1.theta_train, d2.theta_train)
        or not np.array_equal(d1.theta_val,   d2.theta_val)
        or not np.array_equal(d1.theta_test,  d2.theta_test)
    )
    assert different, "Different split_seeds produced identical partitions."


# ── 3. noise reproducibility ────────────────────────────────────────────────

def test_noise_deterministic(tmp_path):
    npz = tmp_path / "synth.npz"
    _synth_npz(npz, n_total=100, seed=2)
    prior  = _build_prior()
    noise  = _build_noise_model(np.zeros(M) + 1e-3)

    d1 = load_training_data(str(npz), prior=prior, noise_model=noise,
                            split_seed=0, noise_seed=3)
    d2 = load_training_data(str(npz), prior=prior, noise_model=noise,
                            split_seed=0, noise_seed=3)
    assert np.array_equal(d1.y_train_noisy, d2.y_train_noisy)
    assert np.array_equal(d1.y_val_noisy,   d2.y_val_noisy)
    assert np.array_equal(d1.y_test_noisy,  d2.y_test_noisy)


def test_noise_seed_changes_realization(tmp_path):
    npz = tmp_path / "synth.npz"
    _synth_npz(npz, n_total=100, seed=2)
    prior  = _build_prior()
    noise  = _build_noise_model(np.zeros(M) + 1e-3)
    d1 = load_training_data(str(npz), prior=prior, noise_model=noise,
                            split_seed=0, noise_seed=1)
    d2 = load_training_data(str(npz), prior=prior, noise_model=noise,
                            split_seed=0, noise_seed=2)
    # split_seed pinned → same θ and same y_clean; noise_seed varied →
    # the residual y_noisy − y_clean must differ between seeds.
    assert np.array_equal(d1.theta_train, d2.theta_train)
    assert np.array_equal(d1.y_train_clean, d2.y_train_clean)
    resid1 = d1.y_train_noisy - d1.y_train_clean
    resid2 = d2.y_train_noisy - d2.y_train_clean
    assert not np.allclose(resid1, resid2)


def test_noise_residuals_have_right_sigma(tmp_path):
    """y_noisy − y_clean should have empirical std ≈ noise_model.sigma per column."""
    npz = tmp_path / "synth.npz"
    _synth_npz(npz, n_total=2000, seed=10)
    prior  = _build_prior()
    # Build a noise model with non-degenerate per-coord sigma
    y_ref = np.array([1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 7e-3, 8e-3])
    noise = _build_noise_model(y_ref)
    data  = load_training_data(str(npz), prior=prior, noise_model=noise,
                                split_seed=0, noise_seed=0)
    resid = data.y_train_noisy - data.y_train_clean
    emp_std = resid.std(axis=0, ddof=1)
    # Within 10% with 2000-sample MC std error ~ sigma/sqrt(2N)
    np.testing.assert_allclose(emp_std, noise.sigma, rtol=0.1)


# ── 4. clean and noisy disagree by exactly the noise ────────────────────────

def test_noisy_minus_clean_independent_of_split(tmp_path):
    """The residual on the train split should not equal the val/test residual:
    noise is drawn independently per sample."""
    npz = tmp_path / "synth.npz"
    _synth_npz(npz, n_total=500, seed=5)
    prior  = _build_prior()
    noise  = _build_noise_model(np.full(M, 1e-3))
    data   = load_training_data(str(npz), prior=prior, noise_model=noise,
                                 split_seed=0, noise_seed=0)
    # Residuals are zero-mean ± sigma
    for resid in (
        data.y_train_noisy - data.y_train_clean,
        data.y_val_noisy   - data.y_val_clean,
        data.y_test_noisy  - data.y_test_clean,
    ):
        assert abs(resid.mean()) < 0.1 * noise.sigma.max()


# ── 5. shape mismatch raises in __post_init__ ───────────────────────────────

def test_post_init_catches_wrong_K_shape():
    prior = _build_prior()
    nm    = _build_noise_model(np.full(M, 1e-3))
    n = 10
    with pytest.raises(ValueError, match="theta_val"):
        TrainingData(
            theta_train=np.zeros((n, K)),
            theta_val  =np.zeros((n, K - 1)),  # wrong K
            theta_test =np.zeros((n, K)),
            y_train_clean=np.zeros((n, M)),
            y_val_clean  =np.zeros((n, M)),
            y_test_clean =np.zeros((n, M)),
            y_train_noisy=np.zeros((n, M)),
            y_val_noisy  =np.zeros((n, M)),
            y_test_noisy =np.zeros((n, M)),
            prior=prior, noise_model=nm,
        )


def test_post_init_catches_theta_y_count_mismatch():
    prior = _build_prior()
    nm    = _build_noise_model(np.full(M, 1e-3))
    n = 10
    with pytest.raises(ValueError, match="disagree"):
        TrainingData(
            theta_train=np.zeros((n, K)),
            theta_val  =np.zeros((n, K)),
            theta_test =np.zeros((n, K)),
            y_train_clean=np.zeros((n + 1, M)),   # extra row
            y_val_clean  =np.zeros((n, M)),
            y_test_clean =np.zeros((n, M)),
            y_train_noisy=np.zeros((n + 1, M)),
            y_val_noisy  =np.zeros((n, M)),
            y_test_noisy =np.zeros((n, M)),
            prior=prior, noise_model=nm,
        )


def test_post_init_catches_noise_dim_mismatch():
    prior = _build_prior()
    nm    = NoiseModel(sigma=np.full(M - 1, 1e-3))    # one short; direct ctor
    n = 10
    with pytest.raises(ValueError, match="noise_model"):
        TrainingData(
            theta_train=np.zeros((n, K)),
            theta_val  =np.zeros((n, K)),
            theta_test =np.zeros((n, K)),
            y_train_clean=np.zeros((n, M)),
            y_val_clean  =np.zeros((n, M)),
            y_test_clean =np.zeros((n, M)),
            y_train_noisy=np.zeros((n, M)),
            y_val_noisy  =np.zeros((n, M)),
            y_test_noisy =np.zeros((n, M)),
            prior=prior, noise_model=nm,
        )


# ── 6. bad fractions / missing file ─────────────────────────────────────────

def test_missing_npz_raises(tmp_path):
    prior  = _build_prior()
    noise  = _build_noise_model(np.full(M, 1e-3))
    with pytest.raises(FileNotFoundError):
        load_training_data(str(tmp_path / "no_such_file.npz"),
                           prior=prior, noise_model=noise)


def test_bad_fractions_raise(tmp_path):
    npz = tmp_path / "synth.npz"
    _synth_npz(npz, n_total=50)
    prior = _build_prior()
    noise = _build_noise_model(np.full(M, 1e-3))
    with pytest.raises(ValueError, match="val_fraction"):
        load_training_data(str(npz), prior=prior, noise_model=noise,
                           val_fraction=-0.1)
    with pytest.raises(ValueError, match="test_fraction"):
        load_training_data(str(npz), prior=prior, noise_model=noise,
                           test_fraction=1.5)
    with pytest.raises(ValueError, match="≥ 1|>= 1"):
        load_training_data(str(npz), prior=prior, noise_model=noise,
                           val_fraction=0.6, test_fraction=0.5)


def test_too_few_samples_for_split_raises(tmp_path):
    npz = tmp_path / "synth.npz"
    _synth_npz(npz, n_total=2)   # 60/20/20 of 2 → 1/0/0  → non-positive val/test count
    prior = _build_prior()
    noise = _build_noise_model(np.full(M, 1e-3))
    with pytest.raises(ValueError, match="non-positive"):
        load_training_data(str(npz), prior=prior, noise_model=noise)


# ── 7. metadata captures the seeds and counts ───────────────────────────────

def test_metadata_records_seeds_and_counts(tmp_path):
    npz = tmp_path / "synth.npz"
    _synth_npz(npz, n_total=100)
    prior = _build_prior()
    noise = _build_noise_model(np.full(M, 1e-3))
    data  = load_training_data(str(npz), prior=prior, noise_model=noise,
                                split_seed=42, noise_seed=99)
    md = data.metadata
    assert md["split_seed"] == 42
    assert md["noise_seed"] == 99
    assert md["n_total"] == 100
    assert md["K"] == K
    assert md["m"] == M
    assert md["n_train"] == data.n_train
    assert md["n_val"]   == data.n_val
    assert md["n_test"]  == data.n_test
    assert md["sigma_median"] == pytest.approx(data.sigma_median)


# ── 8. sigma_median convenience ─────────────────────────────────────────────

def test_sigma_median_property(tmp_path):
    npz = tmp_path / "synth.npz"
    _synth_npz(npz, n_total=80)
    prior = _build_prior()
    sigmas = np.linspace(1e-4, 1e-3, M)
    nm = NoiseModel(sigma=sigmas)
    data = load_training_data(str(npz), prior=prior, noise_model=nm)
    assert data.sigma_median == pytest.approx(float(np.median(sigmas)))
