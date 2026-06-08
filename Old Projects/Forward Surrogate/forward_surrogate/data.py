"""data.py — Shared training data contract for the Phase 9 bake-off.

A single TrainingData object is the SINGLE source of truth that both
PCESurrogate.fit and MLPSurrogate.fit see.  Identical splits, identical
noise realization, identical noise model.  This is the structural enforcement
of the "same data, same tests" hard constraint from Surrogate Strategy.

Clean vs. noisy y semantics (CRITICAL — issue (A) from sign-off)
----------------------------------------------------------------
- ``y_*_clean``  is the noiseless forward-map output (G(θ)).  It is the FIT
  target for both surrogates in Phase 9, and the truth signal against which
  surrogate predict-error is measured.
- ``y_*_noisy``  is one FIXED noise realization, y_clean + ε, ε ~ N(0, Σ_rep)
  where Σ_rep is the representative noise covariance held in
  ``noise_model``.  Stored for downstream Phase 10/11 studies (e.g.
  noise-robustness; SBC re-runs need a "what would an observed y look like").
  NOT used as a surrogate fit target.

Why a representative noise model
--------------------------------
In gs_solver the noise σ depends on the magnitude of y_clean
(σ_i = max(rel · |y_i|, floor)).  For the Phase 9 noise-floor benchmark to
be coherent we need a SINGLE σ that defines "the noise floor of the
diagnostic system."  Convention: construct ``noise_model`` once at the
prior mean θ₀ outside this module and pass it in.  All samples then share
the same Σ.  Calling code is responsible for this; load_training_data only
applies the model it is given.

Split convention (issue (B) from sign-off)
-----------------------------------------
60/20/20 train/val/test, deterministic from ``split_seed``.
- PCE uses train ∪ val as its fit data; its model selection is internal
  (hybrid LOO).  ``n_val=0`` in its FitReport.
- MLP uses train for SGD and val for early stopping + best-of-N-restarts
  selection.  Test is pristine for measure/decide on BOTH surrogates.
- The asymmetry (PCE peeks at val, MLP does not peek at test) is
  acknowledged in the artifact under ``notes``.

Reproducibility (issue (E) from sign-off)
----------------------------------------
- ``split_seed`` controls the train/val/test partition.
- ``noise_seed`` controls the noise realization in y_*_noisy.
- Both are stored in ``metadata`` and serialized into the artifact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# These imports require gs_solver on sys.path — see conftest.py.
from gs_solver.dataset     import PriorSpec
from gs_solver.diagnostics import NoiseModel


# ── Training data container ──────────────────────────────────────────────────

@dataclass
class TrainingData:
    """The (θ, y) bundle shared by PCE and MLP fits.

    Both clean and noisy y are kept for ALL three splits.  In Phase 9, fits
    consume ``_clean`` only; noisy y are reserved for downstream studies.

    All arrays use NumPy's default float64 unless documented otherwise.
    """
    # Inputs — same physical θ space the gs_solver ForwardModel consumes
    theta_train: np.ndarray             # (n_tr, K)
    theta_val:   np.ndarray             # (n_v,  K)
    theta_test:  np.ndarray             # (n_te, K)

    # Noiseless outputs (the fit target)
    y_train_clean: np.ndarray           # (n_tr, m)
    y_val_clean:   np.ndarray           # (n_v,  m)
    y_test_clean:  np.ndarray           # (n_te, m)

    # Fixed noise realization (for downstream studies, not Phase 9 fits)
    y_train_noisy: np.ndarray           # (n_tr, m)
    y_val_noisy:   np.ndarray           # (n_v,  m)
    y_test_noisy:  np.ndarray           # (n_te, m)

    # Shared resources
    prior:       PriorSpec
    noise_model: NoiseModel             # representative Σ — same for every sample

    # Provenance
    metadata: dict = field(default_factory=dict)

    # ── shape conveniences ──────────────────────────────────────────────────

    @property
    def K(self) -> int:
        """Input dimension (number of profile coefficients)."""
        return int(self.theta_train.shape[1])

    @property
    def m(self) -> int:
        """Output dimension (number of scalar sensor observations)."""
        return int(self.y_train_clean.shape[1])

    @property
    def n_train(self) -> int:
        return int(self.theta_train.shape[0])

    @property
    def n_val(self) -> int:
        return int(self.theta_val.shape[0])

    @property
    def n_test(self) -> int:
        return int(self.theta_test.shape[0])

    @property
    def n_total(self) -> int:
        return self.n_train + self.n_val + self.n_test

    @property
    def sigma_median(self) -> float:
        """Median per-observation σ — the headline "noise floor" used by
        the decision rule's criterion (b)."""
        return float(np.median(self.noise_model.sigma))

    def __post_init__(self) -> None:
        # Shape consistency — defend against accidental cross-wiring
        K = self.theta_train.shape[1]
        for name, arr in [("theta_val", self.theta_val), ("theta_test", self.theta_test)]:
            if arr.ndim != 2 or arr.shape[1] != K:
                raise ValueError(
                    f"{name} has shape {arr.shape}; expected (*, {K})."
                )
        m = self.y_train_clean.shape[1]
        for name, arr in [
            ("y_val_clean", self.y_val_clean),
            ("y_test_clean", self.y_test_clean),
            ("y_train_noisy", self.y_train_noisy),
            ("y_val_noisy",   self.y_val_noisy),
            ("y_test_noisy",  self.y_test_noisy),
        ]:
            if arr.ndim != 2 or arr.shape[1] != m:
                raise ValueError(
                    f"{name} has shape {arr.shape}; expected (*, {m}).")
        for a, b in [
            (self.theta_train, self.y_train_clean),
            (self.theta_val,   self.y_val_clean),
            (self.theta_test,  self.y_test_clean),
            (self.theta_train, self.y_train_noisy),
            (self.theta_val,   self.y_val_noisy),
            (self.theta_test,  self.y_test_noisy),
        ]:
            if a.shape[0] != b.shape[0]:
                raise ValueError(
                    f"θ/y split sizes disagree: {a.shape[0]} vs {b.shape[0]}."
                )
        if self.noise_model.sigma.shape[0] != m:
            raise ValueError(
                f"noise_model.sigma has {self.noise_model.sigma.shape[0]} "
                f"entries; expected {m}."
            )
        if self.prior.n_params != K:
            raise ValueError(
                f"prior.n_params ({self.prior.n_params}) does not match K ({K})."
            )


# ── Loader ───────────────────────────────────────────────────────────────────

def load_training_data(
    npz_path: str,
    prior: PriorSpec,
    noise_model: NoiseModel,
    val_fraction:  float = 0.2,
    test_fraction: float = 0.2,
    split_seed:    int   = 0,
    noise_seed:    int   = 1,
) -> TrainingData:
    """Load a SyntheticDatasetGenerator .npz, split, and noise-realize.

    Parameters
    ----------
    npz_path : str
        Path to a ``.npz`` produced by
        ``gs_solver.dataset.SyntheticDatasetGenerator.generate``.
        Required arrays: ``theta`` (n_valid, K), ``y_pred`` (n_valid, m).
        (Only converged samples are stored, so n_valid is already the
        usable count.)
    prior : PriorSpec
        The same prior the dataset was generated under.  Used by
        downstream surrogates and the edge-of-prior stress test.
    noise_model : NoiseModel
        Representative diagnostic noise model.  Convention: built from
        y_clean at the prior mean so σ_i defines "the system noise floor."
        ``noise_model.sigma.shape[0]`` must equal y_pred.shape[1].
    val_fraction, test_fraction : float
        Fractions of the dataset reserved for val and test, respectively.
        Defaults give the 60/20/20 split locked in by issue (B) from
        sign-off.  Both must be in (0, 1) and sum to < 1.
    split_seed : int
        Seed for the train/val/test shuffle.  Deterministic.
    noise_seed : int
        Seed for the fixed noise realization placed in y_*_noisy.
        Independent from split_seed so noise can be re-drawn without
        re-splitting (useful for downstream robustness studies).

    Returns
    -------
    TrainingData with all six y arrays populated and metadata recording
    the seeds and per-split counts.

    Raises
    ------
    FileNotFoundError if ``npz_path`` is missing.
    ValueError on fraction validation failures or shape mismatches.
    """
    npz_path = str(npz_path)
    if not Path(npz_path).is_file():
        raise FileNotFoundError(f".npz file not found: {npz_path}")

    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}.")
    if not (0.0 < test_fraction < 1.0):
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}.")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError(
            f"val_fraction + test_fraction = {val_fraction + test_fraction} "
            "≥ 1 — no room left for training."
        )

    arrs   = np.load(npz_path)
    theta  = np.asarray(arrs["theta"],  dtype=float)
    y_pred = np.asarray(arrs["y_pred"], dtype=float)

    if theta.ndim != 2 or y_pred.ndim != 2 or theta.shape[0] != y_pred.shape[0]:
        raise ValueError(
            f"Malformed npz: theta.shape={theta.shape}, "
            f"y_pred.shape={y_pred.shape}; expected (n, K) and (n, m)."
        )
    n_total, K = theta.shape
    m = y_pred.shape[1]
    if noise_model.sigma.shape[0] != m:
        raise ValueError(
            f"noise_model has {noise_model.sigma.shape[0]} sigmas; "
            f"npz outputs are dimension {m}."
        )
    if prior.n_params != K:
        raise ValueError(
            f"prior.n_params={prior.n_params} but npz has K={K}."
        )

    # Deterministic shuffle + 60/20/20 partition
    rng_split = np.random.default_rng(int(split_seed))
    perm      = rng_split.permutation(n_total)
    n_test = int(round(test_fraction * n_total))
    n_val  = int(round(val_fraction  * n_total))
    n_train = n_total - n_val - n_test
    if n_train <= 0 or n_val <= 0 or n_test <= 0:
        raise ValueError(
            f"Split produced non-positive counts: train={n_train}, "
            f"val={n_val}, test={n_test} (n_total={n_total})."
        )
    idx_train = perm[:n_train]
    idx_val   = perm[n_train:n_train + n_val]
    idx_test  = perm[n_train + n_val:n_train + n_val + n_test]

    theta_train = theta[idx_train]
    theta_val   = theta[idx_val]
    theta_test  = theta[idx_test]
    y_train_clean = y_pred[idx_train]
    y_val_clean   = y_pred[idx_val]
    y_test_clean  = y_pred[idx_test]

    # Fixed noise realization
    sigma = noise_model.sigma
    rng_noise = np.random.default_rng(int(noise_seed))
    y_train_noisy = y_train_clean + rng_noise.standard_normal(y_train_clean.shape) * sigma
    y_val_noisy   = y_val_clean   + rng_noise.standard_normal(y_val_clean.shape  ) * sigma
    y_test_noisy  = y_test_clean  + rng_noise.standard_normal(y_test_clean.shape ) * sigma

    metadata = {
        "npz_path":       str(Path(npz_path).resolve()),
        "n_total":        n_total,
        "K":              K,
        "m":              m,
        "val_fraction":   float(val_fraction),
        "test_fraction":  float(test_fraction),
        "split_seed":     int(split_seed),
        "noise_seed":     int(noise_seed),
        "n_train":        n_train,
        "n_val":          n_val,
        "n_test":         n_test,
        "sigma_median":   float(np.median(sigma)),
    }

    return TrainingData(
        theta_train=theta_train, theta_val=theta_val, theta_test=theta_test,
        y_train_clean=y_train_clean, y_val_clean=y_val_clean, y_test_clean=y_test_clean,
        y_train_noisy=y_train_noisy, y_val_noisy=y_val_noisy, y_test_noisy=y_test_noisy,
        prior=prior, noise_model=noise_model,
        metadata=metadata,
    )
