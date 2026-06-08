"""base.py — Abstract base class for the Phase 9 forward surrogates.

Both candidates (PCESurrogate, MLPSurrogate) implement the same interface so
that downstream code (the Phase 10 NUTS log-posterior, the Phase 11/12
identifiability eigenspectrum analysis) is surrogate-agnostic.

Interface contract
------------------
- ``predict(theta) -> y_hat`` reproduces the gs_solver ForwardModel ``__call__``
  signature: shape (K,) input → (m,) output, with an optional batched
  (N, K) → (N, m) path.
- ``jacobian(theta) -> J`` returns ∂y_hat/∂θ ∈ ℝ^(m×K) at a single θ.
- ``fit(data) -> FitReport`` is the ONE place the surrogate sees the training
  set.  After fit, the surrogate is stateless: predict/jacobian are pure
  functions of θ given the fitted parameters.
- ``save(path)`` / ``load(path)`` use a DIRECTORY layout, not a single file.
  Subclasses MUST write:
      <path>/state.pkl        — pickled fitted state (or framework-native
                                 serialization, e.g. equinox tree)
      <path>/metadata.json    — hyperparameters + version stamps + fit metrics
  Loading reads both; missing either file is a clean error.

Why directory and not a single .pkl
-----------------------------------
- The thesis must be reproducible six months later.  A sidecar JSON with
  package versions, hyperparameters, and the FitReport is human-readable and
  survives pickle-protocol changes.
- JAX/equinox PyTrees serialize better through equinox's own format than
  through generic pickle.
- chaospy polynomial objects are large; keeping them in a dedicated file
  makes diffs against config metadata trivial.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    # data.TrainingData is only needed for type checking; importing it at
    # module load time would create a circular dep with __init__.py.
    from forward_surrogate.data import TrainingData  # noqa: F401


# ── Fit report ───────────────────────────────────────────────────────────────

@dataclass
class FitReport:
    """Summary of what ``ForwardSurrogate.fit`` produced.

    Stored in artifact metadata so the run is auditable: which surrogate
    was trained on how many samples for how long, with what surrogate-specific
    diagnostic info (LOO error for PCE, per-restart val RMSE for MLP, etc.).

    Attributes
    ----------
    surrogate_name : str
        Class name of the surrogate (``"PCESurrogate"``, ``"MLPSurrogate"``).
    train_rmse : float
        Final training-set RMSE (overall, scalar).  For PCE this is the
        regression residual on (train ∪ val).  For MLP this is the in-sample
        loss at the best-restart checkpoint.
    val_rmse : float | None
        Held-out validation RMSE.  ``None`` for PCE (uses LOO internally over
        train ∪ val; no separate val split).  Real number for MLP.
    n_train : int
        Number of θ used for the fit.  For PCE this is len(train) + len(val);
        for MLP this is len(train) only (val is reserved for early stop /
        restart selection).
    n_val : int
        Number of θ in the val split that the surrogate used internally.
        ``0`` for PCE; positive for MLP.
    fit_time_sec : float
        Wall time of the fit() call.
    extras : dict
        Surrogate-specific bag.  PCE: per-output LOO error vector,
        active-basis counts, sparsity ratio.  MLP: per-restart val RMSEs,
        best-restart index, final training loss curve summary.
    """
    surrogate_name: str
    train_rmse:     float
    val_rmse:       float | None
    n_train:        int
    n_val:          int
    fit_time_sec:   float
    extras:         dict = field(default_factory=dict)


# ── Abstract surrogate ───────────────────────────────────────────────────────

class ForwardSurrogate(ABC):
    """Abstract base class for forward surrogates G̃: θ ∈ ℝ^K → ŷ ∈ ℝ^m.

    Reproduces the gs_solver ForwardModel public surface (``predict``,
    ``jacobian``) but is cheap, autodiff-friendly, and serializable.

    Stateless contract
    ------------------
    After ``fit()`` returns, ``predict`` and ``jacobian`` MUST be pure
    functions of θ given the fitted state.  No hidden mutation; no warm-start
    state across calls.  This mirrors the same contract on
    ``gs_solver.forward_model.ForwardModel`` and is required so the Phase 11
    Fisher matrix is well-defined.
    """

    # ── fit / predict / jacobian ────────────────────────────────────────────

    @abstractmethod
    def fit(self, data: "TrainingData") -> FitReport:
        """Train the surrogate on a TrainingData bundle.

        Implementations MUST use ``data.y_train_clean`` (the noiseless map
        target).  ``data.y_train_noisy`` is stored for downstream noise
        studies and is NOT to be used as a fit target in Phase 9.

        PCE: trains on ``concatenate([train, val])`` with internal LOO model
        selection; MLP: trains on ``train`` only, uses ``val`` for early
        stopping and best-restart selection.

        Returns a FitReport recording the fit summary (used by the run
        artifact for reproducibility).
        """

    @abstractmethod
    def predict(self, theta: np.ndarray) -> np.ndarray:
        """Evaluate G̃(θ).

        Parameters
        ----------
        theta : ndarray, shape (K,) or (N, K)
            Profile parameter vector(s) in PHYSICAL units (the same units
            ``gs_solver.ForwardModel`` consumes; the surrogate handles any
            internal reparameterization).

        Returns
        -------
        y_hat : ndarray, shape (m,) for a single θ or (N, m) for a batch.
        """

    @abstractmethod
    def jacobian(self, theta: np.ndarray) -> np.ndarray:
        """Evaluate ∂G̃/∂θ at a single θ.

        Parameters
        ----------
        theta : ndarray, shape (K,)
            Single profile parameter vector in PHYSICAL units.

        Returns
        -------
        J : ndarray, shape (m, K)
            Jacobian in physical units.  Used by metrics.py to compute the
            Fisher information J^T Σ^{-1} J and compare against the
            true-solver FD Jacobian.
        """

    # ── save / load ─────────────────────────────────────────────────────────

    @abstractmethod
    def save(self, path: str) -> None:
        """Write the fitted state to a DIRECTORY at ``path``.

        Subclasses MUST write at least:
            ``<path>/state.pkl``     — fitted state (pickle or framework-native)
            ``<path>/metadata.json`` — hyperparameters, version stamps, FitReport

        The directory is created if absent.  Overwriting an existing
        directory should preserve other files in it.
        """

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> "ForwardSurrogate":
        """Load a fitted surrogate from a directory written by ``save``.

        Raises FileNotFoundError if either ``state.pkl`` or ``metadata.json``
        is missing.  Raises ValueError if the saved class name does not
        match ``cls.__name__``.
        """

    # ── shape properties ────────────────────────────────────────────────────

    @property
    @abstractmethod
    def n_params(self) -> int:
        """Dimension K of the input θ."""

    @property
    @abstractmethod
    def n_obs(self) -> int:
        """Dimension m of the output y."""

    # ── default __repr__ ────────────────────────────────────────────────────

    def __repr__(self) -> str:
        try:
            shape = f"K={self.n_params}, m={self.n_obs}"
        except Exception:  # un-fitted surrogate
            shape = "unfitted"
        return f"{type(self).__name__}({shape})"
