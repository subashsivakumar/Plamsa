"""Tests for forward_surrogate.base — ABC contract.

These tests defend the interface that both PCESurrogate and MLPSurrogate
must honour:
- abstractness is enforced (ABC cannot instantiate, and an incomplete
  subclass raises at construction);
- a complete subclass instantiates;
- FitReport accepts the documented field set including the optional
  ``val_rmse=None`` case for PCE.
"""
from __future__ import annotations

import numpy as np
import pytest

from forward_surrogate.base import ForwardSurrogate, FitReport


# ── 1. ABC cannot be instantiated directly ──────────────────────────────────

def test_abc_cannot_instantiate():
    with pytest.raises(TypeError):
        ForwardSurrogate()  # type: ignore[abstract]


# ── 2. Incomplete subclass cannot instantiate ───────────────────────────────

class _IncompleteSurrogate(ForwardSurrogate):
    """Missing predict, jacobian, save, load, n_params, n_obs."""
    def fit(self, data):
        return FitReport(
            surrogate_name="incomplete", train_rmse=0.0, val_rmse=None,
            n_train=0, n_val=0, fit_time_sec=0.0,
        )


def test_incomplete_subclass_cannot_instantiate():
    with pytest.raises(TypeError):
        _IncompleteSurrogate()  # type: ignore[abstract]


# ── 3. Complete subclass instantiates ───────────────────────────────────────

class _DummySurrogate(ForwardSurrogate):
    """Minimal complete subclass used to exercise the ABC contract.

    Not a real surrogate — predict returns zeros, jacobian returns zeros.
    Used only in tests.
    """
    def __init__(self, K: int = 5, m: int = 32):
        self._K = int(K)
        self._m = int(m)

    def fit(self, data) -> FitReport:
        return FitReport(
            surrogate_name=type(self).__name__,
            train_rmse=0.0, val_rmse=None,
            n_train=0, n_val=0, fit_time_sec=0.0,
        )

    def predict(self, theta):
        theta = np.asarray(theta, dtype=float)
        if theta.ndim == 1:
            return np.zeros(self._m)
        return np.zeros((theta.shape[0], self._m))

    def jacobian(self, theta):
        return np.zeros((self._m, self._K))

    def save(self, path: str) -> None:  # no-op for the dummy
        pass

    @classmethod
    def load(cls, path: str) -> "ForwardSurrogate":
        return cls()

    @property
    def n_params(self) -> int:
        return self._K

    @property
    def n_obs(self) -> int:
        return self._m


def test_complete_subclass_instantiates():
    surr = _DummySurrogate(K=5, m=32)
    assert surr.n_params == 5
    assert surr.n_obs == 32


def test_predict_shape_single():
    surr = _DummySurrogate(K=5, m=32)
    y = surr.predict(np.zeros(5))
    assert y.shape == (32,)


def test_predict_shape_batch():
    surr = _DummySurrogate(K=5, m=32)
    y = surr.predict(np.zeros((7, 5)))
    assert y.shape == (7, 32)


def test_jacobian_shape():
    surr = _DummySurrogate(K=5, m=32)
    J = surr.jacobian(np.zeros(5))
    assert J.shape == (32, 5)


def test_repr_contains_K_and_m():
    surr = _DummySurrogate(K=4, m=10)
    r = repr(surr)
    assert "K=4" in r
    assert "m=10" in r


# ── 4. FitReport contract ───────────────────────────────────────────────────

def test_fit_report_pce_shape():
    """PCE convention: val_rmse=None, n_val=0."""
    rep = FitReport(
        surrogate_name="PCESurrogate",
        train_rmse=1.5e-3,
        val_rmse=None,
        n_train=2000, n_val=0,
        fit_time_sec=12.3,
        extras={"loo_per_output": np.zeros(32), "active_terms_total": 250},
    )
    assert rep.surrogate_name == "PCESurrogate"
    assert rep.val_rmse is None
    assert rep.n_val == 0
    assert "loo_per_output" in rep.extras


def test_fit_report_mlp_shape():
    """MLP convention: val_rmse is a real number, n_val > 0."""
    rep = FitReport(
        surrogate_name="MLPSurrogate",
        train_rmse=8e-4,
        val_rmse=1.1e-3,
        n_train=1500, n_val=500,
        fit_time_sec=45.6,
        extras={"per_restart_val_rmse": [1.5e-3, 1.1e-3, 1.4e-3],
                "best_restart_index": 1},
    )
    assert rep.surrogate_name == "MLPSurrogate"
    assert rep.val_rmse > 0
    assert rep.n_val == 500
    assert rep.extras["best_restart_index"] == 1


def test_fit_report_default_extras_is_empty_dict():
    rep = FitReport(
        surrogate_name="X", train_rmse=0.0, val_rmse=None,
        n_train=0, n_val=0, fit_time_sec=0.0,
    )
    assert rep.extras == {}
