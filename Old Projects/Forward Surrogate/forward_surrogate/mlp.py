"""mlp.py — Small MLP forward surrogate (Candidate B).

3 hidden layers × 64 units, tanh activation, MSE loss, Adam via Optax.
Equinox is the chosen JAX framework (sign-off decision #1: single PyTree,
no init/apply ceremony, ``jax.jacobian`` works without extra plumbing).

Input/output normalization
--------------------------
Inputs and outputs span very different scales (θ ~ 1e6, y ~ 1e-3) so
both are z-score normalised against the TRAINING set:
    ξ = (θ − μ_in)  / σ_in,     η = (y − μ_out) / σ_out.
The MLP learns η = f(ξ); predict/jacobian invert the transforms.

Restart selection (sign-off decision: control seed variance)
------------------------------------------------------------
Train ``n_restarts`` independent fits with different init seeds; keep the
one with the lowest VAL-set RMSE.  Val is the 20% slice from data.py.
This is the explicit asymmetry counterpart of PCE consuming val for its
LARS-CV (documented in data.py).

Save / load
-----------
Directory layout:
    <path>/state.pkl     — pickled (model PyTree, μ_in, σ_in, μ_out, σ_out,
                            architecture hyperparameters, restart metadata)
    <path>/metadata.json — hyperparameters + version stamps + FitReport
Equinox Modules pickle without ceremony, so we use stdlib pickle.
"""
from __future__ import annotations

import json
import pickle
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import optax

from forward_surrogate.base import ForwardSurrogate, FitReport

if TYPE_CHECKING:
    from forward_surrogate.data import TrainingData
    from gs_solver.dataset import PriorSpec


# ── Equinox MLP module ───────────────────────────────────────────────────────

class _MLP(eqx.Module):
    """3-hidden-layer MLP, tanh activations.

    Architecture: K → n_hidden → n_hidden → n_hidden → m  (3 hidden affine
    layers + 1 output affine layer = 4 Linear modules total).
    """
    layers: list

    def __init__(self, K: int, m: int, n_hidden: int, n_layers: int, key):
        keys = jax.random.split(key, n_layers + 1)
        sizes = [int(K)] + [int(n_hidden)] * int(n_layers) + [int(m)]
        self.layers = [
            eqx.nn.Linear(sizes[i], sizes[i + 1], key=keys[i])
            for i in range(len(sizes) - 1)
        ]

    def __call__(self, xi):
        x = xi
        for layer in self.layers[:-1]:
            x = jnp.tanh(layer(x))
        return self.layers[-1](x)


# ── Training step ───────────────────────────────────────────────────────────

def _make_train_step(optimizer):
    """Build a JIT-compiled SGD step that closes over the optimizer."""
    @eqx.filter_jit
    def step(model, opt_state, xi_batch, eta_batch):
        def loss_fn(m):
            y_pred = jax.vmap(m)(xi_batch)
            return jnp.mean((y_pred - eta_batch) ** 2)
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
        updates, new_opt_state = optimizer.update(
            grads, opt_state, eqx.filter(model, eqx.is_array)
        )
        new_model = eqx.apply_updates(model, updates)
        return new_model, new_opt_state, loss
    return step


# ── MLPSurrogate ─────────────────────────────────────────────────────────────

class MLPSurrogate(ForwardSurrogate):
    """Small MLP forward surrogate (Candidate B)."""

    def __init__(
        self,
        prior: "PriorSpec",
        n_hidden:    int = 64,
        n_layers:    int = 3,
        n_restarts:  int = 3,
        max_steps:   int = 8000,
        batch_size:  int = 64,
        lr:          float = 1e-3,
        seed_base:   int = 0,
        early_stop_patience: int = 0,   # 0 disables early stopping
        val_eval_every: int = 100,
    ) -> None:
        self._K           = int(prior.n_params)
        self._prior_mean  = np.asarray(prior.mean, dtype=float).copy()
        self._prior_sigma = np.sqrt(np.diag(np.asarray(prior.cov, dtype=float)))
        self._n_hidden    = int(n_hidden)
        self._n_layers    = int(n_layers)
        self._n_restarts  = int(n_restarts)
        self._max_steps   = int(max_steps)
        self._batch_size  = int(batch_size)
        self._lr          = float(lr)
        self._seed_base   = int(seed_base)
        self._early_stop_patience = int(early_stop_patience)
        self._val_eval_every      = int(val_eval_every)

        # Filled by fit():
        self._m: int | None = None
        self._model: _MLP | None = None
        self._mu_in:    np.ndarray | None = None
        self._sigma_in: np.ndarray | None = None
        self._mu_out:   np.ndarray | None = None
        self._sigma_out: np.ndarray | None = None
        self._fit_report: FitReport | None = None
        self._per_restart_val_rmse: list[float] = []
        self._best_restart_index:   int | None = None

    # ── shape properties ─────────────────────────────────────────────────────

    @property
    def n_params(self) -> int:
        return self._K

    @property
    def n_obs(self) -> int:
        if self._m is None:
            raise RuntimeError("MLPSurrogate is not fitted.")
        return self._m

    # ── normalisations ───────────────────────────────────────────────────────

    def _to_xi(self, theta: np.ndarray) -> np.ndarray:
        return (np.asarray(theta, dtype=float) - self._mu_in) / self._sigma_in

    def _from_eta(self, eta: np.ndarray) -> np.ndarray:
        return self._mu_out + np.asarray(eta) * self._sigma_out

    # ── fit ──────────────────────────────────────────────────────────────────

    def fit(self, data: "TrainingData") -> FitReport:
        """Train ``n_restarts`` MLPs and keep the one with the lowest val RMSE."""
        if self._K != data.K:
            raise ValueError(f"data.K={data.K} ≠ prior.n_params={self._K}.")
        m = data.m
        self._m = m

        # Normalisations from the TRAINING set
        self._mu_in    = data.theta_train.mean(axis=0)
        self._sigma_in = data.theta_train.std(axis=0)  + 1e-12
        self._mu_out   = data.y_train_clean.mean(axis=0)
        self._sigma_out = data.y_train_clean.std(axis=0) + 1e-12

        xi_train = (data.theta_train - self._mu_in) / self._sigma_in
        eta_train = (data.y_train_clean - self._mu_out) / self._sigma_out
        xi_val   = (data.theta_val   - self._mu_in) / self._sigma_in
        eta_val  = (data.y_val_clean  - self._mu_out) / self._sigma_out

        xi_train_j  = jnp.asarray(xi_train)
        eta_train_j = jnp.asarray(eta_train)
        xi_val_j    = jnp.asarray(xi_val)
        eta_val_j   = jnp.asarray(eta_val)

        n_train = xi_train_j.shape[0]
        K = data.K

        optimizer = optax.adam(self._lr)
        train_step = _make_train_step(optimizer)

        best_model: _MLP | None = None
        best_val_rmse_norm = float("inf")
        per_restart: list[float] = []

        t0 = time.perf_counter()
        for r in range(self._n_restarts):
            key = jax.random.PRNGKey(self._seed_base + r * 7919)
            init_key, batch_key = jax.random.split(key)
            model = _MLP(K, m, self._n_hidden, self._n_layers, init_key)
            opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

            best_val_this_restart = float("inf")
            best_model_this_restart = model
            patience_counter = 0

            for step in range(self._max_steps):
                batch_key, sub = jax.random.split(batch_key)
                idx = jax.random.choice(
                    sub, n_train, shape=(self._batch_size,), replace=False
                )
                xi_b  = xi_train_j[idx]
                eta_b = eta_train_j[idx]
                model, opt_state, _loss = train_step(model, opt_state, xi_b, eta_b)

                # Periodic val evaluation
                if (step + 1) % self._val_eval_every == 0:
                    val_mse = float(jnp.mean(
                        (jax.vmap(model)(xi_val_j) - eta_val_j) ** 2
                    ))
                    if val_mse < best_val_this_restart:
                        best_val_this_restart   = val_mse
                        best_model_this_restart = model
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if (self._early_stop_patience > 0
                                and patience_counter >= self._early_stop_patience):
                            break

            # If we never evaluated val (e.g. max_steps < val_eval_every),
            # fall back to the final model.
            if best_val_this_restart == float("inf"):
                val_mse = float(jnp.mean(
                    (jax.vmap(model)(xi_val_j) - eta_val_j) ** 2
                ))
                best_val_this_restart   = val_mse
                best_model_this_restart = model

            val_rmse_norm = float(np.sqrt(best_val_this_restart))
            per_restart.append(val_rmse_norm)
            if val_rmse_norm < best_val_rmse_norm:
                best_val_rmse_norm = val_rmse_norm
                best_model = best_model_this_restart
                self._best_restart_index = r

        if best_model is None:
            raise RuntimeError("MLPSurrogate.fit: no restart produced a model.")

        self._model = best_model
        self._per_restart_val_rmse = per_restart
        fit_time = time.perf_counter() - t0

        # Physical-unit RMSEs for the FitReport
        y_pred_train_phys = self.predict(data.theta_train)
        y_pred_val_phys   = self.predict(data.theta_val)
        train_rmse = float(np.sqrt(
            np.mean((y_pred_train_phys - data.y_train_clean) ** 2)
        ))
        val_rmse_phys = float(np.sqrt(
            np.mean((y_pred_val_phys - data.y_val_clean) ** 2)
        ))

        report = FitReport(
            surrogate_name=type(self).__name__,
            train_rmse=train_rmse,
            val_rmse=val_rmse_phys,
            n_train=int(n_train),
            n_val=int(xi_val.shape[0]),
            fit_time_sec=float(fit_time),
            extras={
                "n_hidden":     self._n_hidden,
                "n_layers":     self._n_layers,
                "n_restarts":   self._n_restarts,
                "max_steps":    self._max_steps,
                "batch_size":   self._batch_size,
                "lr":           self._lr,
                "seed_base":    self._seed_base,
                "best_restart_index":      int(self._best_restart_index)
                                            if self._best_restart_index is not None
                                            else -1,
                "per_restart_val_rmse_normalised": list(per_restart),
                "best_val_rmse_normalised": float(best_val_rmse_norm),
            },
        )
        self._fit_report = report
        return report

    # ── predict ──────────────────────────────────────────────────────────────

    def predict(self, theta: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("MLPSurrogate is not fitted.")
        theta = np.asarray(theta, dtype=float)
        single = (theta.ndim == 1)
        if single:
            xi = self._to_xi(theta)
            eta = np.asarray(self._model(jnp.asarray(xi)))
            return self._from_eta(eta)
        xi = self._to_xi(theta)
        eta_batch = np.asarray(jax.vmap(self._model)(jnp.asarray(xi)))
        return self._from_eta(eta_batch)

    # ── jacobian ─────────────────────────────────────────────────────────────

    def jacobian(self, theta: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("MLPSurrogate is not fitted.")
        theta = np.asarray(theta, dtype=float).ravel()
        xi = self._to_xi(theta)
        J_norm = np.asarray(jax.jacobian(self._model)(jnp.asarray(xi)))
        # Chain rule: y = μ_out + σ_out ⊙ f(ξ); ξ = (θ − μ_in) / σ_in
        # ∂y_i/∂θ_j = σ_out_i · (∂f_i/∂ξ_j) / σ_in_j
        return self._sigma_out[:, None] * J_norm / self._sigma_in[None, :]

    # ── save / load ──────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        if self._model is None:
            raise RuntimeError("MLPSurrogate is not fitted; nothing to save.")
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        state = {
            "model":      self._model,
            "mu_in":      self._mu_in,
            "sigma_in":   self._sigma_in,
            "mu_out":     self._mu_out,
            "sigma_out":  self._sigma_out,
            "K":          self._K,
            "m":          self._m,
            "best_restart_index":     self._best_restart_index,
            "per_restart_val_rmse":   self._per_restart_val_rmse,
        }
        with open(p / "state.pkl", "wb") as f:
            pickle.dump(state, f)

        meta = {
            "class":      "MLPSurrogate",
            "n_hidden":   self._n_hidden,
            "n_layers":   self._n_layers,
            "n_restarts": self._n_restarts,
            "max_steps":  self._max_steps,
            "batch_size": self._batch_size,
            "lr":         self._lr,
            "seed_base":  self._seed_base,
            "early_stop_patience": self._early_stop_patience,
            "val_eval_every":      self._val_eval_every,
            "fit_report": asdict(self._fit_report) if self._fit_report else None,
            "library_versions": {
                "jax":     jax.__version__,
                "equinox": eqx.__version__,
                "optax":   optax.__version__,
                "numpy":   np.__version__,
            },
        }
        with open(p / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2,
                     default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))

    @classmethod
    def load(cls, path: str) -> "MLPSurrogate":
        from gs_solver.dataset import PriorSpec
        p = Path(path)
        if not (p / "state.pkl").exists() or not (p / "metadata.json").exists():
            raise FileNotFoundError(
                f"MLPSurrogate.load requires both state.pkl and metadata.json "
                f"under {p!s}."
            )
        with open(p / "state.pkl", "rb") as f:
            state = pickle.load(f)
        with open(p / "metadata.json") as f:
            meta = json.load(f)
        if meta.get("class") != "MLPSurrogate":
            raise ValueError(
                f"Saved class is {meta.get('class')!r}, not 'MLPSurrogate'."
            )

        # Reconstruct a minimal PriorSpec for the constructor; the saved
        # μ_in/σ_in/μ_out/σ_out from training are what predict/jacobian use.
        K = state["K"]
        mu_in    = state["mu_in"]
        sigma_in = state["sigma_in"]
        prior_stub = PriorSpec(
            mean=mu_in,
            cov=np.diag(sigma_in ** 2),
            cov_inv=np.diag(1.0 / sigma_in ** 2),
            bounds=(mu_in - 20 * sigma_in, mu_in + 20 * sigma_in),
        )
        obj = cls(
            prior=prior_stub,
            n_hidden=meta["n_hidden"],
            n_layers=meta["n_layers"],
            n_restarts=meta["n_restarts"],
            max_steps=meta["max_steps"],
            batch_size=meta["batch_size"],
            lr=meta["lr"],
            seed_base=meta["seed_base"],
            early_stop_patience=meta.get("early_stop_patience", 0),
            val_eval_every=meta.get("val_eval_every", 100),
        )
        obj._model      = state["model"]
        obj._mu_in      = state["mu_in"]
        obj._sigma_in   = state["sigma_in"]
        obj._mu_out     = state["mu_out"]
        obj._sigma_out  = state["sigma_out"]
        obj._m          = state["m"]
        obj._best_restart_index    = state.get("best_restart_index")
        obj._per_restart_val_rmse  = state.get("per_restart_val_rmse", [])
        return obj
