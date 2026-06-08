"""pce.py — Sparse adaptive Polynomial Chaos Expansion surrogate (Candidate A).

Hermite polynomial basis on a standard-normal reparameterization
ξ = (θ − μ₀) / σ₀ of the Gaussian prior.  Truncation by hyperbolic q-norm
on the multi-index, then per-output sparse regression via Lars-CV — a
practical realisation of the Blatman–Sudret LARS + hybrid LOO scheme
named in Project Outline/Surrogate Strategy.

Per-output rationale (sign-off decision #2): K · m is small (~5·32) and
LARS sparsity differs between sensors with distinct frequency content,
so we fit one scalar chaospy expansion per sensor instead of a coupled
vector regression.

Jacobian is analytic via ``chaospy.gradient``; Sobol indices are analytic
via ``chaospy.Sens_m`` / ``chaospy.Sens_t``.  No finite differences,
no MC noise on either.

v1 assumption: the prior covariance C₀ is DIAGONAL.  This matches
``PriorSpec.default_prior`` and lets us reparameterize component-wise.
For non-diagonal C₀ we would need a Cholesky reparameterization;
the constructor raises on non-diagonal input.
"""
from __future__ import annotations

import json
import math
import pickle
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import chaospy as cp
from sklearn.linear_model import LarsCV

from forward_surrogate.base import ForwardSurrogate, FitReport

if TYPE_CHECKING:
    from forward_surrogate.data import TrainingData
    from gs_solver.dataset import PriorSpec


class PCESurrogate(ForwardSurrogate):
    """Sparse adaptive PCE forward surrogate."""

    def __init__(
        self,
        prior: "PriorSpec",
        max_degree:     int   = 8,
        q_norm:         float = 0.6,
        n_cv:           int   = 5,
        lars_max_iter:  int   = 500,
        lars_max_alphas: int  = 500,
        fit_mode:       str   = "lars_fixed",
        bs_min_degree:  int   = 1,
        bs_patience:    int   = 2,
    ) -> None:
        """
        Parameters
        ----------
        fit_mode : {"lars_fixed", "adaptive_bs"}
            ``lars_fixed``  – single LARS-CV fit on the full degree-``max_degree``,
                              q-norm-truncated basis.  The original Phase 9 recipe.
            ``adaptive_bs`` – Blatman–Sudret degree-wise adaptive sparse PCE
                              (Blatman & Sudret 2011).  Per output, iterate
                              ``p = bs_min_degree .. max_degree``; at each p,
                              run LARS-CV on the cumulative basis up to that
                              degree and track LOO; keep the best p (lowest
                              LOO).  Stop early after ``bs_patience``
                              consecutive non-improving degree increments.
                              Yields per-output expansions of typically
                              different effective degrees, with sparser fits
                              and tamer prior-tail extrapolation than
                              ``lars_fixed`` at high degree.
        bs_min_degree : int, default 1
            Starting degree for adaptive_bs.
        bs_patience : int, default 2
            Adaptive_bs early-stop threshold — consecutive non-improving
            degree steps before terminating.
        """
        cov = np.asarray(prior.cov, dtype=float)
        off = cov - np.diag(np.diag(cov))
        if cov.size > 0 and np.any(np.abs(off) > 1e-10 * (np.abs(cov).max() + 1e-30)):
            raise ValueError(
                "PCESurrogate v1 requires a DIAGONAL prior covariance "
                "(component-wise ξ = (θ − μ₀)/σ₀ reparameterization). "
                "Got off-diagonal entries of magnitude "
                f"{float(np.abs(off).max()):.3e}."
            )
        sigma0 = np.sqrt(np.diag(cov))
        if np.any(sigma0 <= 0):
            raise ValueError("Prior covariance has non-positive diagonal entries.")

        self._K              = int(prior.n_params)
        self._mu0            = np.asarray(prior.mean, dtype=float).copy()
        self._sigma0         = sigma0
        self._max_degree     = int(max_degree)
        self._q_norm         = float(q_norm)
        self._n_cv           = int(n_cv)
        self._lars_max_iter  = int(lars_max_iter)
        self._lars_max_alphas = int(lars_max_alphas)
        if fit_mode not in {"lars_fixed", "adaptive_bs"}:
            raise ValueError(
                f"fit_mode must be 'lars_fixed' or 'adaptive_bs', got {fit_mode!r}."
            )
        self._fit_mode       = str(fit_mode)
        self._bs_min_degree  = int(bs_min_degree)
        self._bs_patience    = int(bs_patience)

        # Joint standard-normal distribution → Hermite-orthogonal basis
        self._dist = cp.J(*[cp.Normal(0, 1) for _ in range(self._K)])
        self._expansion = cp.generate_expansion(
            self._max_degree, self._dist,
            cross_truncation=self._q_norm,
            normed=True,
        )

        # Filled by fit():
        self._m: int | None = None
        self._fitted_per_output: list = []
        self._grad_polys_per_output: list = []     # cached ∂poly/∂ξ; rebuilt on load
        self._fit_report: FitReport | None = None
        self._active_terms_per_output: list[int] = []
        self._loo_per_output: np.ndarray | None = None
        # For adaptive_bs: per-output chosen degree
        self._chosen_degree_per_output: list[int] | None = None

    # ── shape properties ─────────────────────────────────────────────────────

    @property
    def n_params(self) -> int:
        return self._K

    @property
    def n_obs(self) -> int:
        if self._m is None:
            raise RuntimeError("PCESurrogate is not fitted; .n_obs unknown.")
        return self._m

    # ── θ ↔ ξ ────────────────────────────────────────────────────────────────

    def _to_xi(self, theta: np.ndarray) -> np.ndarray:
        return (np.asarray(theta, dtype=float) - self._mu0) / self._sigma0

    # ── fit ──────────────────────────────────────────────────────────────────

    def fit(self, data: "TrainingData") -> FitReport:
        """Train one scalar PCE per sensor on train ∪ val.

        Dispatches on ``fit_mode``:
          - ``lars_fixed`` (default): one LARS-CV fit on the full degree-``max_degree`` basis.
          - ``adaptive_bs``: Blatman–Sudret degree-wise adaptive sparse PCE.

        PCE's internal model selection is LarsCV (a hybrid LOO/k-fold
        proxy), so the val split is consumed for fitting rather than
        held out for early-stopping (this is the symmetric counterpart of
        MLP using val for restart selection — documented as the deliberate
        asymmetry in TrainingData / data.py).
        """
        if self._fit_mode == "lars_fixed":
            return self._fit_lars_fixed(data)
        elif self._fit_mode == "adaptive_bs":
            return self._fit_blatman_sudret(data)
        else:
            raise ValueError(f"Unknown fit_mode: {self._fit_mode!r}")

    # ── LARS-fixed fitter (original Phase 9 recipe) ─────────────────────────

    def _fit_lars_fixed(self, data: "TrainingData") -> FitReport:
        theta = np.concatenate([data.theta_train, data.theta_val], axis=0)
        y     = np.concatenate([data.y_train_clean, data.y_val_clean], axis=0)
        n, K_check = theta.shape
        m = y.shape[1]
        if K_check != self._K:
            raise ValueError(f"Data K={K_check} does not match prior K={self._K}.")
        self._m = m

        xi   = self._to_xi(theta)
        xi_T = xi.T

        t0 = time.perf_counter()
        polys:    list = []
        n_active: list[int] = []
        loo_rmse: list[float] = []
        train_resid_sq = 0.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(m):
                y_i = y[:, i].astype(float)
                model = LarsCV(
                    cv=self._n_cv, max_iter=self._lars_max_iter,
                    max_n_alphas=self._lars_max_alphas, fit_intercept=False,
                )
                poly = cp.fit_regression(self._expansion, xi_T, y_i, model=model)
                polys.append(poly)
                coeffs = np.asarray(poly.coefficients).ravel()
                n_active.append(int(np.sum(np.abs(coeffs) > 1e-12)))

                if hasattr(model, "mse_path_") and model.mse_path_.size > 0:
                    cv_mse = float(np.min(model.mse_path_.mean(axis=1)))
                    loo_rmse.append(float(np.sqrt(max(cv_mse, 0.0))))
                else:
                    loo_rmse.append(float("nan"))

                y_pred = np.asarray(poly(*xi_T)).reshape(n)
                train_resid_sq += float(np.sum((y_pred - y_i) ** 2))

        train_rmse = float(np.sqrt(train_resid_sq / (n * m)))
        fit_time = time.perf_counter() - t0

        self._fitted_per_output       = polys
        self._active_terms_per_output = n_active
        self._loo_per_output          = np.asarray(loo_rmse)
        self._chosen_degree_per_output = [self._max_degree] * m
        # Cache gradient polynomials — built once now, evaluated each
        # jacobian() call.  ~60× faster than calling cp.gradient per call.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._grad_polys_per_output = [cp.gradient(p) for p in polys]

        basis_size = int(len(self._expansion))
        report = FitReport(
            surrogate_name=type(self).__name__,
            train_rmse=train_rmse,
            val_rmse=None,
            n_train=int(n), n_val=0,
            fit_time_sec=float(fit_time),
            extras={
                "fit_mode":              self._fit_mode,
                "basis_size":            basis_size,
                "max_degree":            self._max_degree,
                "q_norm":                self._q_norm,
                "n_cv":                  self._n_cv,
                "active_terms_per_output": list(self._active_terms_per_output),
                "active_terms_total":    int(sum(self._active_terms_per_output)),
                "sparsity_ratio":        float(
                    sum(self._active_terms_per_output) / max(basis_size * m, 1)
                ),
                "loo_rmse_per_output":   self._loo_per_output.tolist(),
                "loo_rmse_mean":         float(np.nanmean(self._loo_per_output)),
                "chosen_degree_per_output": list(self._chosen_degree_per_output),
            },
        )
        self._fit_report = report
        return report

    # ── Blatman–Sudret adaptive fitter ──────────────────────────────────────

    def _fit_blatman_sudret(self, data: "TrainingData") -> FitReport:
        """Degree-wise adaptive sparse PCE (Blatman & Sudret 2011, simplified).

        For each output i:
          for p = bs_min_degree .. max_degree:
              build basis at degree p with q-norm truncation,
              fit LARS-CV → polynomial + LOO score,
              if LOO improved: keep, reset patience counter,
              else: increment patience counter; if ≥ bs_patience, break.
          choose the best-LOO polynomial.

        This is a practical realization of B-S — strict B-S adds candidate
        terms one at a time, which is awkward on top of chaospy.  The
        degree-wise form captures the key insight (the effective best
        degree varies per output) and yields most of the benefit.
        """
        theta = np.concatenate([data.theta_train, data.theta_val], axis=0)
        y     = np.concatenate([data.y_train_clean, data.y_val_clean], axis=0)
        n, K_check = theta.shape
        m = y.shape[1]
        if K_check != self._K:
            raise ValueError(f"Data K={K_check} does not match prior K={self._K}.")
        self._m = m

        xi   = self._to_xi(theta)
        xi_T = xi.T

        # Pre-build the per-degree bases once (shared across outputs)
        bases_by_degree: dict[int, "cp.ndpoly"] = {}
        for p in range(self._bs_min_degree, self._max_degree + 1):
            bases_by_degree[p] = cp.generate_expansion(
                p, self._dist, cross_truncation=self._q_norm, normed=True,
            )

        t0 = time.perf_counter()
        polys:    list = []
        n_active: list[int] = []
        loo_rmse: list[float] = []
        chosen_degree: list[int] = []
        train_resid_sq = 0.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(m):
                y_i = y[:, i].astype(float)
                best_poly      = None
                best_loo_mse   = float("inf")
                best_n_active  = 0
                best_degree    = self._bs_min_degree
                no_improve     = 0

                for p in range(self._bs_min_degree, self._max_degree + 1):
                    expansion_p = bases_by_degree[p]
                    model = LarsCV(
                        cv=self._n_cv, max_iter=self._lars_max_iter,
                        max_n_alphas=self._lars_max_alphas, fit_intercept=False,
                    )
                    poly = cp.fit_regression(expansion_p, xi_T, y_i, model=model)

                    if hasattr(model, "mse_path_") and model.mse_path_.size > 0:
                        cv_mse = float(np.min(model.mse_path_.mean(axis=1)))
                    else:
                        cv_mse = float("inf")

                    if cv_mse < best_loo_mse:
                        best_loo_mse  = cv_mse
                        best_poly     = poly
                        coeffs        = np.asarray(poly.coefficients).ravel()
                        best_n_active = int(np.sum(np.abs(coeffs) > 1e-12))
                        best_degree   = p
                        no_improve    = 0
                    else:
                        no_improve += 1
                        if no_improve >= self._bs_patience:
                            break

                if best_poly is None:
                    # Should never happen, but defensive
                    raise RuntimeError(
                        f"B-S fit failed for output {i}: no degree produced "
                        "a finite LOO score."
                    )

                polys.append(best_poly)
                n_active.append(best_n_active)
                loo_rmse.append(float(np.sqrt(max(best_loo_mse, 0.0))))
                chosen_degree.append(best_degree)

                y_pred = np.asarray(best_poly(*xi_T)).reshape(n)
                train_resid_sq += float(np.sum((y_pred - y_i) ** 2))

        train_rmse = float(np.sqrt(train_resid_sq / (n * m)))
        fit_time = time.perf_counter() - t0

        self._fitted_per_output         = polys
        self._active_terms_per_output   = n_active
        self._loo_per_output            = np.asarray(loo_rmse)
        self._chosen_degree_per_output  = chosen_degree
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._grad_polys_per_output = [cp.gradient(p) for p in polys]

        # "basis_size" for sparsity ratio uses max_degree's basis (i.e. what
        # the model COULD have used).  Per-output bases differ — log them too.
        basis_size_max = int(len(bases_by_degree[self._max_degree]))
        report = FitReport(
            surrogate_name=type(self).__name__,
            train_rmse=train_rmse,
            val_rmse=None,
            n_train=int(n), n_val=0,
            fit_time_sec=float(fit_time),
            extras={
                "fit_mode":                self._fit_mode,
                "basis_size":              basis_size_max,
                "basis_sizes_by_degree":   {p: len(b) for p, b in bases_by_degree.items()},
                "max_degree":              self._max_degree,
                "bs_min_degree":           self._bs_min_degree,
                "bs_patience":             self._bs_patience,
                "q_norm":                  self._q_norm,
                "n_cv":                    self._n_cv,
                "chosen_degree_per_output": list(chosen_degree),
                "chosen_degree_mean":      float(np.mean(chosen_degree)),
                "chosen_degree_max":       int(np.max(chosen_degree)),
                "active_terms_per_output": list(self._active_terms_per_output),
                "active_terms_total":      int(sum(self._active_terms_per_output)),
                "sparsity_ratio":          float(
                    sum(self._active_terms_per_output)
                    / max(basis_size_max * m, 1)
                ),
                "loo_rmse_per_output":     self._loo_per_output.tolist(),
                "loo_rmse_mean":           float(np.nanmean(self._loo_per_output)),
            },
        )
        self._fit_report = report
        return report

    # ── predict ──────────────────────────────────────────────────────────────

    def predict(self, theta: np.ndarray) -> np.ndarray:
        """G̃(θ).  ``theta`` may be (K,) or (N, K)."""
        if self._m is None:
            raise RuntimeError("PCESurrogate is not fitted.")
        theta = np.asarray(theta, dtype=float)
        single = (theta.ndim == 1)
        if single:
            xi_T = self._to_xi(theta)[:, None]   # (K, 1)
            return np.array([float(np.asarray(p(*xi_T)).ravel()[0])
                             for p in self._fitted_per_output])
        xi_T = self._to_xi(theta).T              # (K, N)
        n = theta.shape[0]
        out = np.empty((n, self._m))
        for i, p in enumerate(self._fitted_per_output):
            out[:, i] = np.asarray(p(*xi_T)).reshape(n)
        return out

    # ── jacobian ─────────────────────────────────────────────────────────────

    def jacobian(self, theta: np.ndarray) -> np.ndarray:
        """∂G̃/∂θ at a single θ.  Returns (m, K) in physical units.

        Uses gradient polynomials cached at fit time — about 60× faster than
        rebuilding the gradient per call.  Tier 1 optimisation per the
        Phase 9 follow-up analysis.
        """
        if self._m is None:
            raise RuntimeError("PCESurrogate is not fitted.")
        if not self._grad_polys_per_output:
            # Defensive: rebuild if cache is missing (e.g. legacy load)
            self._grad_polys_per_output = [
                cp.gradient(p) for p in self._fitted_per_output
            ]
        theta = np.asarray(theta, dtype=float).ravel()
        xi    = self._to_xi(theta)               # (K,)
        J = np.zeros((self._m, self._K))
        for i, gp in enumerate(self._grad_polys_per_output):
            g_xi = np.asarray(gp(*xi)).ravel()
            if g_xi.size != self._K:
                # chaospy may return a scalar for an all-zero gradient
                g_xi = (np.zeros(self._K)
                        if g_xi.size == 1 and g_xi.item() == 0 else g_xi)
            J[i, :] = g_xi / self._sigma0
        return J

    # ── Sobol indices (analytic) ─────────────────────────────────────────────

    def sobol_indices(self) -> tuple[np.ndarray, np.ndarray]:
        """Analytic first-order and total Sobol indices.

        Returns
        -------
        (S1, ST) : both shape (K,)
            Aggregated over sensors by per-sensor output variance.
        """
        if self._m is None:
            raise RuntimeError("PCESurrogate is not fitted.")
        K, m = self._K, self._m
        S1_mat = np.zeros((K, m))
        ST_mat = np.zeros((K, m))
        var_per_out = np.zeros(m)
        for i, p in enumerate(self._fitted_per_output):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                S1_mat[:, i] = np.asarray(cp.Sens_m(p, self._dist)).ravel()
                ST_mat[:, i] = np.asarray(cp.Sens_t(p, self._dist)).ravel()
                var_per_out[i] = float(cp.Var(p, self._dist))
        if var_per_out.sum() <= 0:
            return S1_mat.mean(axis=1), ST_mat.mean(axis=1)
        w = var_per_out / var_per_out.sum()
        return (S1_mat * w).sum(axis=1), (ST_mat * w).sum(axis=1)

    # ── save / load ──────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Write fitted state to a directory.

        Writes:
          ``<path>/state.pkl``      — fitted polynomials, μ₀, σ₀, fit details
          ``<path>/metadata.json``  — hyperparameters, FitReport, version stamps
        """
        if self._m is None:
            raise RuntimeError("PCESurrogate is not fitted; nothing to save.")
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)

        state = {
            "mu0":      self._mu0,
            "sigma0":   self._sigma0,
            "K":        self._K,
            "m":        self._m,
            "fitted_per_output":        self._fitted_per_output,
            "active_terms_per_output":  self._active_terms_per_output,
            "loo_per_output":           self._loo_per_output,
            "chosen_degree_per_output": self._chosen_degree_per_output,
        }
        with open(p / "state.pkl", "wb") as f:
            pickle.dump(state, f)

        meta = {
            "class":         "PCESurrogate",
            "max_degree":    self._max_degree,
            "q_norm":        self._q_norm,
            "n_cv":          self._n_cv,
            "lars_max_iter": self._lars_max_iter,
            "lars_max_alphas": self._lars_max_alphas,
            "fit_mode":      self._fit_mode,
            "bs_min_degree": self._bs_min_degree,
            "bs_patience":   self._bs_patience,
            "fit_report":    asdict(self._fit_report) if self._fit_report else None,
            "library_versions": {
                "chaospy": cp.__version__,
                "numpy":   np.__version__,
            },
        }
        with open(p / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2, default=lambda o: float(o)
                     if isinstance(o, (np.floating, np.integer)) else str(o))

    @classmethod
    def load(cls, path: str) -> "PCESurrogate":
        """Reconstruct a fitted PCESurrogate from a save() directory."""
        from gs_solver.dataset import PriorSpec
        p = Path(path)
        sp = p / "state.pkl"
        mp = p / "metadata.json"
        if not sp.exists() or not mp.exists():
            raise FileNotFoundError(
                f"PCESurrogate.load requires both state.pkl and metadata.json "
                f"under {p!s}."
            )
        with open(sp, "rb") as f:
            state = pickle.load(f)
        with open(mp) as f:
            meta = json.load(f)
        if meta.get("class") != "PCESurrogate":
            raise ValueError(
                f"Saved class is {meta.get('class')!r}, not 'PCESurrogate'."
            )

        # Reconstruct a minimal PriorSpec stand-in (diagonal Gaussian) so the
        # constructor's assertion passes; the saved mu0/sigma0 are what
        # predict / jacobian / sobol actually use.
        sigma0 = state["sigma0"]
        mu0    = state["mu0"]
        K      = state["K"]
        cov    = np.diag(sigma0 ** 2)
        cov_inv = np.diag(1.0 / sigma0 ** 2)
        bounds = (mu0 - 20 * sigma0, mu0 + 20 * sigma0)
        prior_stub = PriorSpec(mean=mu0, cov=cov, cov_inv=cov_inv, bounds=bounds)

        obj = cls(
            prior=prior_stub,
            max_degree=meta["max_degree"],
            q_norm=meta["q_norm"],
            n_cv=meta["n_cv"],
            lars_max_iter=meta["lars_max_iter"],
            lars_max_alphas=meta.get("lars_max_alphas", 500),
            fit_mode=meta.get("fit_mode", "lars_fixed"),
            bs_min_degree=meta.get("bs_min_degree", 1),
            bs_patience=meta.get("bs_patience", 2),
        )
        obj._m = state["m"]
        obj._fitted_per_output = state["fitted_per_output"]
        obj._active_terms_per_output = state["active_terms_per_output"]
        obj._loo_per_output = np.asarray(state["loo_per_output"])
        obj._chosen_degree_per_output = state.get("chosen_degree_per_output")
        # Rebuild gradient cache on load (chaospy polynomial deps are
        # self-contained; cheaper to recompute than to save).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obj._grad_polys_per_output = [
                cp.gradient(p) for p in obj._fitted_per_output
            ]
        return obj
