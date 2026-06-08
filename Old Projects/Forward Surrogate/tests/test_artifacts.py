"""Tests for forward_surrogate.artifacts — JSON I/O for run artifacts."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from forward_surrogate.artifacts import (
    write_artifact,
    read_artifact,
    _to_jsonable,
    _package_versions,
    _cpu_info,
    _git_sha,
)
from forward_surrogate.base     import FitReport
from forward_surrogate.metrics  import MetricsBundle
from forward_surrogate.decision import decide


# ── Helpers ──────────────────────────────────────────────────────────────────

K = 4
M = 6


def _bundle(name: str = "PCE", **overrides) -> MetricsBundle:
    n_jac = 3
    base = dict(
        surrogate_name=name,
        rmse_overall=1e-7,
        rmse_per_sensor=np.full(M, 1e-7),
        rmse_over_noise_median=1e-2,
        rmse_over_sigma_per_sensor=np.full(M, 1e-3),
        rmse_over_sigma_max=1e-3,
        residual_mean=0.0, residual_std=1e-7, residual_max_abs=1e-6,
        n_jacobian_points=n_jac,
        jacobian_points_theta=np.zeros((n_jac, K)),
        fd_step_h=1e-5,
        j_col_norm_relerr=np.full((n_jac, K), 1e-3),
        j_col_norm_relerr_max=1e-3,
        fisher_stiff_tau=1e-4,
        fisher_stiff_dim_per_point=np.full(n_jac, 2, dtype=int),
        fisher_eigvals_surr_per_point=np.tile(np.array([1.0, 0.5, 0.1, 1e-7]), (n_jac, 1)),
        fisher_eigvals_true_per_point=np.tile(np.array([1.0, 0.5, 0.1, 1e-7]), (n_jac, 1)),
        fisher_eigvals_spearman_rho=np.full(n_jac, 1.0),
        fisher_eigvals_ordering_preserved=True,
        fisher_principal_angle_stiff_per_dir=np.zeros((n_jac, 2)),
        fisher_principal_angle_stiff_max_rad=math.radians(0.1),
        fisher_principal_angle_sloppy_max_rad=math.radians(45),
        sobol_first_order_surr=np.full(K, 0.25),
        sobol_total_surr=np.full(K, 0.30),
        sobol_first_order_true=np.full(K, 0.25),
        sobol_total_true=np.full(K, 0.30),
        sobol_first_order_l1=1e-3, sobol_total_l1=1e-3,
        n_sobol_samples_saltelli=128,
        sec_per_call=1e-4, sec_per_jacobian=5e-4,
        edge_definition="mahalanobis_ball_outer_5pct",
        n_edge_points=20, rmse_edge=2e-7, rmse_edge_over_noise_median=2e-2,
        seeds={"lhs_seed": 0, "sobol_seed": 1, "edge_seed": 2},
    )
    base.update(overrides)
    return MetricsBundle(**base)


def _fit_report(name="PCESurrogate") -> FitReport:
    return FitReport(
        surrogate_name=name,
        train_rmse=1e-7, val_rmse=None,
        n_train=2000, n_val=0, fit_time_sec=12.3,
        extras={"basis_size": 250, "active_terms_total": 60},
    )


# ── 1. _to_jsonable: ndarray → list, np scalar → python ─────────────────────

def test_to_jsonable_handles_ndarray():
    arr = np.array([1.0, 2.0, 3.0])
    out = _to_jsonable(arr)
    assert out == [1.0, 2.0, 3.0]
    assert isinstance(out, list)


def test_to_jsonable_handles_numpy_scalar():
    assert _to_jsonable(np.float64(3.14)) == pytest.approx(3.14)
    assert _to_jsonable(np.int64(7)) == 7
    assert _to_jsonable(np.bool_(True)) is True


def test_to_jsonable_handles_nested_dict_and_dataclass():
    d = {"a": np.zeros(3), "b": [np.int32(2), np.float32(1.5)],
         "c": {"d": np.array([[1, 2], [3, 4]])}}
    out = _to_jsonable(d)
    assert out["a"] == [0.0, 0.0, 0.0]
    assert out["b"][0] == 2
    assert out["b"][1] == pytest.approx(1.5)
    assert out["c"]["d"] == [[1, 2], [3, 4]]


# ── 2. _package_versions returns string mapping ─────────────────────────────

def test_package_versions_keys():
    v = _package_versions()
    for k in ("numpy", "chaospy", "jax", "equinox", "optax"):
        assert k in v
        assert isinstance(v[k], str)


# ── 3. _cpu_info has expected keys ──────────────────────────────────────────

def test_cpu_info_keys():
    info = _cpu_info()
    for k in ("platform", "processor", "cpu_count", "python"):
        assert k in info


# ── 4. _git_sha gracefully handles non-git directory ────────────────────────

def test_git_sha_returns_sentinel_for_none():
    assert _git_sha(None) == "not_provided"


def test_git_sha_returns_sentinel_for_non_repo(tmp_path):
    # tmp_path is not a git repo
    res = _git_sha(str(tmp_path))
    assert res in ("not_a_git_repo", "not_provided")


# ── 5. write_artifact + read_artifact round-trip ────────────────────────────

def test_write_read_round_trip(tmp_path):
    pce = _bundle("PCE")
    mlp = _bundle("MLP", rmse_overall=2e-7)
    fit_pce = _fit_report("PCESurrogate")
    fit_mlp = _fit_report("MLPSurrogate")
    dec = decide(pce, mlp, sigma_median=1e-3)

    out = tmp_path / "artifact.json"
    write_artifact(
        str(out), decision=dec,
        pce_metrics=pce, mlp_metrics=mlp,
        pce_fit_report=fit_pce, mlp_fit_report=fit_mlp,
        data_metadata={"npz_path": "synthetic", "n_total": 100, "K": K, "m": M,
                       "split_seed": 0, "noise_seed": 1, "sigma_median": 1e-3,
                       "n_train": 60, "n_val": 20, "n_test": 20},
        sigma_median=1e-3,
        notes="round-trip test",
    )
    assert out.exists()
    loaded = read_artifact(str(out))

    # Top-level fields present
    for key in [
        "timestamp_iso", "sigma_median", "data_metadata", "decision",
        "metrics_pce", "metrics_mlp", "fit_report_pce", "fit_report_mlp",
        "reproducibility", "notes",
    ]:
        assert key in loaded

    # Numpy arrays became nested lists
    assert isinstance(loaded["metrics_pce"]["rmse_per_sensor"], list)
    assert len(loaded["metrics_pce"]["rmse_per_sensor"]) == M
    assert isinstance(loaded["metrics_pce"]["jacobian_points_theta"], list)
    assert len(loaded["metrics_pce"]["jacobian_points_theta"]) == pce.n_jacobian_points

    # Decision fields preserved
    assert loaded["decision"]["winner"]       == dec.winner
    assert loaded["decision"]["primary_name"] == dec.primary_name
    assert loaded["decision"]["thresholds"]["noise_factor_threshold"] == 10.0

    # Notes preserved
    assert loaded["notes"] == "round-trip test"


# ── 6. Missing required field raises a clear error ──────────────────────────

def test_read_artifact_missing_field_raises(tmp_path):
    out = tmp_path / "broken.json"
    with open(out, "w") as f:
        json.dump({"timestamp_iso": "now"}, f)
    with pytest.raises(ValueError, match="missing required fields"):
        read_artifact(str(out))


# ── 7. write_artifact creates parent directories ────────────────────────────

def test_write_creates_parent_dirs(tmp_path):
    pce = _bundle("PCE")
    mlp = _bundle("MLP")
    fit_pce = _fit_report()
    fit_mlp = _fit_report()
    dec = decide(pce, mlp, sigma_median=1e-3)
    out = tmp_path / "deep" / "nested" / "artifact.json"
    write_artifact(
        str(out), decision=dec,
        pce_metrics=pce, mlp_metrics=mlp,
        pce_fit_report=fit_pce, mlp_fit_report=fit_mlp,
        data_metadata={"npz_path": "x"}, sigma_median=1e-3,
    )
    assert out.exists()
    assert out.parent.is_dir()
