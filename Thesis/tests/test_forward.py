"""Tests for the forward problem: parameterization + noise model."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from thesis_gs.forward.noise import NoiseModel, noise_cov_diag, noise_std, sample_noise
from thesis_gs.forward.observables import observe
from thesis_gs.forward.params import GSParams, ParamSpec, pack, param_dim, unpack


def test_param_dim():
    assert param_dim(ParamSpec(n_p=4, n_F=4)) == 9  # 4 + 4 + 0 coils + 1 Ip
    assert param_dim(ParamSpec(n_p=6, n_F=5, include_coils=True, n_c=8)) == 20


def test_pack_unpack_roundtrip():
    spec = ParamSpec(n_p=3, n_F=2, include_coils=True, n_c=4)
    theta = jnp.arange(param_dim(spec), dtype=float)
    p = unpack(theta, spec)
    assert p.c_p.shape == (3,)
    assert p.c_F.shape == (2,)
    assert p.I_coils.shape == (4,)
    assert jnp.allclose(pack(p), theta)


def test_unpack_wrong_dim_raises():
    spec = ParamSpec(n_p=4, n_F=4)
    with pytest.raises(ValueError):
        unpack(jnp.zeros(3), spec)


def test_paramspec_validation():
    with pytest.raises(ValueError):
        ParamSpec(include_coils=False, n_c=2)
    with pytest.raises(ValueError):
        ParamSpec(include_coils=True, n_c=0)


def test_gsparams_is_pytree():
    spec = ParamSpec(n_p=2, n_F=2)
    p = unpack(jnp.arange(param_dim(spec), dtype=float), spec)
    # Round-trips through a JAX transform => registered as a pytree.
    out = jax.tree_util.tree_map(lambda x: x + 1.0, p)
    assert isinstance(out, GSParams)
    assert jnp.allclose(out.c_p, p.c_p + 1.0)


def test_noise_std_and_cov():
    y = jnp.array([0.0, 10.0, -100.0])
    model = NoiseModel(sigma_rel=0.01, sigma_abs=1e-3)
    s = noise_std(y, model)
    assert jnp.allclose(s, jnp.array([1e-3, 0.1 + 1e-3, 1.0 + 1e-3]))
    assert jnp.allclose(noise_cov_diag(y, model), s**2)
    assert jnp.all(s > 0)  # absolute floor keeps sigma strictly positive


def test_sample_noise_shape_and_seed():
    y = jnp.linspace(-1.0, 1.0, 8)
    model = NoiseModel(sigma_rel=0.05, sigma_abs=1e-3)
    k = jax.random.PRNGKey(0)
    a = sample_noise(k, y, model)
    b = sample_noise(k, y, model)
    assert a.shape == y.shape
    assert np.allclose(np.asarray(a), np.asarray(b))  # deterministic in the key


def test_observe_is_stub():
    # Documents that the psi->y operator is the open G0 deliverable.
    with pytest.raises(NotImplementedError):
        observe(jnp.zeros((4, 4)), jnp.arange(4.0), jnp.arange(4.0), sensors=None, I_p=jnp.array(1.0))
