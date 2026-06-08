"""DIFNO inverse-operator tests: shapes, determinism, autodiff Jacobian, and a
tiny overfit that proves the model actually reconstructs full fields from sensors.

These run on a self-contained *toy* analytic flux family (Gaussian blobs sampled
at fixed sensor locations) so they are independent of the still-stubbed GS forward
path. When the real GS dataset lands at Gate G0, the same DIFNO is trained as-is.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from thesis_gs.models.difno import (
    DIFNO,
    field_jacobian,
    field_mse_loss,
    predict,
    relative_l2,
)

M = 20  # sensor channels
NR = NZ = 16


def _toy_dataset(key: jax.Array, n: int, n_r: int = NR, n_z: int = NZ, m: int = M):
    """Smooth Gaussian-blob flux fields and their values at fixed sensor sites.

    Returns ``(ys, psis)`` with shapes ``(n, m)`` and ``(n, n_r, n_z)``.
    """
    k_p, k_s = jax.random.split(key)
    # Random shaping parameters per sample: amplitude, center, widths.
    p = jax.random.uniform(k_p, (n, 5))
    amp = 0.5 + p[:, 0]
    r0 = 0.3 + 0.4 * p[:, 1]
    z0 = 0.3 + 0.4 * p[:, 2]
    wr = 0.12 + 0.13 * p[:, 3]
    wz = 0.12 + 0.13 * p[:, 4]

    r = jnp.linspace(0.0, 1.0, n_r)
    z = jnp.linspace(0.0, 1.0, n_z)
    rr, zz = jnp.meshgrid(r, z, indexing="ij")  # (n_r, n_z)

    def one(amp_i, r0_i, z0_i, wr_i, wz_i):
        return amp_i * jnp.exp(
            -(((rr - r0_i) ** 2) / (2 * wr_i**2) + ((zz - z0_i) ** 2) / (2 * wz_i**2))
        )

    psis = jax.vmap(one)(amp, r0, z0, wr, wz)  # (n, n_r, n_z)

    # Fixed scattered sensor sites (same for every sample): gather psi there.
    idx_r = jax.random.randint(k_s, (m,), 0, n_r)
    idx_z = jax.random.randint(jax.random.fold_in(k_s, 1), (m,), 0, n_z)
    ys = psis[:, idx_r, idx_z]  # (n, m)
    return ys, psis


def _small_model(key: jax.Array) -> DIFNO:
    return DIFNO(
        in_dim=M,
        n_r=NR,
        n_z=NZ,
        width=16,
        depth=3,
        modes_r=6,
        modes_z=6,
        lift_channels=32,
        encoder_width=64,
        encoder_depth=2,
        key=key,
    )


def test_forward_shape_and_finite():
    model = _small_model(jax.random.PRNGKey(0))
    y = jax.random.normal(jax.random.PRNGKey(1), (M,))
    psi = model(y)
    assert psi.shape == (NR, NZ)
    assert jnp.all(jnp.isfinite(psi))


def test_deterministic_for_fixed_key():
    y = jax.random.normal(jax.random.PRNGKey(2), (M,))
    a = _small_model(jax.random.PRNGKey(0))(y)
    b = _small_model(jax.random.PRNGKey(0))(y)
    assert jnp.allclose(a, b)


def test_batch_predict_shape():
    model = _small_model(jax.random.PRNGKey(0))
    ys = jax.random.normal(jax.random.PRNGKey(3), (7, M))
    preds = predict(model, ys)
    assert preds.shape == (7, NR, NZ)


def test_field_jacobian_shape():
    model = _small_model(jax.random.PRNGKey(0))
    y = jax.random.normal(jax.random.PRNGKey(4), (M,))
    jac = field_jacobian(model, y)
    assert jac.shape == (NR, NZ, M)
    assert jnp.all(jnp.isfinite(jac))


def test_relative_l2_zero_when_equal():
    a = jax.random.normal(jax.random.PRNGKey(5), (3, NR, NZ))
    assert jnp.allclose(relative_l2(a, a), 0.0, atol=1e-6)
    assert relative_l2(a[0], a[0]).shape == ()


def test_overfit_reconstructs_fields():
    """Train on a handful of toy fields; the operator must learn to reconstruct them."""
    key = jax.random.PRNGKey(0)
    k_data, k_model = jax.random.split(key)
    ys, psis = _toy_dataset(k_data, n=12)

    model = _small_model(k_model)
    opt = optax.adam(3e-3)
    opt_state = opt.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_jit
    def step(model, opt_state):
        loss, grads = eqx.filter_value_and_grad(field_mse_loss)(model, ys, psis)
        updates, opt_state = opt.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss

    init_loss = float(field_mse_loss(model, ys, psis))
    for _ in range(700):
        model, opt_state, loss = step(model, opt_state)
    final_loss = float(loss)

    rel = float(jnp.mean(relative_l2(predict(model, ys), psis)))
    assert final_loss < 0.2 * init_loss, f"loss did not drop: {init_loss} -> {final_loss}"
    assert rel < 0.5, f"relative L2 too high after overfit: {rel}"
