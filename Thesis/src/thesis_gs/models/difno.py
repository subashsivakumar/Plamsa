"""DIFNO — (Derivative-Informed) Fourier Neural Operator for inverse reconstruction.

The inverse map this thesis cares about (THESIS_SPEC_v4 §3.2):

    y_diag  (sparse, noisy magnetic diagnostics, R^m)
      [+ I_coil, R^{n_c}, free-boundary stretch]
      -->  psi_hat(R, Z)   (full poloidal flux field, R^{n_r x n_z})

DIFNO is a Fourier Neural Operator backbone with a vector->field "lifting" front
end. A sensor *vector* has no spatial structure an FFT can act on, so we first
encode ``y`` to a latent code, broadcast it across the (R, Z) grid, append the
grid coordinates as channels, and only then run spectral convolutions. The
output projection collapses to a single ``psi`` channel.

"Derivative-informed" (the DI in DIFNO): the field sensitivity ``d psi_hat / d y``
is what makes the operator informative for OED / Bayesian inversion. Because the
whole map is differentiable, that Jacobian is available *for free* via autodiff
(:func:`field_jacobian`). Supervising it against forward-model Jacobian targets
(the ``dino.yaml`` low-rank loss) is deferred until the GS forward operator lands
at Gate G0 and can produce ``d y / d theta`` targets; the hook is documented on
:meth:`DIFNO.__call__`.

Conventions (CLAUDE.md): JAX-first, Equinox modules, explicit PRNG, ``psi`` arrays
are ``(n_r, n_z)`` with axis order ``(R, Z)``, batched with a leading batch dim.
All trainable parameters are real arrays (the spectral weights carry a trailing
size-2 axis for the real/imag parts) so plain Optax optimizers apply directly.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Complex, Float

_ACTIVATIONS = {
    "gelu": jax.nn.gelu,
    "relu": jax.nn.relu,
    "tanh": jax.nn.tanh,
    "silu": jax.nn.silu,
}


def _get_activation(name: str):  # noqa: ANN202 - returns a jax elementwise fn
    try:
        return _ACTIVATIONS[name]
    except KeyError as e:
        raise ValueError(f"unknown activation {name!r}; available: {sorted(_ACTIVATIONS)}") from e


class SpectralConv2d(eqx.Module):
    """2-D spectral convolution: truncated FFT, learned complex multiply, inverse FFT.

    Acts on a single sample ``x`` of shape ``(C_in, H, W)`` and returns
    ``(C_out, H, W)``. Only the lowest ``modes_r x modes_z`` Fourier modes are kept
    (the two ``r``-axis corners, since ``rfft2`` is taken along the last axis), which
    is what makes the operator resolution-aware rather than grid-pixel-bound.

    Weights are stored as real tensors with a trailing size-2 axis ``(.., 2)`` holding
    the real and imaginary parts, so they are ordinary Optax-trainable leaves.
    """

    weight_lo: Float[Array, "c_in c_out modes_r modes_z 2"]
    weight_hi: Float[Array, "c_in c_out modes_r modes_z 2"]
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    modes_r: int = eqx.field(static=True)
    modes_z: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes_r: int,
        modes_z: int,
        *,
        key: jax.Array,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_r = modes_r
        self.modes_z = modes_z
        scale = 1.0 / (in_channels * out_channels)
        k_lo, k_hi = jax.random.split(key)
        shape = (in_channels, out_channels, modes_r, modes_z, 2)
        self.weight_lo = scale * jax.random.normal(k_lo, shape)
        self.weight_hi = scale * jax.random.normal(k_hi, shape)

    @staticmethod
    def _as_complex(w: Float[Array, "... 2"]) -> Complex[Array, "..."]:
        return jax.lax.complex(w[..., 0], w[..., 1])

    def __call__(self, x: Float[Array, "c_in h w"]) -> Float[Array, "c_out h w"]:
        h, w = x.shape[-2], x.shape[-1]
        mr, mz = self.modes_r, self.modes_z
        x_ft = jnp.fft.rfft2(x, axes=(-2, -1))  # (C_in, H, W//2 + 1)

        w_lo = self._as_complex(self.weight_lo)
        w_hi = self._as_complex(self.weight_hi)

        out_ft = jnp.zeros((self.out_channels, h, w // 2 + 1), dtype=x_ft.dtype)
        # Top r-axis corner (low positive r-frequencies).
        out_ft = out_ft.at[:, :mr, :mz].set(
            jnp.einsum("ihw,iohw->ohw", x_ft[:, :mr, :mz], w_lo)
        )
        # Bottom r-axis corner (low negative r-frequencies); skip if it would alias.
        if mr > 0 and 2 * mr <= h:
            out_ft = out_ft.at[:, -mr:, :mz].set(
                jnp.einsum("ihw,iohw->ohw", x_ft[:, -mr:, :mz], w_hi)
            )
        return jnp.fft.irfft2(out_ft, s=(h, w), axes=(-2, -1))


class DIFNO(eqx.Module):
    """Derivative-Informed Fourier Neural Operator: ``y -> psi_hat(R, Z)``.

    Args (via :meth:`__init__`):
        in_dim: length ``m`` of the input vector (sensor channels, plus any coil
            currents the caller concatenates on).
        n_r, n_z: output grid sizes; ``psi_hat`` is returned as ``(n_r, n_z)``.
        width: channel width of the Fourier backbone.
        depth: number of Fourier blocks.
        modes_r, modes_z: retained Fourier modes per axis (clamped to the grid).
        lift_channels: size of the latent code the encoder maps ``y`` to.
        encoder_width, encoder_depth: MLP that encodes ``y`` to the latent code.
        activation: one of ``{"gelu","relu","tanh","silu"}``.
        key: PRNG key.

    The forward pass is written for a *single* sample (``y`` shape ``(m,)``,
    output ``(n_r, n_z)``); use :func:`predict` / ``jax.vmap`` for batches.
    """

    encoder: eqx.nn.MLP
    lift: eqx.nn.Conv2d
    spectral: list[SpectralConv2d]
    skips: list[eqx.nn.Conv2d]
    proj1: eqx.nn.Conv2d
    proj2: eqx.nn.Conv2d
    in_dim: int = eqx.field(static=True)
    n_r: int = eqx.field(static=True)
    n_z: int = eqx.field(static=True)
    activation_name: str = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        n_r: int,
        n_z: int,
        *,
        width: int = 32,
        depth: int = 4,
        modes_r: int = 12,
        modes_z: int = 12,
        lift_channels: int = 64,
        encoder_width: int = 128,
        encoder_depth: int = 3,
        activation: str = "gelu",
        key: jax.Array,
    ) -> None:
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.in_dim = in_dim
        self.n_r = n_r
        self.n_z = n_z
        self.activation_name = activation
        act = _get_activation(activation)

        # Clamp modes so the two r-corners never overlap and z stays within rfft range.
        modes_r = max(1, min(modes_r, n_r // 2))
        modes_z = max(1, min(modes_z, n_z // 2 + 1))

        k_enc, k_lift, k_p1, k_p2, k_spec, k_skip = jax.random.split(key, 6)
        self.encoder = eqx.nn.MLP(
            in_size=in_dim,
            out_size=lift_channels,
            width_size=encoder_width,
            depth=encoder_depth,
            activation=act,
            key=k_enc,
        )
        # 1x1 conv lifts [latent code (broadcast) ; R-coord ; Z-coord] -> width channels.
        self.lift = eqx.nn.Conv2d(lift_channels + 2, width, kernel_size=1, key=k_lift)

        spec_keys = jax.random.split(k_spec, depth)
        skip_keys = jax.random.split(k_skip, depth)
        self.spectral = [
            SpectralConv2d(width, width, modes_r, modes_z, key=spec_keys[i])
            for i in range(depth)
        ]
        self.skips = [
            eqx.nn.Conv2d(width, width, kernel_size=1, key=skip_keys[i]) for i in range(depth)
        ]
        self.proj1 = eqx.nn.Conv2d(width, width, kernel_size=1, key=k_p1)
        self.proj2 = eqx.nn.Conv2d(width, 1, kernel_size=1, key=k_p2)

    def _coords(self) -> Float[Array, "2 n_r n_z"]:
        """Normalized (R, Z) coordinate channels on ``[0, 1]^2``, axis order (R, Z)."""
        r = jnp.linspace(0.0, 1.0, self.n_r)
        z = jnp.linspace(0.0, 1.0, self.n_z)
        rr, zz = jnp.meshgrid(r, z, indexing="ij")
        return jnp.stack([rr, zz], axis=0)

    def __call__(self, y: Float[Array, " m"]) -> Float[Array, "n_r n_z"]:
        """Reconstruct the full flux field from a single sensor vector ``y``.

        Returns ``psi_hat`` of shape ``(n_r, n_z)``. The field Jacobian
        ``d psi_hat / d y`` (the "derivative-informed" quantity, shape
        ``(n_r, n_z, m)``) is obtained from this map via :func:`field_jacobian`;
        a supervised low-rank Jacobian loss can be layered on once the GS forward
        operator provides ``d y / d theta`` targets at Gate G0.
        """
        act = _get_activation(self.activation_name)

        code = self.encoder(y)  # (lift_channels,)
        code_grid = jnp.broadcast_to(
            code[:, None, None], (code.shape[0], self.n_r, self.n_z)
        )
        # Match the working dtype (float32 if the caller cast model+inputs for speed).
        coords = self._coords().astype(code.dtype)
        x = jnp.concatenate([code_grid, coords], axis=0)  # (lift+2, n_r, n_z)
        x = self.lift(x)  # (width, n_r, n_z)

        for spec, skip in zip(self.spectral, self.skips):
            x = act(spec(x) + skip(x))

        x = act(self.proj1(x))
        x = self.proj2(x)  # (1, n_r, n_z)
        return x[0]


def predict(model: DIFNO, ys: Float[Array, "batch m"]) -> Float[Array, "batch n_r n_z"]:
    """Vectorized reconstruction over a batch of sensor vectors."""
    return jax.vmap(model)(ys)


def field_jacobian(model: DIFNO, y: Float[Array, " m"]) -> Float[Array, "n_r n_z m"]:
    """Field sensitivity ``d psi_hat / d y`` for one sensor vector (autodiff).

    This is the derivative-informed quantity: how the reconstructed flux moves when
    each diagnostic moves. Exact (reverse-mode), no finite differencing.
    """
    return jax.jacrev(model)(y)


def field_mse_loss(
    model: DIFNO,
    ys: Float[Array, "batch m"],
    psis: Float[Array, "batch n_r n_z"],
) -> Float[Array, ""]:
    """Mean-squared field error over a batch (the deterministic Phase-1 loss)."""
    preds = predict(model, ys)
    return jnp.mean((preds - psis) ** 2)


def relative_l2(
    pred: Float[Array, "... n_r n_z"], true: Float[Array, "... n_r n_z"]
) -> Float[Array, "..."]:
    """Relative L2 field error ``||pred - true|| / ||true||`` per sample.

    Reduces over the trailing ``(n_r, n_z)`` axes; any leading axes are kept.
    """
    num = jnp.sqrt(jnp.sum((pred - true) ** 2, axis=(-2, -1)))
    den = jnp.sqrt(jnp.sum(true**2, axis=(-2, -1)))
    return num / den
