import jax
import jax.numpy as jnp


def calc_rope_omega_llama(
    n_dim: int,
    block_size: int,
    rope_base_freq: float,
) -> jax.Array:
    # BF16 cannot distinguish consecutive positions beyond 256.
    powers = jnp.arange(0, n_dim, 2, dtype=jnp.float32) / n_dim
    freqs = rope_base_freq**powers
    pos = jnp.arange(block_size, dtype=jnp.float32)
    return pos[:, None] * jnp.concatenate([freqs, freqs])


def rotate_half(x):
    n = x.shape[-1] // 2
    return jnp.concat((-x[..., n:], x[..., :n]), axis=-1)


def apply_rope(v, omega, offset=0):
    v = v.swapaxes(1, 2)
    omega = omega[offset : offset + v.shape[-2], :]
    a = v * jnp.cos(omega).astype(v.dtype)
    b = rotate_half(v) * jnp.sin(omega).astype(v.dtype)
    y = a + b
    y = y.swapaxes(1, 2)
    return y


if __name__ == "__main__":
    omega = calc_rope_omega_llama(
        n_dim=6,
        block_size=12,
        rope_base_freq=1e-5,
    )

    print(omega.shape)
    print(omega)
