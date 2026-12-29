import unittest

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from config import Config
from modules.attn import Attention
from modules.rope import apply_rope, calc_rope_omega_llama


class RoPETests(unittest.TestCase):
    def test_long_context_rope(self):
        config = Config(block_size=4096, n_embed=672, n_head=12, n_kv_head=4)
        angles = Attention(config, nnx.Rngs(0)).rope_omega.value
        self.assertEqual(angles.dtype, jnp.float32)
        np.testing.assert_array_equal(angles[:, 0], np.arange(4096))
        x = jnp.ones((1, 4096, 1, 56), dtype=jnp.bfloat16)
        rotated = jax.jit(apply_rope)(x, angles)
        self.assertEqual(rotated.dtype, x.dtype)
        self.assertEqual(
            len(np.unique(np.asarray(rotated[0], np.float32), axis=0)), 4096
        )

    def test_rope_offset_matches_complex_rotation(self):
        # Compare both halves and every frequency with an independent reference.
        angles = calc_rope_omega_llama(8, 4096, 1e-4)
        x = np.random.default_rng(9).normal(size=(2, 7, 3, 8)).astype(np.float32)
        freqs = 1e-4 ** (np.arange(4) / 4)
        phase = np.arange(4089, 4096)[:, None, None] * freqs
        z = (x[..., :4] + 1j * x[..., 4:]) * np.exp(1j * phase)
        expected = np.concatenate([z.real, z.imag], axis=-1)
        actual = apply_rope(jnp.asarray(x), angles, offset=4089)
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-5)
