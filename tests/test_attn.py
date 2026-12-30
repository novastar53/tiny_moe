import unittest
from unittest.mock import patch

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from config import Config
from modules.attn import Attention


class ValueResidualTests(unittest.TestCase):
    def test_value_mix_and_gradient(self):
        # A single token and identity projections expose the mixed value directly.
        x = jnp.arange(4, dtype=jnp.float32).reshape(1, 1, 4)
        first = jnp.full_like(x, 3)
        for mode, expected, derivative in (
            ("additive", x + 0.75 * first, -12),
            ("interpolate", 0.25 * x + 0.75 * first, -6),
            ("none", x, 0),
        ):
            with self.subTest(mode=mode):
                cfg = Config(
                    n_embed=4,
                    n_head=1,
                    n_kv_head=1,
                    block_size=1,
                    dtype=jnp.float32,
                    value_residual_mode=mode,
                )
                attn = Attention(cfg, nnx.Rngs(0))
                attn.wkv.kernel.value = jnp.concatenate(
                    [jnp.zeros((4, 4)), jnp.eye(4)], axis=1
                )
                attn.wproj.kernel.value = jnp.eye(4)
                output, ref = attn(first, layer_idx=0)
                np.testing.assert_array_equal(output, first)
                if mode == "none":
                    self.assertIsNone(ref)
                else:
                    np.testing.assert_array_equal(ref, first[:, :, None, :])

                def mix(weight):
                    return attn(x, v1=ref, value_lambda=weight, layer_idx=1)[0]

                np.testing.assert_array_equal(mix(0.25), expected)
                self.assertEqual(jax.grad(lambda w: mix(w).sum())(0.25), derivative)
                if mode == "interpolate":
                    np.testing.assert_array_equal(mix(-0.5), first)
                    np.testing.assert_array_equal(mix(1.5), x)


class AttentionBackendTests(unittest.TestCase):
    def test_flash_checkpoint_keeps_its_window_on_cpu(self):
        config = Config(
            n_embed=4,
            n_head=1,
            n_kv_head=1,
            block_size=4,
            sdpa_implementation="flash_attn_jax",
            window_size=(1, 0),
            dtype=jnp.float32,
        )
        layer = Attention(config, nnx.Rngs(0))
        # With zero keys, attention is uniform over the visible positions.
        layer.wkv.kernel.value = jnp.concatenate(
            [jnp.zeros((4, 4)), jnp.eye(4)], axis=1
        )
        layer.wproj.kernel.value = jnp.eye(4)
        with patch("modules.attn.jax.default_backend", return_value="cpu"):
            output, _ = layer(jnp.eye(4)[None, ...])
        np.testing.assert_allclose(output[0, -1], [0, 0, 0.5, 0.5])
