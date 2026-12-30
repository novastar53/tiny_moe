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
    def uniform_attention(self, backend, length, width=4, **kwargs):
        config = Config(
            n_embed=width,
            n_head=1,
            n_kv_head=1,
            block_size=length,
            sdpa_implementation=backend,
            **kwargs,
        )
        layer = Attention(config, nnx.Rngs(0))
        # Zero keys make attention uniform over visible positions.
        layer.wkv.kernel.value = jnp.concatenate(
            [jnp.zeros((width, width)), jnp.eye(width)], axis=1
        )
        layer.wproj.kernel.value = jnp.eye(width)
        return layer

    def test_causal_windows_and_cpu_fallbacks(self):
        # Identity values expose every attention probability, including
        # any accidental access to a future token.
        x = jnp.eye(4)[None, ...]
        with patch("modules.attn.jax.default_backend", return_value="cpu"):
            for backend in ("xla", "slow", "flash_attn_jax", "cudnn"):
                for window in ((1, 0), (0, 0), (-1, -1), (1, 2)):
                    with self.subTest(backend=backend, window=window):
                        layer = self.uniform_attention(
                            backend, 4, window_size=window, dtype=jnp.float32
                        )
                        output, _ = layer(x)
                        expected = np.zeros((4, 4))
                        for i in range(4):
                            start = max(0, i - window[0]) if window[0] >= 0 else 0
                            expected[i, start : i + 1] = 1 / (i - start + 1)
                        np.testing.assert_allclose(output[0], expected, atol=1e-7)

    def test_production_window_includes_512_but_excludes_513(self):
        # Use native CUDA kernels when available. Each marker occupies a
        # separate value channel so BF16 rounding cannot hide a dropped key.
        x = jnp.zeros((1, 1024, 64), dtype=jnp.bfloat16)
        x = x.at[0, 0, 0].set(1).at[0, 1, 1].set(1).at[0, 513, 2].set(1)
        for backend in ("xla", "slow", "flash_attn_jax", "cudnn"):
            with self.subTest(backend=backend):
                layer = self.uniform_attention(backend, 1024, width=64)
                output, _ = layer(x)
                actual = output[0, 512:514, :3].astype(jnp.float32)
                expected = np.array([[1, 1, 0], [0, 1, 1]]) / 513
                np.testing.assert_allclose(actual, expected, rtol=0.01, atol=0)

    def test_grouped_attention_matches_xla_outputs_and_gradients(self):
        x = jax.random.normal(jax.random.key(0), (2, 7, 16))
        dy = jax.random.normal(jax.random.key(1), x.shape)

        def run(backend):
            config = Config(
                n_embed=16,
                n_head=4,
                n_kv_head=2,
                block_size=7,
                window_size=(2, 0),
                sdpa_implementation=backend,
                dtype=jnp.float32,
            )
            layer = Attention(config, nnx.Rngs(7))
            layer.wproj.kernel.value = jnp.eye(16)
            y, backward = jax.vjp(lambda inputs: layer(inputs)[0], x)
            return y, backward(dy)[0]

        expected = run("xla")
        actual = run("slow")
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
