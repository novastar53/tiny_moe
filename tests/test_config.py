import unittest
from unittest.mock import patch

import flax.nnx as nnx
import jax.numpy as jnp

from config import Config
from tiny_moe import Tiny_MoE


class ConfigTests(unittest.TestCase):
    def test_production_model_shapes(self):
        config = Config()
        # Trace shapes without allocating production weights.
        model = nnx.eval_shape(lambda: Tiny_MoE(config, nnx.Rngs(default=0)))
        self.assertEqual(len(model.h), 30)
        self.assertEqual(model.embedding.embedding.shape, (50304, 672))
        self.assertEqual((config.n_head, config.n_kv_head), (12, 4))
        self.assertEqual(model.h[0].attn.rope_omega.shape, (4096, 56))
        self.assertEqual(model.h[0].moe.w_fc.shape, (8, 672, 2048))
        self.assertEqual(model.h[0].moe.b_fc.shape, (8, 1, 2048))
        self.assertEqual(model.h[0].moe.expert_capacity(config.block_size), 1280)
        self.assertEqual(config.dtype, jnp.bfloat16)
        for block in model.h:
            self.assertEqual(block.attn.config.window_size, (512, 0))

    def test_attention_backend_and_explicit_override(self):
        for platform, expected in (("cpu", "xla"), ("gpu", "flash_attn_jax")):
            with self.subTest(platform=platform), patch(
                "config.jax.default_backend", return_value=platform
            ):
                self.assertEqual(Config().sdpa_implementation, expected)
                self.assertEqual(
                    Config(sdpa_implementation="xla").sdpa_implementation, "xla"
                )
