import unittest

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from config import Config
from tiny_moe import Tiny_MoE
from utils import step_fn, training_transform


class TinyMoETests(unittest.TestCase):
    def test_value_residual_keeps_small_warmup_update(self):
        config = Config(
            n_embed=16,
            n_glu_hidden=16,
            n_layer=2,
            n_head=2,
            n_kv_head=1,
            vocab_size=32,
            block_size=8,
            dtype=jnp.bfloat16,
            sdpa_implementation="xla",
        )
        with jax.sharding.Mesh(jax.devices(), ["devices"]):
            model = Tiny_MoE(config, nnx.Rngs(default=7))
            model.train(add_noise=False)
            # The zero-initialized projection would block the first gradient.
            model.h[1].attn.wproj.kernel.value = jnp.eye(config.n_embed)
            tx, _ = training_transform(
                model, max_lr=8e-3, warmup_steps=1000, weight_decay=0.0
            )
            optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
            inputs = jnp.arange(64).reshape(8, 8) % config.vocab_size
            step_fn(model, optimizer, inputs, (inputs + 1) % config.vocab_size)

        # Only later layers mix in the first layer's values. This update
        # is smaller than the spacing between BF16 values around 0.5.
        weights = model.value_residual_lambdas.value
        self.assertNotEqual(float(weights[1]), config.value_residual_init)
        self.assertEqual(
            float(weights[1].astype(config.dtype)), config.value_residual_init
        )
        self.assertEqual(weights.dtype, jnp.float32)

    def test_model_logits_are_causal(self):
        config = Config(
            n_embed=16,
            n_glu_hidden=16,
            n_layer=2,
            n_head=2,
            n_kv_head=1,
            vocab_size=32,
            block_size=16,
            expert_load_factor=1.0,
        )
        with jax.sharding.Mesh(jax.devices(), ["devices"]):
            model = Tiny_MoE(config, nnx.Rngs(default=7))
            # Default zero projections would bypass attention and experts.
            for block in model.h:
                block.attn.wproj.kernel.value = jnp.eye(16)
                for weight in (block.moe.w_fc, block.moe.w_gate, block.moe.w_proj):
                    weight.value = jnp.tile(jnp.eye(16), (8, 1, 1))
            x = jnp.tile(jnp.arange(16), (8, 1))
            forward = jax.jit(lambda tokens: model(tokens)[0])
            logits = forward(x)
            changed = forward(x.at[:, 8:].add(16))
        self.assertTrue(np.isfinite(logits).all())
        np.testing.assert_array_equal(logits[:, :8], changed[:, :8])
        self.assertFalse(np.array_equal(logits[:, 8:], changed[:, 8:]))

    def test_layer_mean_scales_both_auxiliary_losses_only(self):
        def forward(reduction):
            cfg = Config(
                n_embed=16,
                n_glu_hidden=16,
                n_layer=2,
                n_head=2,
                n_kv_head=1,
                vocab_size=32,
                block_size=8,
                aux_loss_reduction=reduction,
            )
            model = Tiny_MoE(cfg, nnx.Rngs(default=7))
            model.train(load_balance_loss=True, z_loss=True, add_noise=False)
            return model(jnp.arange(64).reshape(8, 8) % 32)

        with jax.sharding.Mesh(jax.devices(), ["devices"]):
            logits, *totals = forward("sum")
            other, *means = forward("mean")
        np.testing.assert_array_equal(logits, other)
        self.assertTrue(np.all(np.asarray(totals) > 0))
        np.testing.assert_allclose(np.asarray(totals) / 2, means)

    def test_prefix_logits_match_full_block_under_expert_overflow(self):
        config = Config(
            n_embed=8,
            n_glu_hidden=8,
            n_layer=1,
            n_head=2,
            n_kv_head=1,
            vocab_size=32,
            block_size=16,
            expert_load_factor=1.25,
            moe_bias=True,
        )
        with jax.sharding.Mesh(jax.devices(), ["devices"]):
            model = Tiny_MoE(config, nnx.Rngs(default=7))
            # Every token requests the same two experts. Each has five slots.
            moe = model.h[0].moe
            moe.router_gate.kernel.value = jnp.zeros_like(moe.router_gate.kernel.value)
            moe.b_proj.value = jnp.ones_like(moe.b_proj.value)
            tokens = jnp.tile(jnp.arange(16), (8, 1))
            forward = jax.jit(lambda x: model(x, return_routing=True))
            full, _, _, routing = forward(tokens)
            self.assertEqual(float(routing["unrouted"][0]), 11 / 16)
            for length in (4, 8):
                with self.subTest(length=length):
                    prefix, _, _, stats = forward(tokens[:, :length])
                    np.testing.assert_array_equal(prefix, full[:, :length])
                    self.assertEqual(
                        int(stats["accepted"].sum()), 8 * 2 * min(length, 5)
                    )
