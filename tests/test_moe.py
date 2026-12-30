import unittest

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from config import Config
from modules.moe import MoE


class MoETests(unittest.TestCase):
    def test_causal_overflow(self):
        config = Config(
            n_embed=8, n_glu_hidden=8, block_size=4096, expert_load_factor=1.25
        )
        layer = MoE(config, nnx.Rngs(default=2, gate_noise=5))
        self.assertEqual(layer.expert_capacity(4096), 1280)
        self.assertEqual(layer.expert_capacity(2048), 1280)
        self.assertEqual(layer.expert_capacity(4), 4)
        layer.router_gate.kernel.value = jnp.eye(8)
        for weight in (layer.w_fc, layer.w_gate, layer.w_proj):
            weight.value = jnp.tile(jnp.eye(8), (8, 1, 1))

        def token(i, j):
            return 2 * jax.nn.one_hot(i, 8) + jax.nn.one_hot(j, 8)

        # Expert 1 is token zero's second choice and 1280 later first choices.
        x = jnp.tile(token(4, 5), (4096, 1))
        x = x.at[0].set(token(0, 1)).at[1:1281].set(token(1, 2))
        x = jnp.tile(x.astype(jnp.bfloat16), (jax.device_count(), 1, 1))
        with jax.sharding.Mesh(jax.devices(), ["devices"]):
            forward = jax.jit(lambda inputs: layer(inputs)["y"])
            y = forward(x)
            changed = forward(x.at[:, 1280, 1].set(3))
        np.testing.assert_array_equal(y[:, :1280], changed[:, :1280])
        self.assertGreater(float(y[0, 0, 1]), 0)
        # Both experts eventually overflow. No other token's output may leak.
        np.testing.assert_array_equal(y[:, -1], 0)

    def test_dispatch_matches_sequential_reference(self):
        # Each expert computes x**3 plus its ID. A sequential reference can
        # therefore check the full dispatch, expert, and weighted gather path.
        rng = np.random.default_rng(7)
        for k, batch_size in ((1, 8), (2, 6), (3, 16)):
            with self.subTest(top_k=k, batch=batch_size):
                config = Config(
                    n_embed=8,
                    n_glu_hidden=8,
                    dtype=jnp.float32,
                    block_size=16,
                    expert_top_k=k,
                    expert_load_factor=1.0,
                    moe_bias=True,
                )
                layer = MoE(config, nnx.Rngs(default=3))
                layer.router_gate.kernel.value = jnp.eye(8)
                for weight in (layer.w_fc, layer.w_gate, layer.w_proj):
                    weight.value = jnp.tile(jnp.eye(8), (8, 1, 1))
                layer.b_proj.value = jnp.broadcast_to(
                    jnp.arange(8, dtype=jnp.float32)[:, None, None], (8, 1, 8)
                )
                x = rng.uniform(0.1, 1, (batch_size, 16, 8)).astype(np.float32)
                x[:, :, 0] += 1  # Skew demand for expert zero.
                expected = np.zeros_like(x)
                for b, sequence in enumerate(x):
                    remaining = np.full(8, 2 * k)
                    for t, token in enumerate(sequence):
                        probs = np.exp(token) / np.exp(token).sum()
                        for expert in np.argsort(-token)[:k]:
                            if remaining[expert]:
                                remaining[expert] -= 1
                                expected[b, t] += probs[expert] * (token**3 + expert)

                with jax.sharding.Mesh(jax.devices(), ["devices"]):
                    actual = jax.jit(lambda inputs: layer(inputs)["y"])(jnp.asarray(x))
                np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-6)

    def test_zero_capacity_rejected(self):
        layer = MoE(
            Config(n_embed=8, n_glu_hidden=8, expert_load_factor=0.0), nnx.Rngs(0)
        )
        with self.assertRaisesRegex(ValueError, "capacity"):
            layer(jnp.ones((1, 8, 8)))

    def test_overflow_gradients(self):
        layer = MoE(Config(n_embed=2, n_glu_hidden=2), nnx.Rngs(default=1))
        indices = jnp.array([[0, 1]])
        positions = jnp.array([[0, 1]])
        weights = jnp.array([[0.6, 0.4]])

        def collect(slots):
            return layer._collect_outputs(slots, indices, positions, weights).sum()

        slots = jnp.ones((2, 1, 2))
        self.assertAlmostEqual(float(collect(slots)), 1.2)
        np.testing.assert_array_equal(jax.grad(collect)(slots)[1], 0)

    def test_dispatch_gradients_at_capacity(self):
        layer = MoE(Config(n_embed=2, n_glu_hidden=2, n_experts=3), nnx.Rngs(default=1))
        # Token 0 gets both routes. Token 1 only gets expert 2, token 2 gets none.
        probs = jnp.array([[0.6, 0.4, 0.0], [0.5, 0.1, 0.4], [0.2, 0.5, 0.3]])

        def loss(inputs):
            weights, positions, indices, slots = layer.assign_per_batch_experts(
                inputs, probs, expert_cap=1
            )
            return layer._collect_outputs(slots, indices, positions, weights).sum()

        gradients = jax.jit(jax.grad(loss))(jnp.ones((3, 2)))
        np.testing.assert_allclose(gradients, [[1, 1], [0.4, 0.4], [0, 0]])

    def test_router_extreme_logits(self):
        config = Config(n_embed=8, n_glu_hidden=8)
        layer = MoE(config, nnx.Rngs(0))
        layer.z_loss = True
        layer.router_gate.kernel.value = jnp.zeros((8, 8))
        x = jnp.ones((8, 8, 8), dtype=jnp.bfloat16)

        def objective(m):
            out = m(x, return_routing=True)
            return out["z_loss"], out["routing"]["entropy"]

        with jax.sharding.Mesh(jax.devices(), ["devices"]):
            for bias in (100.0, -100.0):
                layer.router_gate.bias.value = jnp.full((8,), bias)
                (z, entropy), grads = nnx.value_and_grad(objective, has_aux=True)(layer)
                self.assertEqual(z.dtype, jnp.float32)
                normalizer = bias + np.log(8)
                np.testing.assert_allclose(z, normalizer**2, rtol=1e-6)
                np.testing.assert_allclose(entropy, np.log(8), rtol=1e-6)
                np.testing.assert_allclose(
                    grads.router_gate.bias.value, 2 * normalizer / 8, rtol=2e-6
                )

    def test_routing_counts_and_balance_for_variable_k(self):
        x = jnp.ones((8, 8, 8), dtype=jnp.bfloat16)
        with jax.sharding.Mesh(jax.devices(), ["devices"]):
            for k in (1, 2, 3):
                with self.subTest(k=k):
                    config = Config(
                        n_embed=8,
                        n_glu_hidden=8,
                        block_size=8,
                        expert_top_k=k,
                        expert_load_factor=1.0,
                    )
                    layer = MoE(config, nnx.Rngs(0))
                    layer.load_balance_loss = True
                    layer.router_gate.kernel.value = jnp.zeros((8, 8))
                    out = layer(x, return_routing=True)
                    stats = out["routing"]
                    np.testing.assert_array_equal(
                        stats["requested"], [64] * k + [0] * (8 - k)
                    )
                    np.testing.assert_array_equal(
                        stats["accepted"], [8 * k] * k + [0] * (8 - k)
                    )
                    self.assertEqual(float(out["load_balance_loss"]), 1.0)
                    self.assertEqual(float(stats["top_k_mass"]), k / 8)
                    self.assertEqual(float(stats["overflow"]), 1 - k / 8)
                    self.assertEqual(float(stats["unrouted"]), 1 - k / 8)
                    self.assertEqual(out["y"].dtype, x.dtype)

    def test_exchange_preserves_values_and_reverse_gradients(self):
        layer = MoE(Config(n_embed=8, n_glu_hidden=8), nnx.Rngs(0))
        with jax.sharding.Mesh(jax.devices(), ["devices"]):
            for axis, shape in ((1, (16, 8, 4)), (2, (8, 2, 8, 4))):
                x = jax.random.normal(jax.random.key(1), shape, dtype=jnp.bfloat16)
                expected = x.swapaxes(0, axis)
                dy = jax.random.normal(jax.random.key(2), expected.shape, dtype=x.dtype)
                y, backward = jax.vjp(lambda a: layer._swap_partitions(a, axis), x)
                np.testing.assert_array_equal(y, expected)
                np.testing.assert_array_equal(backward(dy)[0], dy.swapaxes(0, axis))

    def test_remat_matches_expert_outputs_and_gradients(self):
        config = Config(n_embed=8, n_glu_hidden=8, moe_bias=True)
        layer = MoE(config, nnx.Rngs(7))
        layer.w_proj.value = jnp.tile(jnp.eye(8), (8, 1, 1))
        x = jax.random.normal(jax.random.key(1), (8, 8, 8), dtype=config.dtype)

        def objective(m):
            return m(x)["y"].astype(jnp.float32).sum()

        with jax.sharding.Mesh(jax.devices(), ["devices"]):
            self.assertTrue(layer.remat_experts)
            actual, remat_grads = nnx.value_and_grad(objective)(layer)
            layer.remat_experts = False
            expected, grads = nnx.value_and_grad(objective)(layer)
        np.testing.assert_array_equal(actual, expected)
        for a, b in zip(
            jax.tree.leaves(grads), jax.tree.leaves(remat_grads), strict=True
        ):
            np.testing.assert_array_equal(a, b)
