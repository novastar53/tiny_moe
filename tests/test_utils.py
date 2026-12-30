import csv
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from config import Config
from tiny_moe import Tiny_MoE
from utils import (
    append_routing_metrics,
    compute_val_loss,
    inverse_sqrt_schedule,
    loss_fn,
    plot_lr_schedule,
    step_fn,
    token_loss,
    training_transform,
)


class LearningRatePlotTests(unittest.TestCase):
    def test_billion_step_plot_preserves_peak_and_decay_without_full_array(self):
        plot = Mock()
        output = io.StringIO()
        total, width = 1_562_500_000, 100
        warmup = total // 100
        # Catch a return to the original allocation before it can exhaust RAM.
        with (
            patch.dict("sys.modules", plotext=plot),
            patch("utils.jnp.arange", side_effect=AssertionError("full schedule")),
            redirect_stdout(output),
        ):
            plot_lr_schedule(total, 0.008, 0.01, width=width)
        steps, rates = plot.plot.call_args_list[0].args
        self.assertLessEqual(len(steps), width + 3)
        self.assertEqual(steps, sorted(set(steps)))
        self.assertEqual((steps[0], steps[-1]), (0, total - 1))
        self.assertIn(warmup - 1, steps)
        self.assertIn(warmup, steps)
        self.assertAlmostEqual(rates[steps.index(warmup - 1)], 0.008)
        self.assertAlmostEqual(rates[-1], 0.0008)
        self.assertIn("0.000800", output.getvalue())
        plot.show.assert_called_once()

    def test_short_plot_matches_every_optimizer_update(self):
        for total, warmup in ((1, 1), (12, 3), (12, 0), (12, 12)):
            with self.subTest(total=total, warmup=warmup):
                plot = Mock()
                with patch.dict("sys.modules", plotext=plot), redirect_stdout(
                    io.StringIO()
                ):
                    plot_lr_schedule(total, 0.008, warmup / total)
                steps, rates = plot.plot.call_args_list[0].args
                self.assertEqual(steps, list(range(total)))
                expected = inverse_sqrt_schedule(jnp.arange(total), 0.008, warmup)
                np.testing.assert_allclose(rates, expected, rtol=1e-6)


class LossTests(unittest.TestCase):
    def test_chunked_loss_and_gradients_match_fp32(self):
        for length, cap in ((8, 0), (256, 30), (150, 3)):
            with self.subTest(length=length, cap=cap):
                scores = jax.random.normal(
                    jax.random.key(1), (2, length, 32), dtype=jnp.bfloat16
                )
                targets = jax.random.randint(jax.random.key(2), (2, length), 0, 32)

                def reference(x):
                    x = x.astype(jnp.float32)
                    if cap:
                        x = cap * jnp.tanh(x / cap)
                    return optax.softmax_cross_entropy_with_integer_labels(
                        x, targets
                    ).mean()

                expected, grad = jax.value_and_grad(reference)(scores)
                actual, d = jax.jit(
                    jax.value_and_grad(lambda x: token_loss(x, targets, cap))
                )(scores)
                self.assertEqual(actual.dtype, jnp.float32)
                np.testing.assert_allclose(actual, expected, rtol=2e-6)
                np.testing.assert_allclose(
                    d.astype(float), grad.astype(float), rtol=0.01, atol=1e-7
                )

    def test_training_metrics_and_validation(self):
        config = Config(
            n_embed=16,
            n_glu_hidden=16,
            n_layer=2,
            n_head=2,
            n_kv_head=1,
            block_size=8,
            vocab_size=32,
            load_balance_loss_coeff=0.2,
        )
        with jax.sharding.Mesh(jax.devices(), ["devices"]):
            model = Tiny_MoE(config, nnx.Rngs(default=1))
            model.train(load_balance_loss=True, z_loss=True, remat_experts=True)
            optimizer = nnx.Optimizer(model, optax.adamw(0.001), wrt=nnx.Param)
            x = jnp.arange(64).reshape(8, 8) % 32
            y = (x + 1) % 32
            loss, (ce, balance, z) = loss_fn(model, x, y)
            np.testing.assert_allclose(
                loss, ce + 0.2 * balance + config.z_loss_coeff * z
            )
            np.testing.assert_allclose(
                compute_val_loss(model, x, y), (loss, ce), rtol=1e-5
            )
            *losses, stats = step_fn(model, optimizer, x, y, return_routing=True)
            np.testing.assert_allclose(losses, (loss, ce, balance, z), rtol=1e-5)
            self.assertEqual(stats["requested"].shape, (2, 8))
            np.testing.assert_array_equal(stats["requested"].sum(axis=1), 128)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "routing.csv"
            for step in (100, 200):
                append_routing_metrics(path, step, jax.device_get(stats))
            with path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["step"] for r in rows], ["100", "100", "200", "200"])
            self.assertEqual([r["layer"] for r in rows], ["0", "1", "0", "1"])
            self.assertEqual(int(rows[1]["accepted_7"]), int(stats["accepted"][1, 7]))

    def test_chunked_tied_projection_matches_full_loss_and_gradients(self):
        config = Config(
            n_embed=8,
            n_glu_hidden=8,
            n_layer=1,
            n_head=2,
            n_kv_head=1,
            vocab_size=32,
            block_size=257,
            dtype=jnp.float32,
        )
        with jax.sharding.Mesh(jax.devices(), ["devices"]):
            model = Tiny_MoE(config, nnx.Rngs(default=9))
            model.train(load_balance_loss=True, z_loss=True)
            x = jnp.arange(8 * 257).reshape(8, 257) % 32
            targets = (x + 1) % 32

            def full(layer):
                logits, balance, z = layer(x)
                self.assertEqual(logits.shape, (8, 257, 32))
                scores = config.logit_softcap * jnp.tanh(logits / config.logit_softcap)
                ce = optax.softmax_cross_entropy_with_integer_labels(
                    scores, targets
                ).mean()
                return (
                    ce
                    + config.load_balance_loss_coeff * balance
                    + config.z_loss_coeff * z
                )

            expected, full_grads = nnx.value_and_grad(full)(model)
            actual, chunk_grads = nnx.value_and_grad(
                lambda layer: loss_fn(layer, x, targets)[0]
            )(model)
            np.testing.assert_allclose(actual, expected, rtol=2e-6)
            for a, b in zip(
                jax.tree.leaves(full_grads), jax.tree.leaves(chunk_grads), strict=True
            ):
                np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)

    def test_projection_chunks_are_bounded_in_bf16(self):
        x = jnp.ones((2, 301, 8), dtype=jnp.bfloat16)
        labels = jnp.zeros((2, 301), dtype=jnp.uint16)
        weights = jax.random.normal(jax.random.key(0), (32, 8), dtype=x.dtype)

        def project(chunk):
            self.assertLessEqual(chunk.shape[1], 128)
            return chunk @ weights.T

        actual = token_loss(x, labels, 0.0, project=project)
        expected = token_loss(x @ weights.T, labels, 0.0)
        np.testing.assert_allclose(actual, expected, rtol=1e-6)


class WeightDecayTests(unittest.TestCase):
    def setUp(self):
        config = Config(
            n_embed=8,
            n_glu_hidden=12,
            n_experts=2,
            n_layer=1,
            n_head=2,
            n_kv_head=1,
            block_size=8,
            vocab_size=16,
            moe_bias=True,
            dtype=jnp.float32,
        )
        self.model = Tiny_MoE(config, nnx.Rngs(0))
        # Zero-initialized biases and projections would hide accidental decay.
        params = nnx.state(self.model, nnx.Param)
        nnx.update(self.model, jax.tree.map(jnp.ones_like, params))
        self.lr, self.decay = 0.01, 0.1
        tx, self.decay_count = training_transform(
            self.model, max_lr=self.lr, warmup_steps=1, weight_decay=self.decay
        )
        self.optimizer = nnx.Optimizer(self.model, tx, wrt=nnx.Param)

    def test_zero_gradients_isolate_adamw_decay(self):
        grads = jax.tree.map(jnp.zeros_like, nnx.state(self.model, nnx.Param))
        self.optimizer.update(self.model, grads)

        block = self.model.h[0]
        moe = block.moe
        weights = (
            self.model.embedding.embedding,
            block.attn.wq.kernel,
            block.attn.wkv.kernel,
            block.attn.wproj.kernel,
            moe.router_gate.kernel,
            moe.w_fc,
            moe.w_gate,
            moe.w_proj,
        )
        for weight in weights:
            np.testing.assert_allclose(
                weight.value, 1 - self.lr * self.decay, rtol=1e-6
            )
        for param in (
            moe.b_fc,
            moe.b_gate,
            moe.b_proj,
            moe.router_gate.bias,
            self.model.rms_n_f.scale,
            self.model.value_residual_lambdas,
        ):
            np.testing.assert_array_equal(param.value, 1.0)
        self.assertEqual(self.decay_count, sum(w.value.size for w in weights))

    def test_expert_biases_still_learn_from_gradients(self):
        inputs = jnp.ones((2, 1, 8))

        def loss(model):
            output = model.h[0].moe._apply_experts(inputs)
            return jnp.mean(output**2)

        with jax.sharding.Mesh(jax.devices()[:1], ["devices"]):
            before, grads = nnx.value_and_grad(loss)(self.model)
            self.optimizer.update(self.model, grads)
            self.assertLess(loss(self.model), before)
        moe = self.model.h[0].moe
        for bias in (moe.b_fc, moe.b_gate, moe.b_proj):
            np.testing.assert_array_less(bias.value, 1.0)
