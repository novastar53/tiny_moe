import tempfile
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp

from config import Config
from inference import get_logits, get_tokenizer, load_model
from tests.fixtures import Tokens
from training_checkpoint import new_checkpoints, save_training
from utils import create_sharded_model, step_fn


@dataclass
class Training:
    max_lr: float = 0.003


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.root = (
            Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "run"
        )
        self.mesh = jax.sharding.Mesh(jax.devices(), ["devices"])
        self.config = Config(
            n_layer=2,
            n_embed=16,
            n_glu_hidden=16,
            n_head=2,
            n_kv_head=1,
            block_size=8,
            vocab_size=32,
            sdpa_implementation="xla",
        )

    def test_restores_only_model_at_latest_or_selected_step(self):
        cfg = replace(self.config, value_residual_mode="interpolate", z_loss_coeff=0.0)
        trainer = Training()
        train, val = Tokens("train"), Tokens("val")
        inputs = jnp.arange(64).reshape(8, 8) % 32
        expected = {}
        forward = nnx.jit(lambda m, x: m(x)[0])
        with self.mesh, new_checkpoints(self.root) as manager:
            model = create_sharded_model(
                cfg, self.mesh, nnx.Rngs(default=11, gate_noise=12)
            )
            optimizer = nnx.Optimizer(model, optax.adamw(trainer.max_lr), wrt=nnx.Param)
            sharding = jax.sharding.NamedSharding(self.mesh, cfg.expert_partition_spec)
            for step in (1, 2):
                model.train(add_noise=True, load_balance_loss=True, z_loss=True)
                x, y = train()
                step_fn(
                    model,
                    optimizer,
                    jax.device_put(x[0], sharding),
                    jax.device_put(y[0], sharding),
                )
                save_training(manager, model, optimizer, trainer, train, val)
                model.eval(add_noise=False, load_balance_loss=False, z_loss=False)
                expected[step] = forward(model, inputs)

        self.assertFalse(np.array_equal(expected[1], expected[2]))
        (self.root / "3.orbax-checkpoint-tmp").mkdir()
        restore = ocp.CheckpointManager.restore
        with patch.object(
            ocp.CheckpointManager, "restore", autospec=True, side_effect=restore
        ) as calls:
            latest = load_model(self.root, config=self.config)
        args = calls.call_args.kwargs["args"]
        self.assertTrue(args.partial_restore)
        self.assertEqual(set(args.item), {"model"})
        self.assertEqual(latest.config, cfg)
        self.assertFalse(latest.load_balance_loss or latest.z_loss)
        for block in latest.h:
            self.assertFalse(
                block.moe.add_noise or block.moe.z_loss or block.moe.load_balance_loss
            )

        def shardings():
            return [x.sharding for x in jax.tree.leaves(nnx.state(latest))]

        before = shardings()
        np.testing.assert_array_equal(get_logits(latest, inputs), expected[2])
        # Generation right-pads the prompt to keep one compiled input shape.
        padded = inputs[:1].at[:, 4:].set(0)
        for pos in (0, 3):
            np.testing.assert_array_equal(
                get_logits(latest, padded, position=pos), expected[2][:1, pos, :]
            )
        self.assertEqual(shardings(), before)
        with self.assertRaisesRegex(ValueError, "Position"):
            get_logits(latest, padded, position=8)
        for a, b in zip(
            jax.tree.leaves(nnx.state(model)),
            jax.tree.leaves(nnx.state(latest)),
            strict=True,
        ):
            if jax.dtypes.issubdtype(a.dtype, jax.dtypes.prng_key):
                a, b = jax.random.key_data(a), jax.random.key_data(b)
            np.testing.assert_array_equal(a, b)
        first = load_model(self.root, step=1, config=self.config)
        np.testing.assert_array_equal(get_logits(first, inputs), expected[1])
        with self.assertRaises(FileNotFoundError):
            load_model(self.root, step=3, config=self.config)
        with self.assertRaisesRegex(ValueError, "n_layer"):
            load_model(self.root)
        with self.assertRaisesRegex(ValueError, "rope_theta"):
            load_model(self.root, config=replace(self.config, rope_theta=0.01))
        with self.assertRaisesRegex(ValueError, "context"):
            get_logits(first, jnp.ones((1, 9), dtype=int))

        single = jax.sharding.Mesh(jax.devices()[:1], ["devices"])
        portable = load_model(self.root, config=self.config, mesh=single)
        self.assertEqual(
            portable.h[0].moe.w_fc.value.sharding.device_set, set(jax.devices()[:1])
        )
        np.testing.assert_array_equal(get_logits(portable, inputs[:1]), expected[2][:1])

    def test_missing_or_incomplete_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            load_model(self.root)
        self.assertFalse(self.root.exists())
        with self.assertRaisesRegex(ValueError, "step"):
            load_model(self.root, step=-1)
        (self.root / "1.orbax-checkpoint-tmp").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "No completed"):
            load_model(self.root)

    def test_training_tokenizer(self):
        with patch("inference.tiktoken.get_encoding") as lookup:
            self.assertIs(get_tokenizer(), lookup.return_value)
            lookup.assert_called_once_with("gpt2")
