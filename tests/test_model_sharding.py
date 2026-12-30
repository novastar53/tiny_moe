import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import flax.nnx as nnx
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from config import Config
from model_sharding import (
    sharding_summary,
    validate_expert_mesh,
)
from utils import create_sharded_model, training_transform


class ModelShardingTests(unittest.TestCase):
    def setUp(self):
        self.config = Config(
            n_embed=16,
            n_glu_hidden=16,
            n_layer=2,
            n_head=2,
            n_kv_head=1,
            block_size=8,
            vocab_size=32,
            sdpa_implementation="xla",
        )

    def test_invalid_counts_fail_before_model_allocation(self):
        with patch("utils._initialize_sharded_model") as initialize:
            for size in (0, 3, 5, 6, 7, 16):
                with self.subTest(devices=size), self.assertRaisesRegex(
                    ValueError, rf"8 experts across {size} devices.*1, 2, 4, 8"
                ):
                    mesh = (
                        Mesh(jax.devices()[:size], ["devices"])
                        if 0 < size <= jax.device_count()
                        else Mock(size=size)
                    )
                    create_sharded_model(self.config, mesh, nnx.Rngs(0))
            initialize.assert_not_called()

    def test_mesh_must_use_the_expert_axis(self):
        with self.assertRaisesRegex(ValueError, "devices"):
            validate_expert_mesh(self.config, Mesh(jax.devices()[:1], ["other"]))

    def test_layout_and_storage_on_available_meshes(self):
        cfg = self.config
        for count in (1, 2, 4, 8):
            if count > jax.device_count():
                continue
            with self.subTest(devices=count):
                mesh = Mesh(jax.devices()[:count], ["devices"])
                model = create_sharded_model(cfg, mesh, nnx.Rngs(7))
                tx, _ = training_transform(model, max_lr=0.008, warmup_steps=100)
                optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
                stats = sharding_summary(model, optimizer)
                expert_count = 0
                for block in model.h:
                    moe = block.moe
                    self.assertTrue(
                        moe.router_gate.kernel.value.sharding.is_fully_replicated
                    )
                    for param in (
                        moe.w_fc,
                        moe.w_gate,
                        moe.w_proj,
                        moe.b_fc,
                        moe.b_gate,
                        moe.b_proj,
                    ):
                        value = param.value
                        expert_count += value.size
                        self.assertEqual(len(value.addressable_shards), count)
                        for shard in value.addressable_shards:
                            self.assertEqual(
                                shard.data.shape[0], cfg.n_experts // count
                            )

                params = jax.tree.leaves(nnx.state(model, nnx.Param))
                total = sum(p.size for p in params)
                sharded = expert_count if count > 1 else 0
                self.assertEqual(stats["total_params"], total)
                self.assertEqual(stats["sharded_params"], sharded)
                self.assertEqual(stats["replicated_params"], total - sharded)
                self.assertEqual(
                    stats["parameter_bytes_per_device"],
                    4 * (total - sharded + sharded // count),
                )
                state = jax.tree.leaves(nnx.state(optimizer))
                self.assertEqual(
                    stats["optimizer_bytes_per_device"],
                    sum(v.addressable_shards[0].data.nbytes for v in state),
                )

    def test_bias_free_model(self):
        mesh = Mesh(jax.devices()[:1], ["devices"])
        cfg = replace(self.config, moe_bias=False)
        model = create_sharded_model(cfg, mesh, nnx.Rngs(0))
        self.assertFalse(hasattr(model.h[0].moe, "b_fc"))

    def test_reject_replication_and_sharding_on_wrong_axis(self):
        if jax.device_count() < 2:
            self.skipTest(
                "Requires two devices to distinguish sharding from replication"
            )
        mesh = Mesh(jax.devices()[:2], ["devices"])
        model = create_sharded_model(self.config, mesh, nnx.Rngs(7))
        # Leave NNX annotations intact and corrupt only the last block's arrays.
        for name, spec in (
            ("w_gate", PartitionSpec(None, "devices")),
            ("b_proj", PartitionSpec()),
        ):
            with self.subTest(name=name):
                param = getattr(model.h[-1].moe, name)
                original = param.value
                param.value = jax.device_put(original, NamedSharding(mesh, spec))
                with patch(
                    "utils._initialize_sharded_model", return_value=model
                ), self.assertRaisesRegex(RuntimeError, rf"h\[1\]\.moe\.{name}"):
                    create_sharded_model(self.config, mesh, nnx.Rngs(7))
                param.value = original
