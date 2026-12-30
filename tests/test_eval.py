import csv
import io
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from config import Config
from dataloader import BIN_HEADER_SIZE, BIN_MAGIC_NUMBER, HuggingfaceDataLoader
from eval import evaluate, main
from tests.fixtures import Tokens
from utils import compute_val_loss, create_sharded_model, run_validation


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.shard = self.root / "fineweb_val_000000.bin"
        self.lookup = self.enterContext(patch("dataloader.tiktoken.get_encoding"))
        self.config = Config(
            n_embed=8,
            n_glu_hidden=8,
            n_head=2,
            n_kv_head=1,
            vocab_size=32,
            block_size=8,
            n_layer=2,
            sdpa_implementation="xla",
            logit_softcap=0.1,
        )
        self.mesh = jax.sharding.Mesh(jax.devices(), ["devices"])
        self.model = create_sharded_model(
            self.config, self.mesh, nnx.Rngs(default=11, gate_noise=42)
        )
        # Each layer overloads a different pair of experts.
        for i, block in enumerate(self.model.h):
            gate = block.moe.router_gate
            gate.kernel.value = jnp.zeros_like(gate.kernel.value)
            gate.bias.value = jnp.zeros(8).at[2 * i : 2 * i + 2].set(2.0)
        data = np.random.default_rng(7).integers(0, 32, 2 * 8 * 8 + 1, dtype=np.uint16)
        header = np.zeros(BIN_HEADER_SIZE, np.int32)
        header[:3] = BIN_MAGIC_NUMBER, 1, len(data)
        with self.shard.open("xb") as f:
            header.tofile(f)
            data.tofile(f)

    def test_validation_matches_host_average_with_one_transfer(self):
        spec = jax.sharding.NamedSharding(self.mesh, self.config.expert_partition_spec)
        reference = Tokens("val")
        loader = Tokens("val")
        self.model.eval(add_noise=False, load_balance_loss=False, z_loss=False)
        with self.mesh:
            losses = []
            for _ in range(50):
                x, y = reference()
                pair = compute_val_loss(
                    self.model, jax.device_put(x[0], spec), jax.device_put(y[0], spec)
                )
                losses.append([value.item() for value in pair])

            self.model.train(add_noise=True, load_balance_loss=True, z_loss=True)
            with patch("utils.jax.device_get", wraps=jax.device_get) as transfer:
                actual = run_validation(
                    self.model, loader, spec, num_batches=50, should_stop=lambda: False
                )
            transfer.assert_called_once()
            self.assertEqual(transfer.call_args.args[0].shape, (2,))
        self.assertEqual(loader.cursor(), reference.cursor())
        np.testing.assert_allclose(actual, np.mean(losses, axis=0), rtol=1e-6)
        self.assertTrue(all(isinstance(value, float) for value in actual))

    def test_shutdown_skips_validation_before_reading_any_data(self):
        loader = Tokens("val")
        with patch("utils.nnx.clone") as clone, patch.object(
            Tokens, "__call__"
        ) as read:
            metrics = run_validation(self.model, loader, None, should_stop=lambda: True)
        self.assertIsNone(metrics)
        clone.assert_not_called()
        read.assert_not_called()

    def test_stop_during_batch_read_restores_cursor_before_dispatch(self):
        loader = Tokens("val")
        loader()
        start = loader.cursor()
        with patch("utils.compute_val_loss") as compute:
            metrics = run_validation(
                self.model, loader, None, should_stop=lambda: loader.cursor() != start
            )
        self.assertIsNone(metrics)
        self.assertEqual(loader.cursor(), start)
        compute.assert_not_called()

    def test_validation_preserves_model_state(self):
        self.model.train(
            add_noise=True, load_balance_loss=True, z_loss=False, remat_experts=False
        )
        spec = jax.sharding.NamedSharding(self.mesh, self.config.expert_partition_spec)
        graph, state = nnx.split(self.model)

        def assert_unchanged():
            current_graph, current_state = nnx.split(self.model)
            self.assertEqual(graph, current_graph)
            for before, after in zip(
                jax.tree.leaves(state), jax.tree.leaves(current_state), strict=True
            ):
                self.assertIs(before, after)

        with self.mesh:
            run_validation(self.model, Tokens("val"), spec, num_batches=2)
            assert_unchanged()
            with self.assertRaisesRegex(ValueError, "num_batches"):
                run_validation(self.model, Tokens("val"), spec, num_batches=0)
            x, y = Tokens("val")()
            batches = iter([(x[0], y[0])])
            with self.assertRaises(StopIteration):
                run_validation(self.model, batches.__next__, spec, num_batches=2)
            assert_unchanged()

    def test_matches_training_cross_entropy_and_repeats_from_start(self):
        loader = HuggingfaceDataLoader(
            str(self.root), 8, 8, 1, label="val", download=False
        )
        spec = jax.sharding.NamedSharding(self.mesh, self.config.expert_partition_spec)
        with self.mesh, jax.default_matmul_precision("BF16_BF16_F32"):
            _, reference = run_validation(self.model, loader, spec, num_batches=2)
        self.model.train(add_noise=True, load_balance_loss=True, z_loss=True)
        kwargs = dict(data_dir=self.root, num_batches=2, batch_size=8, download=False)
        metrics = evaluate(self.model, **kwargs)
        self.assertEqual(metrics, evaluate(self.model, **kwargs))
        self.assertEqual(metrics["tokens"], 128)
        np.testing.assert_allclose(metrics["cross_entropy"], reference, rtol=1e-6)
        np.testing.assert_allclose(
            metrics["perplexity"], math.exp(reference), rtol=1e-6
        )
        self.assertTrue(self.model.h[0].moe.add_noise)
        self.assertTrue(self.model.load_balance_loss and self.model.z_loss)
        self.lookup.assert_not_called()

        self.assertEqual(metrics["overflow"], 0.75)
        self.assertEqual(metrics["unrouted"], 0.75)
        self.assertEqual(metrics["requested"], [128] * 4 + [0] * 4)
        self.assertEqual(metrics["accepted"], [32] * 4 + [0] * 4)
        self.assertEqual(metrics["utilization"], [0.25] * 4 + [0] * 4)
        self.assertEqual(metrics["layers"][0]["accepted"], [32, 32] + [0] * 6)
        self.assertEqual(metrics["layers"][1]["accepted"], [0, 0, 32, 32] + [0] * 4)
        p = np.exp([2, 2, 0, 0, 0, 0, 0, 0])
        p /= p.sum()
        self.assertAlmostEqual(
            metrics["entropy"], float(-np.sum(p * np.log(p))), places=5
        )
        self.assertAlmostEqual(metrics["top_k_mass"], p[:2].sum(), places=5)

    def test_evaluation_checks_through_the_last_target_only(self):
        kwargs = dict(data_dir=self.root, num_batches=2, batch_size=8, download=False)
        tokens = np.zeros(130, np.uint16)
        tokens[129] = self.config.vocab_size
        with patch.object(HuggingfaceDataLoader, "_read_shard", return_value=tokens):
            self.assertEqual(evaluate(self.model, **kwargs)["tokens"], 128)
            tokens[128] = self.config.vocab_size
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                evaluate(self.model, **kwargs)
        with patch.object(
            HuggingfaceDataLoader, "_read_shard", return_value=tokens[:128]
        ):
            with self.assertRaisesRegex(ValueError, "wraps"):
                evaluate(self.model, **kwargs)

    def test_invalid_budget_or_missing_shard(self):
        for count in (0, 3):
            with self.subTest(count=count), self.assertRaises(ValueError):
                evaluate(
                    self.model, data_dir=self.root, num_batches=count, download=False
                )
        with self.assertRaises(FileNotFoundError):
            evaluate(self.model, data_dir=self.root / "empty", download=False)
        self.lookup.assert_not_called()

    def test_cli_single_sequence_and_csv(self):
        output = self.root / "eval.csv"
        argv = [
            "eval.py",
            "--checkpoint",
            "run",
            "--num-batches",
            "1",
            "--batch-size",
            "1",
            "--no-download",
            "--data-dir",
            str(self.root),
            "--output",
            str(output),
        ]
        with patch(
            "eval.load_model_with_step", return_value=(self.model, 17)
        ) as load, patch("sys.argv", argv), patch(
            "sys.stdout", new_callable=io.StringIO
        ) as stdout:
            main()
            self.assertIn("Perplexity", stdout.getvalue())
            original = output.read_bytes()
            with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(
                SystemExit
            ):
                main()
            self.assertEqual(output.read_bytes(), original)
            load.assert_called_once_with(Path("run"), step=None)
        with output.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["layer"] for r in rows], ["all", "0", "1"])
        self.assertTrue(all(r["step"] == "17" and r["tokens"] == "8" for r in rows))
        self.assertEqual(rows[0]["utilization_0"], "0.25")
        self.assertEqual(rows[1]["requested_1"], "8")
        self.assertEqual(rows[2]["accepted_2"], "2")
        self.assertEqual(rows[1]["cross_entropy"], "")
        self.assertAlmostEqual(
            float(rows[0]["perplexity"]), math.exp(float(rows[0]["cross_entropy"]))
        )
