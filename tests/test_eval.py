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
from utils import create_sharded_model, run_validation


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
        data = np.random.default_rng(7).integers(
            0, 32, 2 * (8 * 8 + 1), dtype=np.uint16
        )
        header = np.zeros(BIN_HEADER_SIZE, np.int32)
        header[:3] = BIN_MAGIC_NUMBER, 1, len(data)
        with self.shard.open("xb") as f:
            header.tofile(f)
            data.tofile(f)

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
