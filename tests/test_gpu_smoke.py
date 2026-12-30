import io
import json
import os
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import jax

import gpu_smoke
from config import Config


class GpuSmokeTests(unittest.TestCase):
    def setUp(self):
        self.output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.report = self.output / "gpu_smoke.json"
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(
            patch("sys.argv", ["gpu_smoke.py", "--output-dir", str(self.output)])
        )

    def test_two_training_updates_on_small_model(self):
        config = Config(
            n_layer=2,
            n_embed=16,
            n_glu_hidden=16,
            block_size=16,
            n_head=2,
            n_kv_head=1,
            vocab_size=64,
            sdpa_implementation="xla",
        )
        mesh = jax.sharding.Mesh(jax.devices(), ["devices"])
        with mesh, jax.default_matmul_precision("BF16_BF16_F32"):
            results = gpu_smoke._run_steps(config, mesh)
            self.assertEqual([row["step"] for row in results], [1, 2])
            self.assertTrue(all(row["cross_entropy"] > 0 for row in results))
            for loss, error in [
                (float("nan"), FloatingPointError),
                (1.0, RuntimeError),
            ]:
                fake_step = (loss, 1.0, 1.0, 1.0, {"overflow": jax.numpy.zeros(2)})
                with self.subTest(loss=loss), patch(
                    "gpu_smoke.step_fn", return_value=fake_step
                ), self.assertRaises(error):
                    gpu_smoke._run_steps(config, mesh)

    def test_requires_gpu_and_valid_layer_count(self):
        with patch(
            "gpu_smoke.jax.default_backend", return_value="cpu"
        ), self.assertRaises(SystemExit):
            gpu_smoke.main()
        for layers in [0, Config.n_layer + 1]:
            with patch(
                "sys.argv",
                [
                    "gpu_smoke.py",
                    "--output-dir",
                    str(self.output),
                    "--layers",
                    str(layers),
                ],
            ), self.assertRaises(SystemExit):
                gpu_smoke.main()
        self.assertFalse(self.report.exists())

    def test_rex_command_and_report(self):
        spec = tomllib.loads(
            Path(gpu_smoke.__file__).with_name("remote.toml").read_text()
        )
        self.assertEqual(
            spec["run"]["command"],
            ["@python", "-u", "gpu_smoke.py", "--output-dir", "@artifacts"],
        )
        self.assertEqual(spec["artifacts"]["include"], ["artifacts/gpu_smoke.json"])
        self.assertTrue(spec["resources"]["requires_cuda"])
        self.assertEqual(spec["run"]["env"]["JAX_PLATFORMS"], "cuda")
        with patch.dict(os.environ, REX_RUN_ID="smoke-001"), patch(
            "gpu_smoke.jax.default_backend", return_value="gpu"
        ), patch("gpu_smoke._run_steps") as run:
            run.side_effect = FloatingPointError("failed")
            with self.assertRaises(FloatingPointError):
                gpu_smoke.main()
            self.assertFalse(self.report.exists())
            run.side_effect = None
            run.return_value = [{"step": 1}, {"step": 2}]
            gpu_smoke.main()
            self.assertEqual(run.call_args.args[0], Config(n_layer=2))
            original = self.report.read_bytes()
            report = json.loads(original)
            self.assertEqual(report["run_id"], "smoke-001")
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["attention"], "flash_attn_jax")
            self.assertEqual(report["steps"], run.return_value)
            with self.assertRaises(SystemExit):
                gpu_smoke.main()
            self.assertEqual(self.report.read_bytes(), original)
