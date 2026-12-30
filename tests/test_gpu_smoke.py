import io
import json
import os
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, call, patch

import jax
import numpy as np

import gpu_smoke
from config import Config


class GpuSmokeTests(unittest.TestCase):
    def setUp(self):
        self.output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = Config(
            n_layer=2,
            n_embed=16,
            n_glu_hidden=16,
            block_size=16,
            n_head=2,
            n_kv_head=1,
            vocab_size=64,
            sdpa_implementation="xla",
        )
        self.report = self.output / "gpu_smoke.json"
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(
            patch("sys.argv", ["gpu_smoke.py", "--output-dir", str(self.output)])
        )

    def test_two_training_updates_on_small_model(self):
        mesh = jax.sharding.Mesh(jax.devices(), ["devices"])
        with mesh, jax.default_matmul_precision("BF16_BF16_F32"):
            results = gpu_smoke._run_steps(self.config, mesh)["steps"]
            self.assertEqual([row["step"] for row in results], [1, 2])
            self.assertTrue(all(row["cross_entropy"] > 0 for row in results))
            self.assertTrue(all(0 <= row["overflow"] <= 1 for row in results))
            for loss, error in [
                (float("nan"), FloatingPointError),
                (1.0, RuntimeError),
            ]:
                fake_step = (loss, 1.0, 1.0, 1.0, {"overflow": jax.numpy.zeros(2)})
                with self.subTest(loss=loss), patch(
                    "gpu_smoke.step_fn", return_value=fake_step
                ), self.assertRaises(error):
                    gpu_smoke._run_steps(self.config, mesh)

    def test_optimizer_schedule_uses_global_batch_and_preserves_short_smoke(self):
        config = Config()
        for devices, batch, timed, warmup in (
            (1, 8, 10, 30_517),
            (2, 8, 10, 15_258),
            (2, 4, 1, 30_517),
            (1, 1, 0, 100),
        ):
            mesh = Mock(size=devices)
            with self.subTest(devices=devices, batch=batch, timed=timed), patch(
                "gpu_smoke.create_training_state", side_effect=StopIteration
            ) as create:
                # Inspect the full-size recipe before any model allocation.
                with self.assertRaises(StopIteration):
                    gpu_smoke._run_steps(
                        config, mesh, batch_per_device=batch, timed_steps=timed
                    )
                create.assert_called_once_with(
                    config,
                    mesh,
                    seed=1337,
                    max_lr=8e-3,
                    warmup_steps=warmup,
                    max_grad_norm=1.0,
                    adam_b1=0.9,
                    adam_b2=0.95,
                    weight_decay=0.1,
                )

    def test_benchmark_uses_identical_batches_and_excludes_warmup(self):
        mesh = jax.sharding.Mesh(jax.devices(), ["devices"])
        losses = []
        with mesh, jax.default_matmul_precision("BF16_BF16_F32"):
            for remat in (True, False):
                # Two slow warmups, then 0.25s and 0.75s steps.
                with patch(
                    "gpu_smoke.perf_counter",
                    side_effect=[0, 9, 10, 15, 16, 16.25, 17, 17.75],
                ), patch("gpu_smoke.step_fn", wraps=gpu_smoke.step_fn) as step:
                    result = gpu_smoke._run_steps(
                        self.config,
                        mesh,
                        remat=remat,
                        batch_per_device=2,
                        timed_steps=2,
                    )
                self.assertEqual(
                    [c.kwargs["return_routing"] for c in step.call_args_list],
                    [False] * 4,
                )
                self.assertTrue(all("overflow" not in row for row in result["steps"]))
                summary = result["benchmark"]
                self.assertEqual(
                    summary["optimizer"]["warmup_steps"],
                    100_000_000_000 // (2 * mesh.size * self.config.block_size) // 100,
                )
                self.assertEqual(summary["timed_steps"], 2)
                self.assertEqual(summary["mean_step_ms"], 500)
                self.assertEqual(summary["tokens_per_second"], 2 * mesh.size * 2 * 16)
                self.assertEqual(len(summary["peak_bytes_in_use"]), mesh.size)
                losses.append([row["loss"] for row in result["steps"]])
        np.testing.assert_allclose(*losses, rtol=1e-5)

    def test_peak_memory_is_per_device_and_missing_stats_are_unknown(self):
        mesh = Mock(size=2)
        first, second = Mock(), Mock()
        first.memory_stats.return_value = {
            "peak_bytes_in_use": 1234,
            "bytes_in_use": 42,
        }
        second.memory_stats.return_value = None
        mesh.devices.flat = [first, second]
        summary = gpu_smoke._summary([{"seconds": 1.0}] * 3, 16, mesh)
        self.assertEqual(summary["peak_bytes_in_use"], [1234, None])

    def test_benchmark_profile_runs_separate_workers_and_propagates_failure(self):
        spec = tomllib.loads(
            Path(gpu_smoke.__file__).with_name("remote.toml").read_text()
        )
        profile = spec["profiles"]["benchmark"]
        command = profile["run"]["command"]
        argv = [str(self.output) if arg == "@artifacts" else arg for arg in command[2:]]
        with patch("sys.argv", argv), patch(
            "gpu_smoke.multiprocessing.get_context"
        ) as context:
            first, second = Mock(exitcode=0), Mock(exitcode=1)
            process = context.return_value.Process
            process.side_effect = [first, second]
            with self.assertRaisesRegex(SystemExit, "remat_experts=False"):
                gpu_smoke.main()
            context.assert_called_once_with("spawn")
            self.assertEqual(first.method_calls, [call.start(), call.join()])
            self.assertEqual(second.method_calls, [call.start(), call.join()])
            for item, enabled, filename in zip(
                process.call_args_list,
                (True, False),
                profile["artifacts"]["include"],
                strict=True,
            ):
                output, args, remat = item.kwargs["args"]
                self.assertEqual(output, self.output / Path(filename).name)
                self.assertEqual(remat, enabled)
                self.assertEqual(args.layers, Config.n_layer)
                self.assertEqual(args.batch_per_device, 8)
                self.assertEqual(args.benchmark_steps, 10)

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
            run.return_value = {"steps": [{"step": 1}, {"step": 2}]}
            gpu_smoke.main()
            self.assertEqual(run.call_args.args[0], Config(n_layer=2))
            original = self.report.read_bytes()
            report = json.loads(original)
            self.assertEqual(report["run_id"], "smoke-001")
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["attention"], "flash_attn_jax")
            self.assertEqual(report["steps"], run.return_value["steps"])
            self.assertTrue(report["remat_experts"])
            self.assertTrue(run.call_args.kwargs["remat"])
            self.assertNotIn("benchmark", report)
            with self.assertRaises(SystemExit):
                gpu_smoke.main()
            self.assertEqual(self.report.read_bytes(), original)
