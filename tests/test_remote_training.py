import io
import runpy
import subprocess
import tempfile
import tomllib
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import utils
from config import TrainerConfig

ROOT = Path(__file__).resolve().parents[1]


class RemoteTrainingTests(unittest.TestCase):
    def setUp(self):
        config = tomllib.loads((ROOT / "remote.toml").read_text())
        self.profile = config["profiles"]["train"]
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.artifacts = self.work / "run artifacts"
        # Capture the exact argument boundaries passed to the worker interpreter.
        python = self.work / "bin" / "python"
        python.parent.mkdir()
        python.write_text("#!/bin/bash\nprintf '%s\\0' \"$@\"\n")
        python.chmod(0o700)

    def launch(self, **overrides):
        return subprocess.run(
            ["bash", "-o", "pipefail", "-c", self.profile["run"]["shell"]],
            cwd=self.work,
            env={
                "UV_PROJECT_ENVIRONMENT": str(self.work),
                "REX_ARTIFACTS": str(self.artifacts),
                **self.profile["run"]["env"],
                **overrides,
            },
            capture_output=True,
            text=True,
            timeout=10,
        )

    def train(self, expected_batch=16, **overrides):
        process = self.launch(TINY_MOE_HF_REPO="owner/model", **overrides)
        self.assertEqual(process.returncode, 0, process.stderr)
        args = process.stdout.removesuffix("\0").split("\0")
        self.assertEqual(args[:2], ["-u", "train.py"])
        # Exercise train.py through loader selection without allocating the model.
        with (
            chdir(self.work),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
            patch("sys.argv", args[1:]),
            patch.dict(
                "sys.modules",
                {
                    "matplotlib": Mock(),
                    "huggingface_hub": Mock(get_token=Mock(return_value="offline")),
                    "huggingface_hub.utils": Mock(),
                },
            ),
            patch("jax.print_environment_info"),
            patch("jax.config.update"),
            patch("logging_config.setup_logging") as logging,
            patch.object(utils, "generate_readable_code", return_value="test"),
            patch.object(utils, "plot_lr_schedule") as plot,
            patch.object(
                utils, "create_training_state", return_value=(None, None, 0)
            ) as state,
            patch(
                "dataloader.create_training_loaders", side_effect=StopIteration
            ) as loaders,
            patch(
                "checkpoint_download.remote_checkpoint", side_effect=StopIteration
            ) as remote,
        ):
            with self.assertRaises(StopIteration):
                runpy.run_path(str(ROOT / "train.py"))
            self.assertEqual(logging.call_args.args[0], self.artifacts)
            self.assertIn("--hf-repo=owner/model", args)
            config, mesh = state.call_args.args
            trainer = TrainerConfig(mB=expected_batch * mesh.size, T=config.block_size)
            schedule = plot.call_args.kwargs
            self.assertEqual(
                schedule["max_steps"] * schedule["warmup_ratio"], trainer.warmup_steps
            )
            state.assert_called_once_with(
                config,
                mesh,
                seed=1337,
                abstract=remote.called,
                **trainer.optimizer_options(),
            )
            if loaders.called:
                self.assertEqual(loaders.call_args.kwargs["batch_size"], trainer.mB)
            return loaders, remote

    def test_production_memory_limit(self):
        self.assertEqual(self.profile["run"]["env"]["XLA_CLIENT_MEM_FRACTION"], "0.95")

    def test_batch_override_for_older_checkpoints(self):
        self.train(
            expected_batch=8, TINY_MOE_BATCH_PER_DEVICE="8", TINY_MOE_RESUME_HF="old"
        )

    def test_invalid_batch_per_device(self):
        for value in ("", "0", "-1", "1.5"):
            with self.subTest(value=value), self.assertRaises(SystemExit) as error:
                self.train(TINY_MOE_BATCH_PER_DEVICE=value)
            self.assertEqual(error.exception.code, 2)

    def test_fresh_training_uses_bounded_cache_and_uploads(self):
        loaders, remote = self.train()
        remote.assert_not_called()
        loaders.assert_called_once()
        self.assertEqual(loaders.call_args.kwargs["max_cached_shards"], 3)

    def test_resume_latest_or_exact_step(self):
        for step in (None, 0, 10000):
            with self.subTest(step=step):
                env = {"TINY_MOE_RESUME_HF": "run_previous"}
                if step is not None:
                    env["TINY_MOE_RESUME_STEP"] = str(step)
                loaders, remote = self.train(**env)
                loaders.assert_not_called()
                remote.assert_called_once_with(
                    "owner/model",
                    "run_previous",
                    step,
                    staging_dir=self.work / "training_runs",
                )

    def test_training_limits_are_optional_and_passed_as_separate_values(self):
        launch = self.launch(TINY_MOE_HF_REPO="owner/model")
        self.assertNotIn("--stop-after-steps", launch.stdout)
        self.assertNotIn("--checkpoint-interval", launch.stdout)
        limited = self.launch(
            TINY_MOE_HF_REPO="owner/model",
            TINY_MOE_STOP_AFTER_STEPS="10",
            TINY_MOE_CHECKPOINT_INTERVAL="5",
        )
        args = limited.stdout.split("\0")
        self.assertIn("--stop-after-steps=10", args)
        self.assertIn("--checkpoint-interval=5", args)
        for key in ("TINY_MOE_STOP_AFTER_STEPS", "TINY_MOE_CHECKPOINT_INTERVAL"):
            for value in ("", "0", "-1", "1.5"):
                with self.subTest(key=key, value=value), self.assertRaises(
                    SystemExit
                ) as error:
                    self.train(**{key: value})
                self.assertEqual(error.exception.code, 2)

    def test_repo_is_required_before_launch(self):
        for env in ({}, {"TINY_MOE_HF_REPO": ""}):
            with self.subTest(env=env):
                process = self.launch(**env)
                self.assertNotEqual(process.returncode, 0)
                self.assertIn("TINY_MOE_HF_REPO", process.stderr)
                self.assertEqual(process.stdout, "")

    def test_invalid_resume_never_falls_back_to_fresh_training(self):
        for env in (
            {"TINY_MOE_RESUME_HF": ""},
            {"TINY_MOE_RESUME_HF": "../run"},
            {"TINY_MOE_RESUME_HF": "run --no-prefetch"},
            {"TINY_MOE_RESUME_STEP": "1"},
            {"TINY_MOE_RESUME_HF": "run", "TINY_MOE_RESUME_STEP": "-1"},
            {"TINY_MOE_RESUME_HF": "run", "TINY_MOE_RESUME_STEP": ""},
        ):
            with self.subTest(env=env), self.assertRaises(SystemExit) as error:
                self.train(**env)
            self.assertEqual(error.exception.code, 2)

    def test_pull_only_includes_metrics_plot_and_summary(self):
        self.assertCountEqual(
            self.profile["artifacts"]["include"],
            [
                "artifacts/*_train.csv",
                "artifacts/*_val.csv",
                "artifacts/*_routing.csv",
                "artifacts/*_timing.csv",
                "artifacts/*_train.png",
                "artifacts/*_summary.json",
            ],
        )
