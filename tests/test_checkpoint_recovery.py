import io
import json
import os
import runpy
import sys
import tempfile
import tomllib
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import jax

import checkpoint_recovery
from config import Config
from tests.fixtures import checkpoint_hub, download_shard

ROOT = Path(checkpoint_recovery.__file__).parent


class CheckpointRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(chdir(self.work))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.output = self.work / "artifacts"
        self.report = self.output / "checkpoint_recovery.json"
        self.contents = {}
        self.uploads = []
        self.runs = []

    def upload(self, *, folder_path, path_in_repo, allow_patterns, **kwargs):
        self.uploads.append(path_in_repo)
        for name in allow_patterns:
            self.contents[f"{path_in_repo}/{name}"] = (folder_path / name).read_bytes()

    def train(self, command, *, check):
        # Run the real training loop and Orbax writer with small, offline inputs.
        self.assertTrue(check)
        api = Mock()
        api.upload_folder.side_effect = self.upload
        config = Mock(
            default_remat_experts=True,
            side_effect=lambda **kwargs: Config(
                n_embed=16,
                n_glu_hidden=16,
                n_layer=2,
                n_head=2,
                n_kv_head=1,
                vocab_size=32,
                block_size=8,
                sdpa_implementation="xla",
                **kwargs,
            ),
        )
        with (
            checkpoint_hub(api, self.contents),
            patch.dict(
                "sys.modules", {"matplotlib": Mock(), "huggingface_hub.utils": Mock()}
            ),
            patch("sys.argv", command[2:]),
            patch("signal.signal"),
            patch("config.Config", config),
            patch("jax.print_environment_info"),
            patch("logging_config.setup_logging"),
            patch(
                "utils.generate_readable_code", return_value=f"trial_{len(self.runs)}"
            ),
            patch("utils.plot_lr_schedule"),
            jax.default_matmul_precision("BF16_BF16_F32"),
            patch("jax.config.update"),
        ):
            sys.modules["huggingface_hub"].hf_hub_download.side_effect = download_shard
            result = runpy.run_path(command[2])
            self.runs.append(result["trconf"])
            self.assertEqual(
                api.hf_hub_download.called, result["args"].resume_hf is not None
            )

    def test_rex_workload_recovers_uploaded_checkpoint_and_continues(self):
        spec = tomllib.loads((ROOT / "remote.toml").read_text())
        recovery = spec["profiles"]["recovery"]
        self.assertEqual(recovery["resources"], spec["profiles"]["train"]["resources"])
        self.assertEqual(
            recovery["artifacts"]["include"], ["artifacts/" + self.report.name]
        )
        command = recovery["run"]["command"]
        self.assertEqual(command[:3], ["@python", "-u", "checkpoint_recovery.py"])
        args = [str(self.output) if x == "@artifacts" else x for x in command[2:]]
        with (
            patch.dict(os.environ, TINY_MOE_HF_REPO="owner/model", REX_RUN_ID="test"),
            patch("sys.argv", args),
            patch("signal.signal"),
            patch.object(checkpoint_recovery, "subprocess", Mock(run=self.train)),
        ):
            checkpoint_recovery.main()
        report = json.loads(self.report.read_text())
        self.assertEqual((report["run_id"], report["status"]), ("test", "passed"))
        first, second = report["fresh"], report["resumed"]
        self.assertEqual((first["initial_step"], first["final_step"]), (0, 2))
        self.assertEqual((second["initial_step"], second["final_step"]), (2, 3))
        self.assertEqual(first["final_cursors"], second["initial_cursors"])
        self.assertEqual(second["resume_hf"], first["run_name"])
        self.assertEqual(
            self.uploads,
            [
                f"checkpoints/{first['run_name']}/2",
                f"checkpoints/{second['run_name']}/3",
            ],
        )
        self.assertEqual([c.checkpoint_interval for c in self.runs], [2, 10000])
        for trainer in self.runs:
            self.assertEqual(
                trainer.max_steps, 100_000_000_000 // trainer.num_tokens_per_batch
            )
            self.assertEqual(trainer.warmup_steps, trainer.max_steps // 100)

    def test_periodic_and_final_saves_use_global_steps(self):
        common = [
            sys.executable,
            "-u",
            str(ROOT / "train.py"),
            "--hf-repo",
            "owner/model",
            "--batch-per-device=16",
            "--checkpoint-interval",
            "2",
            "--stop-after-steps",
            "3",
        ]
        self.train(common, check=True)
        self.assertEqual([int(x.split("/")[-1]) for x in self.uploads], [2, 3])
        source = self.uploads[-1].split("/")[1]
        self.train([*common, f"--resume-hf={source}"], check=True)
        for trainer in self.runs:
            self.assertEqual(trainer.mB, 16 * jax.device_count())
        self.assertEqual([int(x.split("/")[-1]) for x in self.uploads], [2, 3, 4, 6])

    def test_failed_or_interrupted_worker_cannot_report_success(self):
        with patch.object(checkpoint_recovery, "subprocess") as child:
            child.run.side_effect = RuntimeError("upload failed")
            with self.assertRaisesRegex(RuntimeError, "upload failed"):
                checkpoint_recovery.run_recovery(self.output, "owner/model")
            child.run.assert_called_once()
            self.assertFalse(self.report.exists())
            child.run.reset_mock(side_effect=True)
            with self.assertRaises(InterruptedError):
                checkpoint_recovery.run_recovery(
                    self.work / "stopped",
                    "owner/model",
                    should_stop=lambda: child.run.called,
                )
            child.run.assert_called_once()
            self.assertFalse((self.work / "stopped" / self.report.name).exists())
