"""Run the real rex controller, local worker and verified artifact pull offline."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
# Snapshot the current sources, including edits under test. Never publish the
# developer's working tree, local datasets, credentials or previous runs.
SOURCES = """
    remote.toml uv.lock config.py utils.py dataloader.py shard_cache.py
    hf_auth.py logging_config.py model_sharding.py tiny_moe.py train.py gpu_smoke.py
    modules/__init__.py modules/attn.py modules/glu.py modules/moe.py modules/rope.py
    training_checkpoint.py training_checks.py training_timing.py
    checkpoint_download.py checkpoint_files.py checkpoint_upload.py checkpoint_recovery.py
    tests/__init__.py tests/fixtures.py tests/rex_workload.py
""".split()


@unittest.skipUnless(shutil.which("rex"), "requires the rex CLI")
class LocalRexTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="tiny-moe-rex-", delete=False)
        self.work = Path(temp.name).resolve()
        # A detached worker may still own files after a controller timeout.
        self.active = False
        self.addCleanup(lambda: None if self.active else temp.cleanup())
        self.env = {
            "PATH": os.environ["PATH"],
            "HOME": str(self.work),
            "REX_STATE_DIR": str(self.work / "registry"),
            "HF_HOME": str(self.work / "hub"),
            "MPLBACKEND": "Agg",
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        self.repo = self.work / "source"
        self.assertFalse(
            self.work.is_relative_to(ROOT) or ROOT.is_relative_to(self.work)
        )
        paths = [ROOT / name for name in SOURCES]
        for path in paths:
            self.assertTrue(path.is_file() and path.resolve() == path)
        size = sum(path.stat().st_size for path in paths)
        self.assertLess(size, 2**20)
        self.assertGreater(shutil.disk_usage(self.work).free, 128 * 2**20)
        self.repo.mkdir()
        for path in paths:
            target = self.repo / path.relative_to(ROOT)
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(path.read_bytes())

        def git(*args):
            return subprocess.check_output(
                ["git", *args], cwd=self.repo, env=self.env, text=True
            ).strip()

        git("init", "-q")
        git("add", "--", *SOURCES)
        git(
            "-c",
            "user.name=rex-test",
            "-c",
            "user.email=rex@example.invalid",
            "commit",
            "-qm",
            "Local test fixture",
        )
        self.commit = git("rev-parse", "HEAD")

    def rex(self, *args):
        proc = subprocess.run(
            ["rex", *args, "--json"],
            cwd=self.work,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        return json.loads(proc.stdout)

    def exercise(self, mode: str, artifact: str) -> dict:
        run_id = f"local-{mode}"
        # Reuse the test interpreter instead of downloading packages into each run.
        base = ["--host", "local", "--config", str(self.repo / "remote.toml")]
        if mode == "recovery":
            base.extend(["--profile", "recovery"])
            # Simulate a Pod where the noninteractive SSH session skips .bashrc.
            (self.work / "rp_environment").write_text(
                'export RUNPOD_HF_TOKEN="hf_rex_fixture"\n'
            )
        options = {
            "project.repository": self.repo.as_uri(),
            "remote.root": str(self.work / "worker"),
            "environment.setup": [],
            "resources.gpu_count": 0,
            "resources.requires_cuda": False,
            "resources.require_idle_gpus": False,
            "resources.min_vram_gib": 0,
            "resources.min_ram_gib": 0,
            "resources.min_disk_gib": 0,
            "resources.checks": [
                [
                    sys.executable,
                    "-c",
                    "import jax; assert jax.default_backend() == 'cpu'",
                ]
            ],
            "run.env.JAX_PLATFORMS": "cpu",
            "run.env.HF_HUB_OFFLINE": "1",
            "run.command": [sys.executable, "-u", "-m", "tests.rex_workload", mode],
        }
        if mode == "smoke":
            options["artifacts.include"] = ["artifacts/cpu_smoke.json"]
        for key, value in options.items():
            base.extend(["--set", f"{key}={json.dumps(value)}"])
        launch = [*base, "--ref", self.commit, "--run-id", run_id]
        self.assertTrue(self.rex("match", *base)["hardware"]["passed"])
        plan = self.rex("start", *launch, "--dry-run")
        self.assertEqual(plan["request"]["commit"], self.commit)
        self.assertEqual(plan["target"]["host"], "local")
        manifest = self.rex("setup", *launch)
        self.assertEqual(manifest["resolved_commit"], self.commit)
        self.assertEqual(manifest["backend"], "local")
        self.assertTrue(self.rex("preflight", "--run-id", run_id)["passed"])
        self.active = True
        self.rex("start", *launch)
        stream = subprocess.run(
            ["rex", "stream", run_id],
            cwd=self.work,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=240,
        )
        status = self.rex("status", run_id)
        self.active = status["state"] not in {"completed", "failed", "interrupted"}
        self.assertEqual(
            (stream.returncode, status["state"], status["exit_status"]),
            (0, "completed", 0),
            stream.stderr[-3000:],
        )
        if mode == "recovery":
            self.assertNotIn("hf_rex_fixture", stream.stdout + stream.stderr)
            self.assertIn("Learning Rate Schedule Statistics", stream.stdout)
            self.assertIn("model arrays against uninterrupted training", stream.stdout)
            self.assertIn(
                "optimizer arrays against uninterrupted training", stream.stdout
            )
        key = f"artifacts/{artifact}"
        files = self.rex("inspect", run_id)["manifest"]["artifact_files"]
        self.assertEqual(list(files), [key])
        self.assertLess(files[key]["bytes"], 64 * 1024)
        dest = self.work / "results"
        result = self.rex("pull", run_id, "--destination", str(dest))
        snapshot = result["snapshot"]
        self.assertEqual(snapshot["run_id"], run_id)
        self.assertEqual(snapshot["state"], "completed")
        self.assertIs(snapshot["final"], True)
        self.assertRegex(snapshot["snapshot"], r"^[0-9a-f]{20}$")
        directory = Path(result["directory"])
        self.assertEqual(
            directory.resolve(strict=True), dest / run_id / snapshot["snapshot"]
        )
        for name in snapshot["files"]:
            path = directory / name
            self.assertTrue(path.is_relative_to(directory) and path.resolve() == path)
            self.assertTrue(path.is_file())
            self.assertLess(path.stat().st_size, 2**20)
            self.assertNotIn(b"hf_rex_fixture", path.read_bytes(), name)
        report = directory / key
        self.assertEqual(report.resolve(strict=True), report)
        self.assertEqual(list(report.parent.iterdir()), [report])
        self.assertTrue(report.is_file())
        data = report.read_bytes()
        self.assertEqual(snapshot["files"][key], files[key])
        self.assertEqual(len(data), files[key]["bytes"])
        self.assertEqual(hashlib.sha256(data).hexdigest(), files[key]["sha256"])
        parsed = json.loads(data)
        self.assertEqual((parsed["run_id"], parsed["status"]), (run_id, "passed"))
        return parsed

    def test_cpu_smoke(self):
        report = self.exercise("smoke", "cpu_smoke.json")
        self.assertEqual(report["backend"], "cpu")
        self.assertEqual([row["step"] for row in report["steps"]], [1, 2])

    def test_offline_checkpoint_recovery(self):
        report = self.exercise("recovery", "checkpoint_recovery.json")
        fresh, resumed = report["fresh"], report["resumed"]
        self.assertEqual((fresh["initial_step"], fresh["checkpoint_step"]), (0, 2))
        self.assertEqual((resumed["initial_step"], resumed["checkpoint_step"]), (2, 3))
        self.assertEqual(fresh["final_cursors"], resumed["initial_cursors"])
        self.assertEqual(fresh["run_name"], resumed["resume_hf"])
        self.assertNotEqual(fresh["run_name"], resumed["run_name"])
