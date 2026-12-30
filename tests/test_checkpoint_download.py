import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from checkpoint_download import remote_checkpoint
from tests.fixtures import checkpoint_hub


class CheckpointDownloadTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.contents = {
            f"checkpoints/{run}/{step}/{name}": f"{step} {name}".encode()
            for run, step in (("run", 0), ("run", 9), ("run", 10), ("other", 20))
            for name in (
                "_CHECKPOINT_METADATA",
                "default/_METADATA",
                "default/manifest.ocdbt",
                "default/d/aaa",
            )
        }
        self.contents["checkpoints/run/11/_CHECKPOINT_METADATA"] = b"partial"
        self.contents["checkpoints/run/12.orbax-checkpoint-tmp/default/d/b"] = b"tmp"
        self.api = Mock()
        self.enterContext(checkpoint_hub(self.api, self.contents))

    def recover(self, step=None, run="run"):
        return remote_checkpoint("owner/model", run, step, staging_dir=self.root)

    def test_latest_complete_numeric_step_from_one_revision(self):
        with self.recover() as (directory, step):
            self.assertEqual(step, 10)
            self.assertEqual(list(directory.iterdir()), [directory / "10"])
        self.assertFalse(directory.exists())
        self.api.list_repo_tree.assert_called_once_with(
            "owner/model",
            path_in_repo="checkpoints/run",
            recursive=True,
            revision="a" * 40,
        )
        calls = self.api.hf_hub_download.call_args_list
        self.assertEqual(len(calls), 4)
        for call in calls:
            self.assertEqual(call.kwargs["revision"], "a" * 40)
            self.assertTrue(call.kwargs["filename"].startswith("checkpoints/run/10/"))

    def test_exact_step_including_zero_never_falls_back(self):
        with self.recover(0) as (directory, step):
            self.assertEqual(step, 0)
            self.assertTrue((directory / "0").is_dir())
        self.api.hf_hub_download.reset_mock()
        for missing in (11, 99):
            with self.subTest(step=missing), self.assertRaises(FileNotFoundError):
                with self.recover(missing):
                    self.fail("An unavailable step must not resume another checkpoint")
        self.api.hf_hub_download.assert_not_called()

    def test_failed_download_cleans_staging_and_preserves_existing_run(self):
        previous = self.root / "run" / "10"
        previous.mkdir(parents=True)
        marker = previous / "_CHECKPOINT_METADATA"
        marker.write_bytes(b"previous")
        download = self.api.hf_hub_download.side_effect

        def interrupt(**kwargs):
            if kwargs["filename"].endswith("manifest.ocdbt"):
                raise ConnectionError("interrupted")
            return download(**kwargs)

        self.api.hf_hub_download.side_effect = interrupt
        with self.assertRaises(ConnectionError), self.recover():
            self.fail("A partial download must never be exposed to Orbax")
        self.assertEqual(list(self.root.iterdir()), [self.root / "run"])
        self.assertEqual(marker.read_bytes(), b"previous")

    def test_truncated_or_corrupt_files_fail_before_restore(self):
        for name in ("_CHECKPOINT_METADATA", "default/d/aaa"):
            path = f"checkpoints/run/10/{name}"
            original = self.contents[path]
            for data, expected in (
                (original[:-1], "size"),
                (b"X" + original[1:], "checksum"),
            ):
                self.contents[path] = data
                with self.subTest(name=name, reason=expected), self.assertRaisesRegex(
                    ValueError, expected
                ), self.recover():
                    self.fail("Corrupt checkpoint reached restore")
                self.assertEqual(list(self.root.iterdir()), [])
            self.contents[path] = original

    def test_unsafe_paths_or_insufficient_space_prevent_download(self):
        for run in ("", ".", "..", "../other", "/abs", "a/b"):
            with self.subTest(run=run), self.assertRaises(ValueError), self.recover(
                run=run
            ):
                self.fail("Invalid run")
        self.api.model_info.assert_not_called()
        with patch("checkpoint_download.shutil.disk_usage", return_value=Mock(free=0)):
            with self.assertRaises(OSError), self.recover():
                self.fail("Insufficient space")
        self.api.list_repo_tree.return_value[-1].path = "checkpoints/run/10/../outside"
        with self.assertRaises(ValueError), self.recover():
            self.fail("Unsafe file name")
        self.api.hf_hub_download.assert_not_called()
