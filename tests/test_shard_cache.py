import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from dataloader import HuggingfaceDataLoader, create_training_loaders
from tests.fixtures import download_shard


class TrainingShardCacheTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.hub = Mock()
        self.hub.hf_hub_download.side_effect = download_shard
        self.enterContext(patch.dict("sys.modules", huggingface_hub=self.hub))

    def loader(self, limit, **kwargs):
        # Each batch consumes exactly one 91-token shard.
        return HuggingfaceDataLoader(
            self.root,
            1,
            91,
            1,
            label="train",
            quiet=True,
            num_train_shards=5,
            max_cached_shards=limit,
            **kwargs,
        )

    def cached(self, loader):
        return sorted(
            int(p.stem.rsplit("_", 1)[1]) for p in loader._cache.directory.glob("*.bin")
        )

    def test_invalid_limits_and_default_unlimited_downloads(self):
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self.loader(limit)
        self.hub.hf_hub_download.assert_not_called()
        loader = self.loader(None)
        loader()
        loader()
        self.assertEqual(len(list(self.root.glob("*.bin"))), 3)
        self.assertIsNone(loader._cache)

    def test_eviction_reuses_recent_shards_across_restarts(self):
        loader = self.loader(3)
        loader()
        loader()
        self.assertEqual(self.cached(loader), [1, 2, 3])
        # Reopening the first shard makes it the most recently used.
        self.loader(3)
        self.assertEqual(self.hub.hf_hub_download.call_count, 3)
        self.loader(3, start_shard=3)
        self.assertEqual(self.cached(loader), [1, 3, 4])
        self.loader(2, start_shard=2)
        self.assertEqual(self.cached(loader), [3, 4])

    def test_prefetch_keeps_previous_current_and_next_through_wraparound(self):
        loader = self.loader(3)
        with loader.prefetch():
            for current in range(1, 9):
                loader._pending[1].result(timeout=5)
                expected = sorted(
                    {i % 5 + 1 for i in range(max(0, current - 2), current + 1)}
                )
                self.assertEqual(self.cached(loader), expected)
                self.assertEqual(loader.cur_shard, (current - 1) % 5)
                x, y = loader()
                tokens = (np.arange(91) + (current - 1) % 5 + 1) % 32
                np.testing.assert_array_equal(x.ravel(), tokens)
                np.testing.assert_array_equal(
                    y.ravel(), np.r_[tokens[1:], current % 5 + 1]
                )

    def test_single_slot_and_validation_and_existing_shards(self):
        user_file = self.root / "fineweb_train_000001.bin"
        download_shard(
            repo_id="",
            filename=user_file.name,
            repo_type="dataset",
            local_dir=self.root,
        )
        original = user_file.read_bytes()
        train, val = create_training_loaders(
            dirpath=str(self.root), batch_size=1, block_size=91, max_cached_shards=1
        )
        val_file = self.root / val.cursor()["filename"]
        saved = val_file.read_bytes()
        with train.prefetch():
            self.assertIsNone(train._pool)
            train()
            train()
        self.assertEqual(self.cached(train), [3])
        self.assertEqual(user_file.read_bytes(), original)
        self.assertEqual(val_file.read_bytes(), saved)
        self.assertIsNone(val._cache)

    def test_failed_prefetch_keeps_good_shards_and_retries(self):
        loader = self.loader(2)
        loader()
        before = loader.cursor()

        def corrupt(**kwargs):
            path = Path(download_shard(**kwargs))
            path.write_bytes(b"bad")

        self.hub.hf_hub_download.side_effect = corrupt
        with loader.prefetch(), self.assertRaisesRegex(ValueError, "Invalid shard"):
            loader()
        self.assertEqual(loader.cursor(), before)
        self.assertEqual(self.cached(loader), [1, 2])
        self.hub.hf_hub_download.side_effect = download_shard
        np.testing.assert_array_equal(loader()[0].ravel(), (np.arange(91) + 2) % 32)
        self.assertEqual(self.cached(loader), [2, 3])

    def test_untracked_and_replaced_files_are_never_evicted(self):
        loader = self.loader(1)
        directory = loader._cache.directory
        other = directory / "fineweb_train_000005.bin"
        other.write_bytes(b"user data")
        replaced = directory / "fineweb_train_000001.bin"
        replaced.write_bytes(b"replacement")
        loader()
        loader()
        self.assertEqual(replaced.read_bytes(), b"replacement")
        self.assertEqual(other.read_bytes(), b"user data")
        with self.assertRaises(FileExistsError):
            self.loader(1, start_shard=4)

    def test_symlink_is_rejected_before_eviction(self):
        loader = self.loader(1)
        external = self.root / "important"
        external.write_bytes(b"untouched")
        shard = loader._cache.directory / loader.cursor()["filename"]
        shard.unlink()
        shard.symlink_to(external)
        with self.assertRaisesRegex(ValueError, "regular cache file"):
            loader()
        self.assertTrue(shard.is_symlink())
        self.assertEqual(external.read_bytes(), b"untouched")
