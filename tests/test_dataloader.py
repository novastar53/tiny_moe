from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from dataloader import BIN_HEADER_SIZE, BIN_MAGIC_NUMBER, HuggingfaceDataLoader
from tests.fixtures import Tokens


class CursorTests(unittest.TestCase):
    def test_replay_across_shard_wraparound(self):
        source = Tokens("train")
        source()
        self.assertEqual(source.cur_shard, 1)
        replay = Tokens("train")
        replay.restore_cursor(source.cursor())
        for _ in range(4):
            np.testing.assert_array_equal(replay(), source())
            self.assertEqual(replay.cursor(), source.cursor())

    def test_reject_wrong_dataset_and_invalid_offsets(self):
        loader = Tokens("train")
        cursor = loader.cursor()
        for field, value in (
            ("source", "different-repo"),
            ("label", "val"),
            ("filename", "other.bin"),
            ("shards", 3),
            ("shard", -1),
            ("shard", len(loader.shards)),
            ("position", -1),
            ("position", loader.shard_size),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    loader.restore_cursor(cursor | {field: value})
                self.assertEqual(loader.cursor(), cursor)


class PrefetchTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("dataloader.tiktoken.get_encoding"))
        for i, size in enumerate((11, 17, 13), 1):
            self.write_shard(i, size)

    def write_shard(self, number, size, missing=0):
        path = self.directory / f"fineweb_train_{number:06d}.bin"
        header = np.zeros(BIN_HEADER_SIZE, np.int32)
        header[:3] = [BIN_MAGIC_NUMBER, 1, size]
        with path.open("wb") as f:
            header.tofile(f)
            (np.arange(size - missing, dtype=np.uint16) + 100 * number).tofile(f)

    def loader(self, length=6, *, cursor=None):
        return HuggingfaceDataLoader(
            self.directory,
            1,
            length,
            1,
            label="train",
            download=False,
            num_train_shards=3,
            quiet=True,
            cursor=cursor,
        )

    def test_resume_at_offset_with_prefetch_and_wraparound(self):
        original = self.loader()
        original()
        original()
        cursor = original.cursor()
        self.assertEqual((cursor["shard"], cursor["position"]), (1, 3))
        resumed = self.loader(cursor=cursor)
        with resumed.prefetch():
            for _ in range(8):
                np.testing.assert_array_equal(original(), resumed())
                self.assertEqual(original.cursor(), resumed.cursor())

    def test_invalid_cursor_rejected_before_shard_read(self):
        cursor = self.loader().cursor()
        with patch.object(HuggingfaceDataLoader, "_read_shard") as read:
            for invalid in (
                {},
                cursor | {"source": "another-repo"},
                cursor | {"label": "val"},
                cursor | {"filename": "fineweb_train_000002.bin"},
                cursor | {"shards": 2},
                cursor | {"shard": -1},
                cursor | {"shard": 3},
                cursor | {"shard": False},
                cursor | {"position": -1},
                cursor | {"position": 0.5},
            ):
                with self.subTest(cursor=invalid), self.assertRaises(ValueError):
                    self.loader(cursor=invalid)
            read.assert_not_called()

    def test_offset_at_end_of_saved_shard_is_invalid(self):
        loader = self.loader()
        loader()
        loader()
        cursor = loader.cursor() | {"position": loader.shard_size}
        with self.assertRaisesRegex(ValueError, "Invalid checkpoint offset"):
            self.loader(cursor=cursor)

    def test_prefetch_runs_ahead_without_advancing_cursor(self):
        loader = self.loader()
        before = loader.cursor()
        started = threading.Event()
        completed = threading.Event()
        read = loader._read_shard

        def delayed(name):
            started.set()
            if not completed.wait(timeout=5):
                raise TimeoutError("Training thread did not release the read")
            return read(name)

        with patch.object(loader, "_read_shard", delayed), loader.prefetch():
            try:
                self.assertTrue(started.wait(timeout=5))
                self.assertEqual(loader.cursor(), before)
                np.testing.assert_array_equal(loader()[0].ravel(), np.arange(100, 106))
            finally:
                completed.set()
        self.assertIsNone(loader._pending)
        self.assertIsNone(loader._pool)

    def test_wraparound_and_restore_match_synchronous_loading(self):
        for length in (6, 10, 47):
            with self.subTest(length=length):
                sync = self.loader(length)
                ahead = self.loader(length)
                with sync.prefetch(enabled=False), ahead.prefetch():
                    for _ in range(7):
                        np.testing.assert_array_equal(ahead(), sync())
                        self.assertEqual(ahead.cursor(), sync.cursor())
                    # Skip the speculative shard and resume at a nonzero offset.
                    index = (ahead.cur_shard + 2) % 3
                    cursor = sync.cursor() | {
                        "shard": index,
                        "filename": sync.shards[index],
                        "position": 3,
                    }
                    sync.restore_cursor(cursor)
                    ahead.restore_cursor(cursor)
                    for _ in range(3):
                        np.testing.assert_array_equal(ahead(), sync())
                        self.assertEqual(ahead.cursor(), sync.cursor())

    def test_failed_prefetch_preserves_batch_for_retry(self):
        self.write_shard(3, 13, missing=1)
        loader = self.loader(30)
        before = loader.cursor()
        with loader.prefetch():
            with self.assertRaisesRegex(ValueError, "Invalid shard length"):
                loader()
            self.assertEqual(loader.cursor(), before)
        self.write_shard(3, 13)
        with loader.prefetch():
            np.testing.assert_array_equal(loader(), self.loader(30)())
