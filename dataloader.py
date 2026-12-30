import logging
import os
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from typing import List

import jax.numpy as jnp
import numpy as np

import tiktoken

from shard_cache import TrainingShardCache

logger = logging.getLogger(__name__)

# Magic number for modded-nanogpt .bin format
BIN_MAGIC_NUMBER = 20240520
BIN_HEADER_SIZE = 256  # 256 int32 values = 1024 bytes


class BaseDataLoader(ABC):
    """
    Abstract base class for data loaders that yield token batches.
    Subclasses must implement _list_shards and _load_shard.
    """

    def __init__(
        self,
        batch_size: int,
        block_size: int,
        device_rank: int,
        label: str | None = None,
        quiet: bool = False,
        start_shard: int = 0,
        start_shard_pos: int = 0,
        cursor: dict | None = None,
    ):
        # Common initialization
        self.B = batch_size
        self.T = block_size
        self.D = device_rank
        self.label = label

        # List and filter shards
        self.shards = self._list_shards(label)
        if cursor is not None:
            if start_shard or start_shard_pos:
                raise ValueError("Conflicting start offset and checkpoint cursor")
            start_shard, start_shard_pos = self._validate_cursor(cursor)
        self.cur_shard = start_shard
        self.shard_pos = start_shard_pos
        self.shard = self._load_shard()
        self.shard_size = len(self.shard)
        if cursor is not None and self.shard_pos >= self.shard_size:
            raise ValueError("Invalid checkpoint offset")

        if not quiet:
            logger.info(
                f"""{self.__class__.__name__} initialized:
------------------------
label:          {label}
shards:         {len(self.shards):,}
shard size:     {self.shard_size:,}
batch size:     {self.B}
block size:     {self.T}
device rank:    {self.D}
start shard:    {start_shard}
start pos:      {start_shard_pos}
------------------------"""
            )

    @cached_property
    def enc(self) -> tiktoken.Encoding:
        # Reading pretokenized shards must also work without a tokenizer cache.
        return tiktoken.get_encoding("gpt2")

    @property
    def eot(self) -> int:
        return self.enc.eot_token

    def _cursor_at(self, index: int, position: int) -> dict:
        return {
            "source": getattr(self, "hf_repo", None),
            "label": self.label,
            "shard": index,
            "filename": self.shards[index],
            "shards": len(self.shards),
            "position": position,
        }

    def cursor(self) -> dict:
        return self._cursor_at(self.cur_shard, self.shard_pos)

    def _validate_cursor(self, cursor: dict) -> tuple[int, int]:
        # Validate before _load_shard can wrap the index or download a file.
        if not isinstance(cursor, dict):
            raise ValueError("Invalid checkpoint cursor")
        index, position = cursor.get("shard"), cursor.get("position")
        if type(index) is not int or not 0 <= index < len(self.shards):
            raise ValueError("Invalid checkpoint shard")
        if type(position) is not int or position < 0:
            raise ValueError("Invalid checkpoint offset")
        expected = self._cursor_at(index, position)
        if type(cursor.get("shards")) is not int or cursor != expected:
            raise ValueError("Checkpoint dataset mismatch")
        return index, position

    def restore_cursor(self, cursor: dict) -> None:
        index, position = self._validate_cursor(cursor)
        saved = self.cur_shard, self.shard, self.shard_size
        try:
            if index != self.cur_shard:
                self.cur_shard = index
                self.shard = self._load_shard()
                self.shard_size = len(self.shard)
            if position >= self.shard_size:
                raise ValueError("Invalid checkpoint offset")
        except Exception:
            self.cur_shard, self.shard, self.shard_size = saved
            raise
        self.shard_pos = position

    def __len__(self):
        return len(self.shards) * self.shard_size

    def __call__(self):
        # preallocate buffer
        buf_size = self.B * self.T * self.D + 1
        buf = np.zeros((buf_size,), dtype=np.uint16)

        if self.shard_pos + buf_size < self.shard_size:
            buf[:] = self.shard[self.shard_pos : self.shard_pos + buf_size]
            self.shard_pos += buf_size
        else:
            # Roll back the entire batch if a later shard fails to load.
            saved = self.cur_shard, self.shard_pos, self.shard, self.shard_size
            try:
                pos = 0
                while pos < buf_size:
                    if not self.shard_size or not 0 <= self.shard_pos <= self.shard_size:
                        raise ValueError("Empty shard or invalid token offset")
                    count = min(self.shard_size - self.shard_pos, buf_size - pos)
                    buf[pos : pos + count] = self.shard[
                        self.shard_pos : self.shard_pos + count
                    ]
                    pos += count
                    self.shard_pos += count
                    if self.shard_pos == self.shard_size:
                        self.cur_shard += 1
                        self.shard = self._load_shard()
                        self.shard_size = len(self.shard)
                        self.shard_pos = 0
            except Exception:
                self.cur_shard, self.shard_pos, self.shard, self.shard_size = saved
                raise

        X = buf[:-1].reshape((self.D, self.B, self.T))
        Y = buf[1:].reshape((self.D, self.B, self.T))
        return X, Y

    @abstractmethod
    def _list_shards(self, label: str | None) -> list[str]:
        """Return list of shard identifiers, filtered by label."""
        pass

    @abstractmethod
    def _load_shard(self) -> np.ndarray:
        """Load and return current shard as a 1D numpy array."""
        pass


class DataLoader(BaseDataLoader):
    def __init__(
        self,
        dirpath: str,
        batch_size: int,
        block_size: int,
        device_rank: int,
        label: str | None = None,
        quiet: bool = False,
        start_shard: int = 0,
        start_shard_pos: int = 0,
    ):
        self.dirpath = os.path.abspath(dirpath)
        super().__init__(
            batch_size,
            block_size,
            device_rank,
            label,
            quiet,
            start_shard=start_shard,
            start_shard_pos=start_shard_pos,
        )

    def _list_shards(self, label):
        if not os.path.exists(self.dirpath):
            raise FileNotFoundError(f"Directory not found: {self.dirpath}")
        shards = os.listdir(self.dirpath)
        logger.info(f"Found {len(shards)} files in {self.dirpath}")
        if label is not None:
            shards = [s for s in shards if label in s]
            logger.info(f"After filtering with label '{label}': {len(shards)} shards")
        return shards

    def _load_shard(self):
        if self.cur_shard >= len(self.shards):
            self.cur_shard = 0
        shard = self.shards[self.cur_shard]
        shard_path = os.path.join(self.dirpath, shard)

        if shard.endswith(".bin"):
            tokens = load_bin_shard(shard_path)
        else:
            tokens = np.load(shard_path)
            if not isinstance(tokens, np.ndarray):
                tokens = tokens["arr_0"]

        self.shard_size = len(tokens)
        return tokens


class CloudDataLoader(BaseDataLoader):
    """
    DataLoader that reads token shards from a Google Cloud Storage bucket.
    """

    def __init__(
        self,
        bucket_name: str,
        bucket_prefix: str,
        batch_size: int,
        block_size: int,
        device_rank: int,
        label: str | None = None,
        quiet: bool = False,
        start_shard: int = 0,
        start_shard_pos: int = 0,
    ):
        from google.cloud import storage

        self.bucket_name = bucket_name
        self.bucket_prefix = bucket_prefix
        self.client = storage.Client()
        self.bucket = self.client.bucket(bucket_name)
        super().__init__(
            batch_size,
            block_size,
            device_rank,
            label,
            quiet,
            start_shard=start_shard,
            start_shard_pos=start_shard_pos,
        )

    def _list_shards(self, label):
        blobs = self.bucket.list_blobs(prefix=self.bucket_prefix)
        return [blob.name for blob in blobs if (label is None or label in blob.name)]

    def _load_shard(self):
        from io import BytesIO

        if self.cur_shard >= len(self.shards):
            self.cur_shard = 0
        shard_name = self.shards[self.cur_shard]
        blob = self.bucket.blob(shard_name)
        data = blob.download_as_bytes()

        if shard_name.endswith(".bin"):
            # Parse modded-nanogpt .bin format from bytes
            header = np.frombuffer(data[: BIN_HEADER_SIZE * 4], dtype=np.int32)
            assert header[0] == BIN_MAGIC_NUMBER, f"Invalid magic number: {header[0]}"
            num_tokens = int(header[2])
            tokens = np.frombuffer(
                data[BIN_HEADER_SIZE * 4 : BIN_HEADER_SIZE * 4 + num_tokens * 2],
                dtype=np.uint16,
            )
        else:
            tokens = np.load(BytesIO(data))
            if not isinstance(tokens, np.ndarray):
                tokens = tokens["arr_0"]

        self.shard_size = len(tokens)
        return tokens


class BlendedCloudDataLoader:
    def __init__(
        self,
        batch_size: int,
        block_size: int,
        bucket_names: List[str],
        bucket_prefixes: List[str],
        proportions: List[float],
        device_rank: int,
        label: str | None = None,
        quiet: bool = False,
        start_shards: List[int] = None,
        start_shard_positions: List[int] = None,
    ):
        self.B = batch_size
        self.T = block_size
        self.D = device_rank
        batch_sizes = self._calc_batch_sizes(batch_size, proportions)
        logger.info(f"Initializing blended dataset with batch sizes: {batch_sizes}")
        self.dataloaders = []
        n = len(bucket_names)
        # Default to zeros if not provided
        if start_shards is None:
            start_shards = [0] * n
        if start_shard_positions is None:
            start_shard_positions = [0] * n
        for i, (bucket_name, bucket_prefix, batch_size) in enumerate(
            zip(bucket_names, bucket_prefixes, batch_sizes)
        ):
            self.dataloaders.append(
                CloudDataLoader(
                    bucket_name,
                    bucket_prefix,
                    batch_size,
                    block_size,
                    device_rank,
                    label,
                    quiet,
                    start_shard=start_shards[i],
                    start_shard_pos=start_shard_positions[i],
                )
            )

    def __call__(self):
        X, Y = [], []
        for dataloader in self.dataloaders:
            _X, _Y = dataloader()
            X.append(_X)
            Y.append(_Y)

        X = np.concatenate(X, axis=1)
        Y = np.concatenate(Y, axis=1)

        assert X.shape == (self.D, self.B, self.T)

        return X, Y

    def _calc_batch_sizes(self, B, ratios):
        ratios = np.array(ratios)
        assert B >= len(ratios)
        batch_proportions = jnp.astype(B * ratios / sum(ratios), jnp.int32)
        if sum(batch_proportions) < B:
            diff = B - sum(batch_proportions)
            while diff > 0:
                min_idx = jnp.argmin(batch_proportions)
                batch_proportions = batch_proportions.at[min_idx].add(1)
                diff -= 1
        assert sum(batch_proportions) == B
        return batch_proportions


def load_bin_shard(filepath: str | Path) -> np.ndarray:
    """
    Load a modded-nanogpt .bin shard file.

    Format: 256 int32 header (1024 bytes) followed by uint16 tokens.
    Header[0] = magic number (20240520), Header[2] = num_tokens.
    """
    filepath = Path(filepath)
    with open(filepath, "rb") as f:
        raw = f.read(BIN_HEADER_SIZE * 4)
        if len(raw) != BIN_HEADER_SIZE * 4:
            raise ValueError(f"Invalid shard header in {filepath}")
        header = np.frombuffer(raw, dtype=np.int32)
        if header[0] != BIN_MAGIC_NUMBER:
            raise ValueError(f"Invalid shard header in {filepath}")
        num_tokens = int(header[2])
        if num_tokens <= 0 or os.fstat(f.fileno()).st_size != f.tell() + 2 * num_tokens:
            raise ValueError(f"Invalid shard length in {filepath}")
        tokens = np.fromfile(f, dtype=np.uint16, count=num_tokens)
        if len(tokens) != num_tokens:
            raise ValueError(f"Incomplete shard read from {filepath}")
    return tokens


class HuggingfaceDataLoader(BaseDataLoader):
    """
    DataLoader for Huggingface hosted datasets
    """

    def __init__(
        self,
        dirpath: str,
        batch_size: int,
        block_size: int,
        device_rank: int,
        label: str | None = None,
        quiet: bool = False,
        start_shard: int = 0,
        start_shard_pos: int = 0,
        hf_repo: str = "kjj0/fineweb100B-gpt2",
        num_train_shards: int | None = None,
        download: bool = True,
        cursor: dict | None = None,
        max_cached_shards: int | None = None,
    ):
        """
        Args:
            dirpath: Local directory for .bin files
            batch_size: Batch size
            block_size: Sequence length
            device_rank: Number of devices for data parallelism
            label: Filter shards by label ('train' or 'val')
            quiet: Suppress logging
            start_shard: Starting shard index
            start_shard_pos: Starting position within shard
            hf_repo: HuggingFace repo ID for downloading
            num_train_shards: Limit number of train shards (None = all 1030)
            download: If True, download missing shards from HuggingFace
            cursor: Resume directly from a saved shard and token offset.
            max_cached_shards: Bound managed training downloads, including prefetch.
        """
        self.dirpath = Path(dirpath)
        self.dirpath.mkdir(parents=True, exist_ok=True)
        self._pool = None
        self._pending = None
        self.hf_repo = hf_repo
        self.num_train_shards = num_train_shards
        self.download = download
        self._cache = (
            TrainingShardCache(self.dirpath, hf_repo, max_cached_shards)
            if max_cached_shards is not None and label != "val"
            else None
        )
        super().__init__(
            batch_size,
            block_size,
            device_rank,
            label,
            quiet,
            start_shard=start_shard,
            start_shard_pos=start_shard_pos,
            cursor=cursor,
        )

    def _list_shards(self, label: str | None) -> list[str]:
        """Generate list of shard filenames based on label."""
        shards = []

        if label is None or label == "val":
            shards.append("fineweb_val_000000.bin")

        if label is None or label == "train":
            max_train = self.num_train_shards if self.num_train_shards else 1030
            for i in range(1, max_train + 1):
                shards.append(f"fineweb_train_{i:06d}.bin")

        logger.info(f"HuggingfaceDataLoader: {len(shards)} shards ({label or 'all'})")
        return shards

    def _download_shard(self, name: str, directory: Path) -> None:
        logger.info(f"Downloading {name} from {self.hf_repo}...")
        try:
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                repo_id=self.hf_repo,
                filename=name,
                repo_type="dataset",
                local_dir=directory,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to download {name}: {e}") from e

    @contextmanager
    def prefetch(self, *, enabled: bool = True):
        """Keep one shard ahead. Only the training thread advances the cursor."""
        if self._pool is not None:
            raise RuntimeError("Shard prefetch is already active")
        if self._cache is not None and self._cache.limit == 1:
            enabled = False
        if not enabled or len(self.shards) < 2:
            yield
            return
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="fineweb") as pool:
            self._pool = pool
            try:
                self._schedule_next()
                yield
            finally:
                if self._pending is not None:
                    self._pending[1].cancel()
                    self._pending = None
                self._pool = None

    def _read_shard(self, name: str) -> np.ndarray:
        local = self.dirpath / name
        if local.exists():
            return load_bin_shard(local)
        if self._cache is not None and name.startswith("fineweb_train_"):
            download = self._download_shard if self.download else None
            with self._cache.shard(name, download) as path:
                return load_bin_shard(path)
        if self.download:
            self._download_shard(name, self.dirpath)
        return load_bin_shard(local)

    def _schedule_next(self):
        name = self.shards[(self.cur_shard + 1) % len(self.shards)]
        self._pending = (name, self._pool.submit(self._read_shard, name))

    def _load_shard(self) -> np.ndarray:
        self.cur_shard %= len(self.shards)
        name = self.shards[self.cur_shard]
        if self._pool is None:
            tokens = self._read_shard(name)
        else:
            pending, self._pending = self._pending, None
            if pending is not None and pending[0] == name:
                tokens = pending[1].result()
            else:
                # A cursor restore may jump past a speculative read. Serialize
                # the replacement on the same worker to avoid racing downloads.
                if pending is not None:
                    pending[1].cancel()
                tokens = self._pool.submit(self._read_shard, name).result()
            self._schedule_next()
        self.shard_size = len(tokens)
        return tokens


def create_training_loaders(
    train_cursor: dict | None = None,
    val_cursor: dict | None = None,
    *,
    dirpath: str,
    batch_size: int,
    block_size: int,
    download: bool = True,
    max_cached_shards: int | None = None,
) -> tuple[HuggingfaceDataLoader, HuggingfaceDataLoader]:
    """Start both FineWeb streams at their saved cursors or at the beginning."""
    options = dict(
        dirpath=dirpath,
        batch_size=batch_size,
        block_size=block_size,
        device_rank=1,
        download=download,
    )
    return (
        HuggingfaceDataLoader(
            **options,
            label="train",
            cursor=train_cursor,
            max_cached_shards=max_cached_shards,
        ),
        HuggingfaceDataLoader(**options, label="val", quiet=True, cursor=val_cursor),
    )
