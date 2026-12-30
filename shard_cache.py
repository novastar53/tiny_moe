"""Bounded, per-repository cache for training shards downloaded by Tiny MoE."""

import json
import logging
import os
import re
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

logger = logging.getLogger(__name__)
_TRAIN_SHARD = re.compile(r"fineweb_train_[0-9]{6}\.bin")


def _identity(path: Path) -> list[int]:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular cache file: {path}")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


class TrainingShardCache:
    def __init__(self, directory: Path, repo: str, limit: int):
        if type(limit) is not int or limit < 1:
            raise ValueError("max_cached_shards must be a positive integer")
        self.limit = limit
        self.directory = (
            directory.resolve() / f".tiny-moe-shards-{quote(repo, safe='')}"
        )
        self.directory.mkdir(mode=0o700, exist_ok=True)
        if self.directory.is_symlink():
            raise ValueError("The managed shard cache cannot be a symlink")
        self.index = self.directory / "index.json"

    def _entries(self) -> dict[str, list[int]]:
        try:
            _identity(self.index)
        except FileNotFoundError:
            return {}
        entries = json.loads(self.index.read_text())
        if not isinstance(entries, dict):
            raise ValueError("Invalid shard cache index")
        # The index is ordered from least to most recently read. Never adopt
        # untracked files or evict a file replaced outside this cache.
        owned = {}
        for name, identity in entries.items():
            if not _TRAIN_SHARD.fullmatch(name):
                raise ValueError("Invalid training shard name in cache index")
            try:
                if _identity(self.directory / name) == identity:
                    owned[name] = identity
            except FileNotFoundError:
                continue
        return owned

    @contextmanager
    def shard(
        self, name: str, download: Callable[[str, Path], None] | None
    ) -> Iterator[Path]:
        """Publish a download only after the caller has read and validated it."""
        import fcntl

        if not _TRAIN_SHARD.fullmatch(name):
            raise ValueError(f"Invalid training shard name: {name}")
        # Serialize downloads, reads and eviction across workers and processes.
        fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            entries = self._entries()
            path = self.directory / name
            with TemporaryDirectory(dir=self.directory) as tmp:
                staging = Path(tmp)
                incoming = None
                if name in entries:
                    yield path
                    entries[name] = entries.pop(name)
                else:
                    if download is None:
                        raise FileNotFoundError(path)
                    if path.exists() or path.is_symlink():
                        raise FileExistsError(f"Unmanaged file in shard cache: {path}")
                    download(name, staging)
                    incoming = staging / name
                    entries[name] = _identity(incoming)
                    yield incoming

                # Record ownership first. An interruption can leave a missing
                # entry (ignored on reopen), never an untracked published file.
                index = staging / "index.json"
                with index.open("x") as stream:
                    json.dump(entries, stream)
                index.replace(self.index)
                if incoming is not None:
                    os.link(incoming, path)  # Never overwrite an existing file.

                while len(entries) > self.limit:
                    oldest = next(iter(entries))
                    victim = self.directory / oldest
                    if _identity(victim) == entries.pop(oldest):
                        victim.unlink()
                        logger.info("Evicted training shard %s", oldest)
        finally:
            os.close(fd)
