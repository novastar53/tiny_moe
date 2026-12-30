"""Shared file layout for Tiny MoE Orbax checkpoint transfers."""

import re
import stat
from pathlib import Path

# Orbax StandardSave's OCDBT layout, including per-process data and metadata.
CHECKPOINT_FILE = re.compile(
    r"_CHECKPOINT_METADATA|default/(?:_METADATA|_sharding|array_metadatas/process_[0-9]+|"
    r"(?:ocdbt\.process_[0-9]+/)?(?:manifest\.ocdbt|d/[0-9a-f]+))"
)
_DIRECTORY = re.compile(
    r"default(?:/array_metadatas|/d|/ocdbt\.process_[0-9]+(?:/d)?)?"
)
REQUIRED_FILES = {"_CHECKPOINT_METADATA", "default/_METADATA", "default/manifest.ocdbt"}
Manifest = dict[str, tuple[int, int, int, int]]


def checkpoint_files(folder: Path) -> Manifest:
    files = {}

    def visit(directory: Path) -> None:
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise ValueError(f"Invalid checkpoint directory: {directory}")
        for entry in directory.iterdir():
            info = entry.lstat()
            name = entry.relative_to(folder).as_posix()
            if stat.S_ISDIR(info.st_mode) and _DIRECTORY.fullmatch(name):
                visit(entry)
                continue
            if not stat.S_ISREG(info.st_mode) or not CHECKPOINT_FILE.fullmatch(name):
                raise ValueError(f"Unexpected checkpoint entry: {entry}")
            files[name] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)

    visit(folder)
    if not REQUIRED_FILES.issubset(files):
        raise ValueError(f"Incomplete checkpoint: {folder}")
    return files
