"""Stage one verified Hugging Face training checkpoint for an Orbax restore."""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from checkpoint_files import CHECKPOINT_FILE, REQUIRED_FILES, checkpoint_files

if TYPE_CHECKING:
    from huggingface_hub.hf_api import HfApi, RepoFile

logger = logging.getLogger(__name__)


def hf_run_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("Expected a single Hugging Face run name")
    return value


def _select_step(
    api: HfApi, repo: str, run: str, revision: str, step: int | None
) -> tuple[int, dict[str, RepoFile]]:
    from huggingface_hub.hf_api import RepoFile

    prefix = f"checkpoints/{run}/"
    steps: dict[int, dict[str, RepoFile]] = {}
    for entry in api.list_repo_tree(
        repo, path_in_repo=prefix.rstrip("/"), recursive=True, revision=revision
    ):
        if not isinstance(entry, RepoFile) or not entry.path.startswith(prefix):
            continue
        number, _, name = entry.path[len(prefix) :].partition("/")
        if not re.fullmatch(r"0|[1-9][0-9]*", number):
            continue
        index = int(number)
        if step is not None and step != index:
            continue
        files = steps.setdefault(index, {})
        if name in files or not CHECKPOINT_FILE.fullmatch(name):
            raise ValueError(f"Unexpected checkpoint file: {entry.path}")
        files[name] = entry

    for index in sorted(steps, reverse=True):
        files = steps[index]
        if REQUIRED_FILES.issubset(files) and any(
            name.startswith("default/d/") for name in files
        ):
            return index, files
        logger.warning("Incomplete remote checkpoint %s%d", prefix, index)
    if step is not None:
        raise FileNotFoundError(f"Missing or incomplete checkpoint {prefix}{step}")
    raise FileNotFoundError(f"No complete checkpoint in {prefix}")


def _verify_file(path: Path, entry: RepoFile) -> None:
    if path.stat().st_size != entry.size:
        raise ValueError(f"Checkpoint size mismatch: {entry.path}")
    if entry.lfs is not None:
        digest = hashlib.sha256()
        expected = entry.lfs.sha256
    else:
        # Git blob IDs cover the type and byte count as well as the contents.
        digest = hashlib.sha1(f"blob {entry.size}\0".encode(), usedforsecurity=False)
        expected = entry.blob_id
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Checkpoint checksum mismatch: {entry.path}")


@contextmanager
def remote_checkpoint(
    repo: str, run: str, step: int | None, *, staging_dir: Path
) -> Iterator[tuple[Path, int]]:
    """Keep a fresh local run directory alive until the restore finishes."""
    hf_run_name(run)
    if step is not None and (type(step) is not int or step < 0):
        raise ValueError("Checkpoint step must be a nonnegative integer")
    from huggingface_hub import HfApi

    api = HfApi(token=True)
    revision = api.model_info(repo, expand=["sha"]).sha
    if not revision or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError(f"Cannot pin a checkpoint revision for {repo}")
    selected, files = _select_step(api, repo, run, revision, step)
    if any(type(entry.size) is not int or entry.size < 0 for entry in files.values()):
        raise ValueError(f"Invalid remote file size at step {selected}")
    total = sum(entry.size for entry in files.values())
    logger.info(
        "Downloading %s@%s run %s step %d (%d files, %d bytes)",
        repo,
        revision,
        run,
        selected,
        len(files),
        total,
    )
    with TemporaryDirectory(dir=staging_dir, prefix=".resume-") as tmp:
        root = Path(tmp).resolve(strict=True)
        if total > shutil.disk_usage(root).free:
            raise OSError(f"Insufficient disk space for checkpoint ({total} bytes)")
        directory = root / "checkpoints" / run
        folder = directory / str(selected)
        for name, entry in files.items():
            path = Path(
                api.hf_hub_download(
                    repo_id=repo, filename=entry.path, revision=revision, local_dir=root
                )
            )
            expected = folder / name
            if (
                path != expected
                or not path.is_file()
                or path.resolve(strict=True) != expected
            ):
                raise ValueError(f"Unexpected download path for {entry.path}")
        if checkpoint_files(folder).keys() != files.keys():
            raise ValueError(f"Checkpoint file list mismatch for step {selected}")
        for name, entry in files.items():
            _verify_file(folder / name, entry)
        yield directory, selected
