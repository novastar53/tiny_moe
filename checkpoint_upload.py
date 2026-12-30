"""Publish completed Orbax steps to an existing Hugging Face model repository."""

import logging
import re
import stat
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from time import sleep

import orbax.checkpoint as ocp

logger = logging.getLogger(__name__)
LOCAL_CHECKPOINTS = 2
_ATTEMPTS = 3

# Orbax StandardSave's OCDBT layout, including per-process data and metadata.
_FILE = re.compile(
    r"_CHECKPOINT_METADATA|default/(?:_METADATA|_sharding|array_metadatas/process_[0-9]+|"
    r"(?:ocdbt\.process_[0-9]+/)?(?:manifest\.ocdbt|d/[0-9a-f]+))"
)
_DIRECTORY = re.compile(
    r"default(?:/array_metadatas|/d|/ocdbt\.process_[0-9]+(?:/d)?)?"
)
Manifest = dict[str, tuple[int, int, int, int]]


def _checkpoint_files(folder: Path) -> Manifest:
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
            if not stat.S_ISREG(info.st_mode) or not _FILE.fullmatch(name):
                raise ValueError(f"Unexpected checkpoint entry: {entry}")
            files[name] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)

    visit(folder)
    required = {"_CHECKPOINT_METADATA", "default/_METADATA", "default/manifest.ocdbt"}
    if not required.issubset(files):
        raise ValueError(f"Incomplete checkpoint: {folder}")
    return files


class CheckpointUploads:
    """Only the training thread touches Orbax. The worker reads immutable files."""

    def __init__(self, manager: ocp.CheckpointManager, repo: str):
        from huggingface_hub import HfApi

        self.manager = manager
        self.directory = Path(manager.directory).resolve(strict=True)
        self.repo = repo
        self.api = HfApi(token=True)
        self.pending: deque[tuple[int, Future[Manifest]]] = deque()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hf-upload")

    def _upload(self, step: int, files: Manifest) -> Manifest:
        folder = self.directory / str(step)
        destination = f"checkpoints/{self.directory.name}/{step}"
        for attempt in range(1, _ATTEMPTS + 1):
            if files != _checkpoint_files(folder):
                raise RuntimeError(f"Refusing to upload changed checkpoint {step}")
            try:
                self.api.upload_folder(
                    repo_id=self.repo,
                    repo_type="model",
                    folder_path=folder,
                    path_in_repo=destination,
                    allow_patterns=list(files),
                    commit_message=f"Save {self.directory.name} step {step}",
                )
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                permanent = (
                    status is not None
                    and 400 <= status < 500
                    and status not in (408, 409, 429)
                )
                if permanent or attempt == _ATTEMPTS:
                    logger.error(
                        "Checkpoint upload failed for %s after %d attempt(s)",
                        folder,
                        attempt,
                    )
                    raise RuntimeError(
                        f"Upload failed for checkpoint {folder}"
                    ) from exc
                delay = 2 ** (attempt - 1)
                logger.warning(
                    "Upload of step %d failed (%s), retrying in %ds",
                    step,
                    type(exc).__name__,
                    delay,
                )
                sleep(delay)
            else:
                logger.info("Uploaded checkpoint to %s/%s", self.repo, destination)
                return files

    def submit(self, step: int) -> None:
        if type(step) is not int or step < 0 or step != self.manager.latest_step():
            raise ValueError(f"Expected the latest completed checkpoint, got {step}")
        files = _checkpoint_files(self.directory / str(step))
        logger.info(
            "Queueing checkpoint %d (%d files, %d bytes)",
            step,
            len(files),
            sum(info[2] for info in files.values()),
        )
        self.pending.append((step, self.worker.submit(self._upload, step, files)))
        # Backpressure only when we must evict. A failed upload leaves even
        # the oldest step intact, along with the just-completed local save.
        if len(self.pending) > LOCAL_CHECKPOINTS:
            oldest, upload = self.pending.popleft()
            uploaded = upload.result()
            if uploaded != _checkpoint_files(self.directory / str(oldest)):
                raise RuntimeError(f"Refusing to evict changed checkpoint {oldest}")
            self.manager.delete(oldest)

    def __enter__(self) -> "CheckpointUploads":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.worker.shutdown(wait=True)
        # Keep a training error primary if both training and upload failed.
        if exc_type is None:
            for _, upload in self.pending:
                upload.result()
