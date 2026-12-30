"""Publish completed Orbax steps to an existing Hugging Face model repository."""

import logging
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from time import sleep

import orbax.checkpoint as ocp

from checkpoint_files import Manifest, checkpoint_files

logger = logging.getLogger(__name__)
LOCAL_CHECKPOINTS = 2
_ATTEMPTS = 3


class CheckpointUploads:
    """Only the training thread touches Orbax. The worker reads immutable files."""

    def __init__(
        self,
        manager: ocp.CheckpointManager,
        repo: str,
        *,
        should_stop: Callable[[], bool] | None = None,
    ):
        from huggingface_hub import HfApi

        self.manager = manager
        self.directory = Path(manager.directory).resolve(strict=True)
        self.repo = repo
        self.api = HfApi(token=True)
        self.should_stop = should_stop
        self._queued: deque[tuple[int, Manifest, Future[Manifest]]] = deque()
        self.pending: deque[tuple[int, Future[Manifest]]] = deque()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hf-upload")

    def _upload(self, step: int, files: Manifest) -> Manifest:
        folder = self.directory / str(step)
        destination = f"checkpoints/{self.directory.name}/{step}"
        for attempt in range(1, _ATTEMPTS + 1):
            if files != checkpoint_files(folder):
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

    def _upload_next(self) -> None:
        # Pick at dispatch time so a stop during an active transfer can
        # promote the newest queued step without racing two Hub commits.
        step, files, future = self._queued.popleft()
        try:
            if self._queued and self.should_stop is not None and self.should_stop():
                self._queued.appendleft((step, files, future))
                step, files, future = self._queued.pop()
                logger.info("Prioritizing checkpoint %d during shutdown", step)
            future.set_result(self._upload(step, files))
        except BaseException as exc:
            future.set_exception(exc)

    def submit(self, step: int) -> None:
        if type(step) is not int or step < 0 or step != self.manager.latest_step():
            raise ValueError(f"Expected the latest completed checkpoint, got {step}")
        files = checkpoint_files(self.directory / str(step))
        logger.info(
            "Queueing checkpoint %d (%d files, %d bytes)",
            step,
            len(files),
            sum(info[2] for info in files.values()),
        )
        # Retention follows save order, even when transfers finish out of order.
        future = Future()
        self.pending.append((step, future))
        self._queued.append((step, files, future))
        self.worker.submit(self._upload_next)
        # Backpressure only when we must evict. A failed upload leaves even
        # the oldest step intact, along with the just-completed local save.
        if len(self.pending) > LOCAL_CHECKPOINTS:
            oldest, upload = self.pending.popleft()
            uploaded = upload.result()
            if uploaded != checkpoint_files(self.directory / str(oldest)):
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
