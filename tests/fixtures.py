import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from dataloader import BIN_HEADER_SIZE, BIN_MAGIC_NUMBER, BaseDataLoader


class Tokens(BaseDataLoader):
    """Small deterministic shards without tokenizer or network access."""

    def __init__(self, label):
        self.label = label
        self.B, self.T, self.D = 8, 8, 1
        self.shards = self._list_shards(label)
        self.cur_shard = self.shard_pos = 0
        self.shard = self._load_shard()
        self.shard_size = len(self.shard)

    def _list_shards(self, label):
        return [f"{label}0", f"{label}1"]

    def _load_shard(self):
        self.cur_shard %= 2
        return (np.arange(51) + 7 * self.cur_shard) % 32


def download_shard(*, repo_id, filename, repo_type, local_dir) -> str:
    """Stand in for hf_hub_download with distinct, valid FineWeb shards."""
    path = Path(local_dir) / filename
    number = int(path.stem.rsplit("_", 1)[1])
    header = np.zeros(BIN_HEADER_SIZE, np.int32)
    header[:3] = BIN_MAGIC_NUMBER, 1, 91
    with path.open("xb") as stream:
        header.tofile(stream)
        ((np.arange(91, dtype=np.uint16) + number) % 32).tofile(stream)
    return str(path)


def checkpoint_hub(api: Mock, contents: dict[str, bytes]):
    """Expose Git and LFS file metadata, with independent download fault injection."""
    files = []
    for name, data in contents.items():
        oid = hashlib.sha1(b"blob %d\0%s" % (len(data), data), usedforsecurity=False)
        lfs = None
        if "/d/" in name:
            lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
        files.append(
            SimpleNamespace(path=name, size=len(data), lfs=lfs, blob_id=oid.hexdigest())
        )

    def download(*, repo_id, filename, revision, local_dir):
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(contents[filename])
        return str(path)

    api.model_info.return_value.sha = "a" * 40
    api.list_repo_tree.return_value = files
    api.hf_hub_download.side_effect = download
    return patch.dict(
        "sys.modules",
        {
            "huggingface_hub": Mock(HfApi=Mock(return_value=api)),
            "huggingface_hub.hf_api": SimpleNamespace(RepoFile=SimpleNamespace),
        },
    )
