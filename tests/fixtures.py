from pathlib import Path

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
