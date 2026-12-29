import numpy as np

from dataloader import BaseDataLoader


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
