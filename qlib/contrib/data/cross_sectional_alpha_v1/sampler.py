"""Deterministic time-cell batch sampling for cross-sectional DDP training."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
from torch.utils.data import Sampler


class TimeCellDistributedBatchSampler(Sampler[list[int]]):
    """Shuffle signal timestamps, then stocks inside each timestamp.

    Every rank sees the same time-cell order and receives a disjoint strided
    partition of each global chunk. A final chunk is truncated only to a
    multiple of ``world_size``; observations are never duplicated.
    """

    def __init__(
        self,
        ends: np.ndarray,
        *,
        batch_size_per_rank: int,
        world_size: int,
        rank: int,
        seed: int,
    ) -> None:
        values = np.asarray(ends, dtype=np.int64)
        if (
            values.ndim != 1
            or not len(values)
            or batch_size_per_rank <= 0
            or world_size <= 0
            or not 0 <= rank < world_size
        ):
            raise ValueError("invalid time-cell sampler identity")
        self.ends = values
        self.batch_size_per_rank = int(batch_size_per_rank)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        order = np.argsort(values, kind="stable")
        boundaries = np.r_[0, np.flatnonzero(np.diff(values[order])) + 1, len(order)]
        self.cells = tuple(order[left:right] for left, right in zip(boundaries[:-1], boundaries[1:], strict=True))
        self._length = sum(
            math.ceil((len(cell) // self.world_size) / self.batch_size_per_rank)
            for cell in self.cells
            if len(cell) >= self.world_size
        )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self._length

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        global_batch = self.batch_size_per_rank * self.world_size
        for cell_number in rng.permutation(len(self.cells)):
            cell = np.array(self.cells[int(cell_number)], copy=True)
            rng.shuffle(cell)
            for left in range(0, len(cell), global_batch):
                chunk = cell[left : left + global_batch]
                usable = len(chunk) - len(chunk) % self.world_size
                if usable < self.world_size:
                    continue
                local = chunk[:usable][self.rank :: self.world_size]
                if not len(local) or len(local) > self.batch_size_per_rank:
                    raise RuntimeError("time-cell rank partition drift")
                yield local.tolist()


__all__ = ["TimeCellDistributedBatchSampler"]
