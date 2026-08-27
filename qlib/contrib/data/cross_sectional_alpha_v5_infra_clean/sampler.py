"""One-logical-update-per-signal distributed batch sampling.

The older sampler split a large signal-time cross-section into multiple optimizer
steps.  That made an arbitrary, sometimes tiny tail chunk carry the same optimizer
weight as a full chunk.  This sampler instead yields the complete local shard of
one signal time as a variable-size batch.  Every rank processes the same sequence
of signal times and therefore performs exactly one collective optimizer update per
signal.

The resume cursor is advanced explicitly with :meth:`mark_consumed`.  DataLoader
prefetch is allowed to request future batches without moving the committed cursor.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping

import numpy as np
from torch.utils.data import Sampler


class FullSignalSamplerError(RuntimeError):
    """Raised when the signal-level sampling contract is violated."""


class FullSignalDistributedBatchSampler(Sampler[list[int]]):
    """Yield one complete signal-time shard per rank and optimizer update.

    Parameters
    ----------
    signal_ids
        One integer signal-time identity per dataset row. Equal identities must
        represent the complete legal training population for that signal time.
    world_size, rank
        DDP topology. Every signal must contain at least ``world_size`` rows so
        that no rank receives an empty batch and all collectives remain aligned.
    seed
        Frozen experiment seed. Signal order and within-signal row order are
        independently derived from ``(seed, epoch, signal_id)``; resuming does
        not depend on how far a DataLoader prefetched before the checkpoint.
    """

    SCHEMA_VERSION = "cross_sectional_alpha_v5_full_signal_sampler_v1"

    def __init__(
        self,
        signal_ids: np.ndarray,
        *,
        world_size: int,
        rank: int,
        seed: int,
    ) -> None:
        values = np.asarray(signal_ids, dtype=np.int64)
        if (
            values.ndim != 1
            or not len(values)
            or world_size <= 0
            or not 0 <= rank < world_size
        ):
            raise ValueError("invalid full-signal sampler identity")
        order = np.argsort(values, kind="stable")
        boundaries = np.r_[0, np.flatnonzero(np.diff(values[order])) + 1, len(order)]
        cells: list[np.ndarray] = []
        cell_ids: list[int] = []
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            cell = order[left:right]
            if len(cell) < world_size:
                raise FullSignalSamplerError(
                    "a signal cross-section is smaller than the DDP world size"
                )
            cells.append(cell)
            cell_ids.append(int(values[cell[0]]))
        self.signal_ids = values
        self.cells = tuple(cells)
        self.cell_ids = np.asarray(cell_ids, dtype=np.int64)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.next_signal_offset = 0
        self._population_sha256 = hashlib.sha256(
            values.tobytes(order="C")
        ).hexdigest()

    @property
    def population_sha256(self) -> str:
        return self._population_sha256

    def _signal_order(self) -> np.ndarray:
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, self.epoch, 0x51A1])
        )
        return rng.permutation(len(self.cells))

    def _ordered_signal_id(self, offset: int) -> int:
        order = self._signal_order()
        return int(self.cell_ids[int(order[offset])])

    def ordered_signal_ids(self) -> np.ndarray:
        """Return a copy of the deterministic current-epoch signal order."""

        return self.cell_ids[self._signal_order()].copy()

    def set_epoch(self, epoch: int, *, next_signal_offset: int = 0) -> None:
        epoch = int(epoch)
        next_signal_offset = int(next_signal_offset)
        if epoch < 0 or not 0 <= next_signal_offset <= len(self.cells):
            raise ValueError("invalid sampler epoch/cursor")
        self.epoch = epoch
        self.next_signal_offset = next_signal_offset

    def mark_consumed(self, signal_id: int) -> None:
        """Commit one fully forwarded signal population.

        For supervised signals this follows ``optimizer.step()``. A signal with
        no observable future target is still fully forwarded and then committed,
        but does not advance the separate supervised-update clock. This explicit
        acknowledgement makes the saved cursor independent of worker prefetch.
        """

        if self.next_signal_offset >= len(self.cells):
            raise FullSignalSamplerError("sampler cursor already exhausted")
        expected = self._ordered_signal_id(self.next_signal_offset)
        if int(signal_id) != expected:
            raise FullSignalSamplerError(
                f"consumed signal drift: expected {expected}, got {int(signal_id)}"
            )
        self.next_signal_offset += 1

    def __len__(self) -> int:
        return len(self.cells) - self.next_signal_offset

    def __iter__(self) -> Iterator[list[int]]:
        signal_order = self._signal_order()
        for position in range(self.next_signal_offset, len(self.cells)):
            cell_number = int(signal_order[position])
            signal_id = int(self.cell_ids[cell_number])
            cell = np.array(self.cells[cell_number], copy=True)
            rng = np.random.default_rng(
                np.random.SeedSequence([self.seed, self.epoch, signal_id, 0xC311])
            )
            rng.shuffle(cell)
            local = cell[self.rank :: self.world_size]
            if not len(local):
                raise FullSignalSamplerError("empty local full-signal shard")
            yield local.tolist()

    def state_dict(self) -> dict[str, int | str]:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "seed": self.seed,
            "world_size": self.world_size,
            "epoch": self.epoch,
            "next_signal_offset": self.next_signal_offset,
            "signal_count": len(self.cells),
            "population_sha256": self.population_sha256,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        expected = {
            "schema_version": self.SCHEMA_VERSION,
            "seed": self.seed,
            "world_size": self.world_size,
            "signal_count": len(self.cells),
            "population_sha256": self.population_sha256,
        }
        for name, value in expected.items():
            if state.get(name) != value:
                raise FullSignalSamplerError(f"sampler resume identity drift: {name}")
        self.set_epoch(
            int(state["epoch"]),
            next_signal_offset=int(state["next_signal_offset"]),
        )


__all__ = ["FullSignalDistributedBatchSampler", "FullSignalSamplerError"]
