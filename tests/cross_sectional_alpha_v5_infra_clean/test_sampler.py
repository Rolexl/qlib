import numpy as np
import pytest

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.sampler import (
    FullSignalDistributedBatchSampler,
    FullSignalSamplerError,
)


def _population() -> np.ndarray:
    return np.repeat(np.asarray([101, 102, 103, 104]), [9, 12, 7, 10])


def test_one_batch_per_signal_and_exact_global_partition() -> None:
    signal_ids = _population()
    rank_zero = FullSignalDistributedBatchSampler(
        signal_ids, world_size=2, rank=0, seed=41
    )
    rank_one = FullSignalDistributedBatchSampler(
        signal_ids, world_size=2, rank=1, seed=41
    )
    batches_zero = list(rank_zero)
    batches_one = list(rank_one)
    assert len(batches_zero) == len(np.unique(signal_ids))
    assert len(batches_zero) == len(batches_one)

    observed_signals = []
    for left, right in zip(batches_zero, batches_one, strict=True):
        assert len(set(left).intersection(right)) == 0
        merged = np.asarray(left + right)
        signal = int(signal_ids[merged[0]])
        observed_signals.append(signal)
        assert np.unique(signal_ids[merged]).tolist() == [signal]
        assert sorted(merged.tolist()) == np.flatnonzero(signal_ids == signal).tolist()
        assert abs(len(left) - len(right)) <= 1
    assert sorted(observed_signals) == np.unique(signal_ids).tolist()


def test_resume_cursor_is_committed_not_prefetched() -> None:
    signal_ids = _population()
    sampler = FullSignalDistributedBatchSampler(
        signal_ids, world_size=1, rank=0, seed=99
    )
    iterator = iter(sampler)
    first = next(iterator)
    second = next(iterator)  # Simulate a DataLoader-prefetched batch.
    first_signal = int(signal_ids[first[0]])
    second_signal = int(signal_ids[second[0]])
    sampler.mark_consumed(first_signal)
    state = sampler.state_dict()
    assert state["next_signal_offset"] == 1

    resumed = FullSignalDistributedBatchSampler(
        signal_ids, world_size=1, rank=0, seed=99
    )
    resumed.load_state_dict(state)
    resumed_first = next(iter(resumed))
    assert int(signal_ids[resumed_first[0]]) == second_signal
    assert resumed_first == second


def test_mark_consumed_rejects_out_of_order_signal() -> None:
    signal_ids = _population()
    sampler = FullSignalDistributedBatchSampler(
        signal_ids, world_size=1, rank=0, seed=7
    )
    first = next(iter(sampler))
    actual = int(signal_ids[first[0]])
    with pytest.raises(FullSignalSamplerError, match="consumed signal drift"):
        sampler.mark_consumed(actual + 1000)


def test_sampler_rejects_empty_rank_shards() -> None:
    with pytest.raises(FullSignalSamplerError, match="smaller than"):
        FullSignalDistributedBatchSampler(
            np.asarray([1, 1, 2, 2, 2]), world_size=3, rank=0, seed=1
        )
