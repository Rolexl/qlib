import numpy as np

from qlib.contrib.data.cross_sectional_alpha_v1.sampler import TimeCellDistributedBatchSampler


def test_time_cell_sampler_is_disjoint_complete_and_deterministic():
    ends = np.asarray([10] * 9 + [20] * 17 + [30] * 2, dtype=np.int32)
    samplers = [
        TimeCellDistributedBatchSampler(
            ends, batch_size_per_rank=3, world_size=2, rank=rank, seed=7
        )
        for rank in range(2)
    ]
    batches = [list(sampler) for sampler in samplers]
    assert len(batches[0]) == len(batches[1]) == len(samplers[0])
    recovered = []
    for left, right in zip(batches[0], batches[1], strict=True):
        assert len(left) == len(right)
        assert set(left).isdisjoint(right)
        merged = left + right
        assert len(set(ends[merged])) == 1
        recovered.extend(merged)
    assert len(recovered) == 26
    assert len(set(recovered)) == len(recovered)
    assert batches[0] == list(samplers[0])


def test_epoch_changes_order_but_global_population_is_preserved():
    ends = np.repeat(np.arange(8), 16)
    samplers = [
        TimeCellDistributedBatchSampler(
            ends, batch_size_per_rank=4, world_size=2, rank=rank, seed=11
        )
        for rank in range(2)
    ]
    first = [list(sampler) for sampler in samplers]
    for sampler in samplers:
        sampler.set_epoch(1)
    second = [list(sampler) for sampler in samplers]
    assert first != second
    for batches in (first, second):
        merged = [value for rank_batches in batches for batch in rank_batches for value in batch]
        assert sorted(merged) == list(range(len(ends)))
