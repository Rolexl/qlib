from __future__ import annotations

from collections import Counter

from qlib.contrib.model.absolute_return_market_residual_v1 import (
    _UniqueCyclingMarketSampler,
)


def test_market_sampler_is_unique_globally_until_cycle_boundary() -> None:
    rank0 = list(
        _UniqueCyclingMarketSampler(
            population=12,
            steps=2,
            batch_size=3,
            world_size=2,
            rank=0,
            seed=7,
            epoch=1,
        )
    )
    rank1 = list(
        _UniqueCyclingMarketSampler(
            population=12,
            steps=2,
            batch_size=3,
            world_size=2,
            rank=1,
            seed=7,
            epoch=1,
        )
    )
    assert len(rank0) == len(rank1) == 6
    assert Counter(rank0 + rank1) == Counter(range(12))
