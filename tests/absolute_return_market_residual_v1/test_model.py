from __future__ import annotations

import torch

from qlib.contrib.model.patchtst_absolute_return_market_residual_v1 import (
    PatchTSTCourageStrictV2TwoLayer,
)


def _batch(size: int = 2) -> dict[str, torch.Tensor]:
    return {
        "values": torch.zeros(size, 1200, 12),
        "available": torch.ones(size, 1200, 12, dtype=torch.bool),
        "missing": torch.zeros(size, 1200, 12, dtype=torch.bool),
        "market_values": torch.zeros(size, 1200, 6),
        "market_available": torch.ones(size, 1200, 6, dtype=torch.bool),
        "market_missing": torch.zeros(size, 1200, 6, dtype=torch.bool),
        "padding": torch.zeros(size, 1200, dtype=torch.bool),
        "minute_index": torch.arange(1200).remainder(240).repeat(size, 1),
        "session_index": torch.arange(1200)
        .remainder(240)
        .ge(120)
        .long()
        .repeat(size, 1),
        "slow_values": torch.zeros(size, 5),
        "slow_available": torch.ones(size, 5, dtype=torch.bool),
        "industry_id": torch.zeros(size, dtype=torch.long),
    }


def test_two_layer_shapes_and_parameter_cap() -> None:
    model = PatchTSTCourageStrictV2TwoLayer(industry_vocab_size=150)
    market, alpha = model.forward_stock(_batch())
    assert market.shape == alpha.shape == (2, 7)
    assert model.parameter_count <= 820_000


def test_market_forward_is_timestamp_level() -> None:
    model = PatchTSTCourageStrictV2TwoLayer(industry_vocab_size=150)
    observed = model.forward_market(_batch())
    assert observed.shape == (2, 7)
