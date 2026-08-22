from __future__ import annotations

import torch

from qlib.contrib.data.cross_sectional_alpha_v1.dataset import (
    DYNAMIC_FEATURES,
    LOOKBACK,
    SLOW_FEATURES,
)
from qlib.contrib.model.cross_sectional_alpha_v1 import (
    D_MODEL,
    PATCH_COUNT,
    TinyPatchTSTCrossSectional,
)


def _batch(size: int = 2) -> dict[str, torch.Tensor]:
    return {
        "values": torch.randn(size, LOOKBACK, len(DYNAMIC_FEATURES)),
        "available": torch.ones(size, LOOKBACK, len(DYNAMIC_FEATURES), dtype=torch.bool),
        "missing": torch.zeros(size, LOOKBACK, len(DYNAMIC_FEATURES), dtype=torch.bool),
        "padding": torch.zeros(size, LOOKBACK, dtype=torch.bool),
        "minute_index": torch.arange(LOOKBACK).remainder(240).repeat(size, 1),
        "session_index": torch.arange(LOOKBACK).remainder(240).ge(120).long().repeat(size, 1),
        "slow_values": torch.randn(size, len(SLOW_FEATURES)),
        "slow_available": torch.ones(size, len(SLOW_FEATURES), dtype=torch.bool),
        "industry_id": torch.arange(size, dtype=torch.long),
    }


def test_tiny_patchtst_single_and_multi_head_geometry() -> None:
    assert D_MODEL == 64 and PATCH_COUNT == 31
    batch = _batch()
    single = TinyPatchTSTCrossSectional(industry_vocab_size=150, horizons=(120,))
    multi = TinyPatchTSTCrossSectional(industry_vocab_size=150, horizons=(60, 120, 240))
    assert single(**batch).shape == (2, 1)
    assert multi(**batch).shape == (2, 3)
    assert single.parameter_count < 500_000
