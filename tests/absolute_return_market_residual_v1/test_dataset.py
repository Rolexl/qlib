from __future__ import annotations

import numpy as np
import pytest
import torch

from qlib.contrib.data.absolute_return_market_residual_v1.dataset import (
    CourageStrictV2DatasetError,
    CourageStrictV2RawStockDataset,
    CourageStrictV2ScaledMarketDataset,
    CourageStrictV2ScaledStockDataset,
    _market_item,
    decompose_raw_target_v2,
)


class _Overlay:
    context = np.ones((1200, 6), dtype=np.float32)
    context_available = np.ones((1200, 6), dtype=bool)
    context_missing = np.zeros((1200, 6), dtype=bool)
    target = np.tile(np.arange(7, dtype=np.float32), (1200, 1))
    target_valid = np.ones((1200, 7), dtype=bool)


def test_market_item_is_timestamp_level() -> None:
    item = _market_item(_Overlay(), end=1199)
    assert item["market_values"].shape == (1200, 6)
    assert item["market_targets"].shape == (7,)
    assert item["market_target_mask"].dtype == torch.bool


def test_target_decomposition_is_head_local_and_exact() -> None:
    raw = torch.tensor([0.03, -0.01, 0.04])
    market = torch.tensor([0.01, 0.02, -0.01])
    alpha, mask = decompose_raw_target_v2(
        raw,
        market,
        torch.tensor([True, True, False]),
        torch.tensor([True, False, True]),
    )
    torch.testing.assert_close(alpha, torch.tensor([0.02, 0.0, 0.0]))
    torch.testing.assert_close(raw[mask], market[mask] + alpha[mask])


@pytest.mark.parametrize(
    "dataset_class",
    [CourageStrictV2ScaledStockDataset, CourageStrictV2ScaledMarketDataset],
)
def test_scaled_datasets_reject_non_train_or_reserved_scalers(dataset_class) -> None:
    with pytest.raises(CourageStrictV2DatasetError, match="unsafe V2 scaler"):
        dataset_class(
            raw=object(),
            scalers={"fit_role": "april", "may_read": False, "june_read": False},
        )
    with pytest.raises(CourageStrictV2DatasetError, match="unsafe V2 scaler"):
        dataset_class(
            raw=object(),
            scalers={"fit_role": "train_only", "may_read": False, "june_read": True},
        )


def test_stock_dataset_rejects_may_boundary_before_any_provider_read() -> None:
    with pytest.raises(CourageStrictV2DatasetError, match="reserved boundary"):
        CourageStrictV2RawStockDataset(
            provider_root="does-not-exist",
            overlay_root="does-not-exist",
            start="2026-04-01",
            end="2026-05-02",
        )
