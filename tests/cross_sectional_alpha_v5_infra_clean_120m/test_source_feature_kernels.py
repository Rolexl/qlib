from __future__ import annotations

import numpy as np
import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.feature_kernels import (
    STOCK_FEATURES,
    compute_stock_features_v1,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.source_kernels import (
    merge_opening_auction_vectorized,
)


def test_stock_feature_kernel_shapes_and_masks() -> None:
    close = np.linspace(10.0, 11.0, 100, dtype=np.float64)
    values, available, missing = compute_stock_features_v1(
        close=close,
        high=close * 1.01,
        low=close * 0.99,
        volume=np.linspace(1_000.0, 2_000.0, 100),
        amount=np.linspace(10_000.0, 22_000.0, 100),
        event_offsets=np.array([], dtype=np.int64),
        quarantine_offsets=np.array([], dtype=np.int64),
    )

    assert values.shape == (100, len(STOCK_FEATURES))
    assert available.shape == values.shape
    assert missing.shape == values.shape
    assert np.isfinite(values).all()
    assert available[-1].all()
    assert not missing[-1].any()


def test_opening_auction_is_merged_into_first_official_minute() -> None:
    timestamps = pd.date_range("2026-01-05 09:30:00", periods=241, freq="min")
    bars = pd.DataFrame(
        {
            "ts_code": "600000.SH",
            "trade_date": pd.Timestamp("2026-01-05"),
            "trade_time": timestamps,
            "open": 10.0,
            "high": 10.1,
            "low": 9.9,
            "close": 10.0,
            "vol": 100.0,
            "amount": 1_000.0,
        }
    )
    bars.loc[0, ["open", "high", "low", "close", "vol", "amount"]] = [
        9.8,
        10.2,
        9.7,
        10.0,
        25.0,
        250.0,
    ]

    merged = merge_opening_auction_vectorized(bars)

    assert len(merged) == 240
    first = merged.iloc[0]
    assert first["trade_time"] == pd.Timestamp("2026-01-05 09:31:00")
    assert first["open"] == 9.8
    assert first["high"] == 10.2
    assert first["low"] == 9.7
    assert first["vol"] == 125.0
    assert first["amount"] == 1_250.0
