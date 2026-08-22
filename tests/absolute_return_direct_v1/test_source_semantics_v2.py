from __future__ import annotations

import pandas as pd
import pytest

from qlib.contrib.data.absolute_return_direct_v1.source_semantics_v2 import (
    CourageSourceSemanticsV2Error,
    correct_effective_dated_status_v2,
    merge_opening_auction_into_first_bar_v2,
    suspended_day_mask_v2,
)


def _bars(*, auction_volume: float = 10.0) -> pd.DataFrame:
    date = pd.Timestamp("2026-01-05")
    times = [pd.Timestamp(f"{date.date()} 09:30")]
    times += list(pd.date_range(f"{date.date()} 09:31", f"{date.date()} 11:30", freq="min"))
    times += list(pd.date_range(f"{date.date()} 13:01", f"{date.date()} 15:00", freq="min"))
    frame = pd.DataFrame(
        {
            "ts_code": "600000.SH",
            "trade_date": date,
            "trade_time": times,
            "open": 10.0,
            "high": 10.1,
            "low": 9.9,
            "close": 10.0,
            "vol": 100.0,
            "amount": 1000.0,
        }
    )
    frame.loc[0, ["open", "high", "low", "close", "vol", "amount"]] = [
        9.8,
        10.3,
        9.7,
        9.8,
        auction_volume,
        98.0 if auction_volume else 0.0,
    ]
    return frame


def test_suspend_mapping_distinguishes_resume_from_suspend() -> None:
    values = pd.Series(["N", "S", "R", "R&S"])
    assert suspended_day_mask_v2(values).tolist() == [False, True, False, True]
    original = pd.DataFrame(
        {"source_suspend_type": values, "is_suspended": [False, True, True, True]}
    )
    corrected = correct_effective_dated_status_v2(original)
    assert corrected["is_suspended"].tolist() == [False, True, False, True]
    assert original["is_suspended"].tolist() == [False, True, True, True]


def test_suspend_mapping_rejects_unknown_or_null() -> None:
    with pytest.raises(CourageSourceSemanticsV2Error, match="unknown/null"):
        suspended_day_mask_v2(pd.Series(["N", "X"]))
    with pytest.raises(CourageSourceSemanticsV2Error, match="unknown/null"):
        suspended_day_mask_v2(pd.Series(["N", None]))


def test_valid_auction_is_merged_into_first_bar() -> None:
    merged = merge_opening_auction_into_first_bar_v2(_bars())
    assert len(merged) == 240
    first = merged.iloc[0]
    assert first["trade_time"] == pd.Timestamp("2026-01-05 09:31")
    assert first["open"] == 9.8
    assert first["high"] == 10.3
    assert first["low"] == 9.7
    assert first["close"] == 10.0
    assert first["vol"] == 110.0
    assert first["amount"] == 1098.0


def test_zero_volume_auction_does_not_overwrite_first_bar() -> None:
    source = _bars(auction_volume=0.0)
    merged = merge_opening_auction_into_first_bar_v2(source)
    first = merged.iloc[0]
    assert first[["open", "high", "low", "close", "vol", "amount"]].tolist() == [
        10.0,
        10.1,
        9.9,
        10.0,
        100.0,
        1000.0,
    ]
