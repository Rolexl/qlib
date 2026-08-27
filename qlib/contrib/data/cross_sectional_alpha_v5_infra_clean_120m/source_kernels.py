"""Immutable source adapters used by the rank-only data pipeline.

These functions are deliberately local to the cross-sectional route so a clean
rank checkout does not import an absolute-return experiment package.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .feature_kernels import compute_stock_features_v1


class CrossSectionalSourceError(RuntimeError):
    """Raised when accepted minute-source identity or geometry drifts."""


RAW_FIELDS = ("open", "high", "low", "close", "volume", "amount")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def merge_opening_auction_vectorized(bars: pd.DataFrame) -> pd.DataFrame:
    """Vectorized equivalent of the accepted V2 auction transform."""

    frame = bars.copy()
    if {"trade_date", "trade_time"} - set(frame.columns):
        frame = frame.reset_index(drop=False)
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.normalize()
    frame["trade_time"] = pd.to_datetime(frame["trade_time"])
    if frame["trade_time"].isna().any() or frame["trade_time"].duplicated().any():
        raise CrossSectionalSourceError("invalid or duplicate minute timestamps")
    clock = frame["trade_time"].dt.strftime("%H:%M")
    auction = frame.loc[clock.eq("09:30")].copy()
    first = frame.loc[clock.eq("09:31")].copy()
    session_sizes = frame.groupby("trade_date", observed=True).size()
    if (
        session_sizes.ne(241).any()
        or auction["trade_date"].duplicated().any()
        or first["trade_date"].duplicated().any()
        or len(auction) != len(session_sizes)
        or len(first) != len(session_sizes)
    ):
        raise CrossSectionalSourceError(
            "source session is not one auction row plus 240 official rows"
        )
    auction = auction.set_index("trade_date").reindex(first["trade_date"])
    numeric = auction.loc[:, ["open", "high", "low", "close", "vol", "amount"]].apply(
        pd.to_numeric, errors="coerce"
    )
    valid = (
        np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=1)
        & numeric.loc[:, ["open", "high", "low", "close", "vol", "amount"]]
        .gt(0)
        .all(axis=1)
    )
    first_index = first.index.to_numpy()[valid]
    selected_auction = numeric.loc[valid]
    frame.loc[first_index, "open"] = selected_auction["open"].to_numpy()
    frame.loc[first_index, "high"] = np.maximum(
        pd.to_numeric(frame.loc[first_index, "high"]).to_numpy(),
        selected_auction["high"].to_numpy(),
    )
    frame.loc[first_index, "low"] = np.minimum(
        pd.to_numeric(frame.loc[first_index, "low"]).to_numpy(),
        selected_auction["low"].to_numpy(),
    )
    frame.loc[first_index, "vol"] = (
        pd.to_numeric(frame.loc[first_index, "vol"]).to_numpy()
        + selected_auction["vol"].to_numpy()
    )
    frame.loc[first_index, "amount"] = (
        pd.to_numeric(frame.loc[first_index, "amount"]).to_numpy()
        + selected_auction["amount"].to_numpy()
    )
    result = frame.loc[~clock.eq("09:30")].sort_values(
        "trade_time", kind="mergesort"
    )
    if result.groupby("trade_date", observed=True).size().ne(240).any():
        raise CrossSectionalSourceError("merged session cardinality drift")
    return result.reset_index(drop=True)

def load_symbol_source_v2(
    *,
    symbol: str,
    item: dict[str, Any],
    axis: pd.DataFrame,
    status: pd.DataFrame,
    event_offsets: np.ndarray,
    quarantine_offsets: np.ndarray,
    start: str,
    end: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    source = Path(item["absolute_path"])
    if source.is_symlink() or _sha256_file(source) != item["sha256"]:
        raise CrossSectionalSourceError(f"minute source drift: {symbol}")
    bars = (
        pq.read_table(
            source,
            columns=[
                "ts_code",
                "open",
                "high",
                "low",
                "close",
                "vol",
                "amount",
                "trade_date",
                "trade_time",
            ],
            filters=[
                ("trade_date", ">=", pd.Timestamp(start)),
                ("trade_date", "<", pd.Timestamp(end)),
            ],
        )
        .to_pandas()
        .reset_index(drop=False)
    )
    if not bars.empty and bars["ts_code"].astype(str).ne(symbol).any():
        raise CrossSectionalSourceError(f"minute source symbol drift: {symbol}")
    if bars.empty:
        merged = bars
    else:
        merged = merge_opening_auction_vectorized(bars)
    length = len(axis)
    raw = {field: np.full(length, np.nan, dtype=np.float64) for field in RAW_FIELDS}
    lookup = pd.Series(
        axis["global_minute_offset"].to_numpy(),
        index=axis["minute_window_end"].dt.tz_localize(None).astype("int64"),
    )
    timestamps = pd.to_datetime(merged["trade_time"], errors="coerce")
    offsets = timestamps.astype("int64").map(lookup)
    selected = offsets.notna()
    offsets_array = offsets.loc[selected].to_numpy(dtype=np.int64)
    subset = merged.loc[selected]
    if len(np.unique(offsets_array)) != len(offsets_array):
        raise CrossSectionalSourceError(f"duplicate official slots: {symbol}")
    source_columns = {
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "vol",
        "amount": "amount",
    }
    for destination, column in source_columns.items():
        raw[destination][offsets_array] = pd.to_numeric(
            subset[column], errors="coerce"
        ).to_numpy(dtype=np.float64)

    status_frame = status.copy()
    status_frame["session_date"] = pd.to_datetime(
        status_frame["session_date"]
    ).dt.normalize()
    status_frame = status_frame.set_index("session_date")
    dates = pd.DatetimeIndex(axis["session_date"])
    suspended = (
        status_frame["is_suspended"]
        .reindex(dates)
        .astype("boolean")
        .fillna(True)
        .to_numpy(dtype=bool)
    )
    upper = status_frame["limit_up_price"].reindex(dates).to_numpy(dtype=np.float64)
    lower = status_frame["limit_down_price"].reindex(dates).to_numpy(dtype=np.float64)
    close, high, low = raw["close"], raw["high"], raw["low"]
    one_price = (
        np.isfinite(close)
        & np.isclose(close, high, rtol=0.0, atol=1e-10)
        & np.isclose(close, low, rtol=0.0, atol=1e-10)
    )
    locked = one_price & (
        (np.isfinite(upper) & np.isclose(close, upper, rtol=0.0, atol=0.005))
        | (np.isfinite(lower) & np.isclose(close, lower, rtol=0.0, atol=0.005))
    )
    invalid = suspended | locked
    for value in raw.values():
        value[invalid] = np.nan
    values, available, missing = compute_stock_features_v1(
        close=raw["close"],
        high=raw["high"],
        low=raw["low"],
        volume=raw["volume"],
        amount=raw["amount"],
        event_offsets=event_offsets,
        quarantine_offsets=quarantine_offsets,
    )
    return values, available, missing, raw

__all__ = [
    "CrossSectionalSourceError",
    "load_symbol_source_v2",
    "merge_opening_auction_vectorized",
]

