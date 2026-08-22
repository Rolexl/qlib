"""Versioned remediation for Courage source-status and opening-auction semantics.

This module does not mutate the accepted V1 artifacts.  It provides explicit
V2 transforms that can be materialized under a new identity after parity
evidence is accepted.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd


SUSPENSION_SEMANTICS_VERSION: Final[str] = "ACOT_SUSPEND_NSR_V2"
OPENING_AUCTION_POLICY_VERSION: Final[str] = "ACOT_MERGE_0930_INTO_0931_V2"
KNOWN_SUSPEND_TYPES: Final[frozenset[str]] = frozenset({"N", "S", "R", "R&S"})


class CourageSourceSemanticsV2Error(ValueError):
    """Raised when a source row cannot be transformed without guessing."""


def suspended_day_mask_v2(source_suspend_type: pd.Series) -> pd.Series:
    """Map daily status codes without treating a resumption as suspension.

    ``R&S`` cannot be represented faithfully by one daily boolean without an
    intraday timing field, so it remains fail-closed (suspended=True).
    """

    values = source_suspend_type.astype("string")
    unknown = sorted(set(values.dropna().astype(str)) - KNOWN_SUSPEND_TYPES)
    if values.isna().any() or unknown:
        raise CourageSourceSemanticsV2Error(
            f"unknown/null suspend_type values: {unknown}"
        )
    return values.isin(["S", "R&S"]).astype(bool)


def correct_effective_dated_status_v2(status: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with V2 ``is_suspended`` semantics."""

    required = {"source_suspend_type", "is_suspended"}
    if required - set(status.columns):
        raise CourageSourceSemanticsV2Error("status table is missing V2 inputs")
    result = status.copy()
    result["is_suspended"] = suspended_day_mask_v2(result["source_suspend_type"])
    return result


def _flat_minute_bars(bars: pd.DataFrame) -> pd.DataFrame:
    frame = bars.copy()
    if {"trade_date", "trade_time"} - set(frame.columns):
        frame = frame.reset_index(drop=False)
    required = {
        "trade_date",
        "trade_time",
        "open",
        "high",
        "low",
        "close",
        "vol",
        "amount",
    }
    if required - set(frame.columns):
        raise CourageSourceSemanticsV2Error("minute table is missing OHLCVA inputs")
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.normalize()
    frame["trade_time"] = pd.to_datetime(frame["trade_time"])
    if frame["trade_time"].isna().any() or frame["trade_time"].duplicated().any():
        raise CourageSourceSemanticsV2Error("minute timestamps are invalid or duplicate")
    return frame.sort_values("trade_time", kind="mergesort").reset_index(drop=True)


def merge_opening_auction_into_first_bar_v2(bars: pd.DataFrame) -> pd.DataFrame:
    """Merge a valid 09:30 auction print into the 09:31 continuous bar.

    The returned table has 240 rows per complete session.  A zero-volume 09:30
    placeholder is dropped but is not allowed to overwrite a valid first bar.
    """

    frame = _flat_minute_bars(bars)
    output: list[pd.DataFrame] = []
    for date, day in frame.groupby("trade_date", sort=True, observed=True):
        clock = day["trade_time"].dt.strftime("%H:%M")
        auction_index = day.index[clock.eq("09:30")]
        first_index = day.index[clock.eq("09:31")]
        if len(day) != 241 or len(auction_index) != 1 or len(first_index) != 1:
            raise CourageSourceSemanticsV2Error(
                f"{date.date()} is not one auction row plus 240 official rows"
            )
        auction = day.loc[auction_index[0]]
        first = day.loc[first_index[0]].copy()
        auction_values = pd.to_numeric(
            auction[["open", "high", "low", "close", "vol", "amount"]],
            errors="coerce",
        ).to_numpy(dtype=np.float64)
        auction_valid = bool(
            np.isfinite(auction_values).all()
            and auction["open"] > 0
            and auction["high"] > 0
            and auction["low"] > 0
            and auction["close"] > 0
            and auction["vol"] > 0
            and auction["amount"] > 0
        )
        if auction_valid:
            first["open"] = float(auction["open"])
            first["high"] = max(float(auction["high"]), float(first["high"]))
            first["low"] = min(float(auction["low"]), float(first["low"]))
            first["vol"] = float(auction["vol"]) + float(first["vol"])
            first["amount"] = float(auction["amount"]) + float(first["amount"])
        merged = day.drop(index=auction_index).copy()
        merged.loc[first_index[0], first.index] = first
        if len(merged) != 240:
            raise CourageSourceSemanticsV2Error("auction merge cardinality drift")
        output.append(merged)
    result = pd.concat(output, ignore_index=True)
    if result.groupby("trade_date", observed=True).size().ne(240).any():
        raise CourageSourceSemanticsV2Error("merged table is not 240 rows/session")
    return result.sort_values("trade_time", kind="mergesort").reset_index(drop=True)
