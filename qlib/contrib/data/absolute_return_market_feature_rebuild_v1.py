"""Research-only ETF and PIT-industry market-state overlay.

The overlay is deliberately limited to signal-time observable, simple transforms.
It never reads timestamps on or after 2026-04-01.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from qlib.contrib.data.absolute_return_direct_v1.dataset import _Provider
from qlib.contrib.data.absolute_return_direct_v1.source_semantics_v2 import (
    OPENING_AUCTION_POLICY_VERSION,
    merge_opening_auction_into_first_bar_v2,
)


EXPERIMENT_ID: Final[str] = "absolute_return_market_feature_rebuild_v1"
SOURCE_START: Final[str] = "2025-04-01"
SOURCE_END_EXCLUSIVE: Final[str] = "2026-04-01"
ETF_CODES: Final[tuple[str, ...]] = ("510050", "510300", "510500")
ETF_TRANSFORMS: Final[tuple[str, ...]] = (
    "ret_1",
    "high_low_range_1",
    "close_location_1",
    "volume_log_ratio_20",
    "turnover_log_ratio_20",
)
ETF_FEATURES: Final[tuple[str, ...]] = tuple(
    f"etf_{code}_{transform}" for code in ETF_CODES for transform in ETF_TRANSFORMS
)
SECTOR_SOURCE_FIELDS: Final[tuple[str, ...]] = (
    "sector_ret_5_median",
    "sector_ret_20_median",
    "sector_positive_breadth_1",
    "sector_amount_ratio_20_median",
)
SECTOR_FEATURES: Final[tuple[str, ...]] = tuple(
    f"{field}_industry_cs_{stat}"
    for field in SECTOR_SOURCE_FIELDS
    for stat in ("median", "iqr")
)
OVERLAY_FEATURES: Final[tuple[str, ...]] = (*ETF_FEATURES, *SECTOR_FEATURES)


class MarketFeatureRebuildError(RuntimeError):
    """Raised when source, timing or feature identities drift."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_npy(path: Path, value: np.ndarray) -> dict[str, Any]:
    np.save(path, value, allow_pickle=False)
    return {
        "path": path.name,
        "sha256": _sha256(path),
        "shape": list(value.shape),
        "dtype": str(value.dtype),
    }


def _etf_path(root: Path, code: str) -> Path:
    exchange = "SZ" if code.startswith("15") else "SH"
    return root / "data" / "etf_1m" / exchange / f"{code}.parquet"


def _etf_features(path: Path, code: str, calendar: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    required = ["symbol", "exchange", "timestamp", "open", "high", "low", "close", "volume", "turnover"]
    schema = pq.ParquetFile(path).schema_arrow
    if set(required) - set(schema.names):
        raise MarketFeatureRebuildError(f"ETF schema drift: {path}")
    table = pq.read_table(
        path,
        columns=required,
        filters=[
            ("timestamp", ">=", pd.Timestamp(SOURCE_START)),
            ("timestamp", "<", pd.Timestamp(SOURCE_END_EXCLUSIVE)),
        ],
        use_threads=False,
    )
    frame = table.to_pandas(ignore_metadata=True)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame["trade_time"] = frame["timestamp"]
    frame["trade_date"] = frame["timestamp"].dt.normalize()
    frame["vol"] = frame["volume"].astype(np.float64)
    frame["amount"] = frame["turnover"].astype(np.float64)
    if set(frame["symbol"].astype(str)) != {code}:
        raise MarketFeatureRebuildError(f"ETF identity drift: {code}")
    numeric = frame[["open", "high", "low", "close", "vol", "amount"]].to_numpy(np.float64)
    if not np.isfinite(numeric).all() or (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise MarketFeatureRebuildError(f"ETF numeric drift: {code}")
    counts = frame.groupby("trade_date", observed=True).size()
    if len(counts) != 242 or not counts.eq(241).all():
        raise MarketFeatureRebuildError(f"ETF session coverage drift: {code}")
    merged = merge_opening_auction_into_first_bar_v2(frame)
    ready = pd.DatetimeIndex(merged["trade_time"] + pd.Timedelta(minutes=1))
    if not ready.equals(calendar):
        raise MarketFeatureRebuildError(f"ETF feature-ready axis mismatch: {code}")
    close = merged["close"].astype(np.float64)
    log_close = np.log(close)
    high, low = merged["high"].astype(np.float64), merged["low"].astype(np.float64)
    width = high - low
    volume = np.log1p(merged["vol"].astype(np.float64).where(merged["vol"] > 0))
    amount = np.log1p(merged["amount"].astype(np.float64).where(merged["amount"] > 0))
    values = pd.DataFrame(
        {
            f"etf_{code}_ret_1": np.expm1(log_close.diff()),
            f"etf_{code}_high_low_range_1": width / close,
            f"etf_{code}_close_location_1": np.where(width > 0, (close - low) / width - 0.5, 0.0),
            f"etf_{code}_volume_log_ratio_20": volume - volume.rolling(20, min_periods=19).median(),
            f"etf_{code}_turnover_log_ratio_20": amount - amount.rolling(20, min_periods=19).median(),
        }
    )
    available = values.notna().to_numpy(bool) & np.isfinite(values.to_numpy(np.float64))
    array = values.fillna(0.0).to_numpy(np.float32)
    return array, available, {
        "code": code,
        "path": str(path),
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
        "rows": int(len(frame)),
        "sessions": int(len(counts)),
    }


def _industry_features(provider: _Provider) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    rows = len(provider.calendar)
    if rows % 240:
        raise MarketFeatureRebuildError("provider is not a 240-row session axis")
    day_starts = np.arange(0, rows, 240, dtype=np.int32)
    member_by_day = np.empty((len(provider.symbols), len(day_starts)), dtype=bool)
    known_by_day = np.empty_like(member_by_day)
    industry_by_day = np.empty(member_by_day.shape, dtype=np.int16)
    for position in range(len(provider.symbols)):
        member_by_day[position] = provider.array(position, "pit_member")[day_starts] > 0.5
        known_by_day[position] = provider.array(position, "industry_known")[day_starts] > 0.5
        raw_industry = provider.array(position, "industry_id")[day_starts]
        industry_by_day[position] = np.where(np.isfinite(raw_industry), np.rint(raw_industry), 0).astype(np.int16)
    representatives: list[dict[int, int]] = []
    union: set[int] = set()
    for day_position, _ in enumerate(day_starts):
        chosen: dict[int, int] = {}
        for position in range(len(provider.symbols)):
            if not member_by_day[position, day_position] or not known_by_day[position, day_position]:
                continue
            industry = int(industry_by_day[position, day_position])
            if industry > 0 and industry not in chosen:
                chosen[industry] = position
        representatives.append(chosen)
        union.update(chosen.values())
    positions = sorted(union)
    local = {position: index for index, position in enumerate(positions)}
    matrices: dict[str, np.ndarray] = {}
    usable_matrices: dict[str, np.ndarray] = {}
    for field in SECTOR_SOURCE_FIELDS:
        values = np.empty((len(positions), rows), dtype=np.float32)
        usable = np.empty((len(positions), rows), dtype=bool)
        for row, position in enumerate(positions):
            value = np.asarray(provider.array(position, field), dtype=np.float32)
            available = provider.array(position, f"{field}__available") > 0.5
            missing = provider.array(position, f"{field}__data_missing") > 0.5
            values[row] = value
            usable[row] = available & ~missing & np.isfinite(value)
        matrices[field], usable_matrices[field] = values, usable
    output = np.zeros((rows, len(SECTOR_FEATURES)), dtype=np.float32)
    available = np.zeros_like(output, dtype=bool)
    industry_counts: list[int] = []
    for day, chosen in enumerate(representatives):
        start, stop = day * 240, (day + 1) * 240
        selected = np.asarray([local[p] for p in chosen.values()], dtype=np.int32)
        industry_counts.append(len(selected))
        if not len(selected):
            continue
        for source_index, field in enumerate(SECTOR_SOURCE_FIELDS):
            block = matrices[field][selected, start:stop].astype(np.float64)
            usable = usable_matrices[field][selected, start:stop]
            block[~usable] = np.nan
            with np.errstate(all="ignore"):
                median = np.nanmedian(block, axis=0)
                q25 = np.nanquantile(block, 0.25, axis=0)
                q75 = np.nanquantile(block, 0.75, axis=0)
            for offset, value in enumerate((median, q75 - q25)):
                column = source_index * 2 + offset
                good = np.isfinite(value) & (usable.sum(axis=0) >= 3)
                output[start:stop, column] = np.where(good, value, 0.0).astype(np.float32)
                available[start:stop, column] = good
    return output, available, {
        "session_count": int(len(day_starts)),
        "representative_symbol_union": int(len(positions)),
        "industry_count_min": int(min(industry_counts)),
        "industry_count_median": float(np.median(industry_counts)),
        "industry_count_max": int(max(industry_counts)),
        "construction": "one active PIT representative per effective-dated known industry; median/IQR across unique industries",
    }


def build_overlay(*, provider_root: Path, etf_root: Path, output_root: Path) -> Path:
    provider = _Provider(provider_root)
    calendar = provider.calendar
    if calendar.min() < pd.Timestamp(SOURCE_START) or calendar.max() >= pd.Timestamp(SOURCE_END_EXCLUSIVE):
        raise MarketFeatureRebuildError("provider crossed bounded research window")
    target = output_root.resolve()
    if target.exists():
        manifest = target / "manifest.json"
        if not manifest.is_file():
            raise MarketFeatureRebuildError("overlay exists without manifest")
        return manifest
    etf_parts, etf_available, sources = [], [], []
    for code in ETF_CODES:
        values, available, source = _etf_features(_etf_path(etf_root, code), code, calendar)
        etf_parts.append(values); etf_available.append(available); sources.append(source)
    sector, sector_available, sector_audit = _industry_features(provider)
    values = np.concatenate((*etf_parts, sector), axis=1).astype(np.float32)
    available = np.concatenate((*etf_available, sector_available), axis=1).astype(bool)
    missing = ~available
    values[missing] = 0.0
    if values.shape != (len(calendar), len(OVERLAY_FEATURES)) or not np.isfinite(values).all():
        raise MarketFeatureRebuildError("overlay geometry or finiteness drift")
    staging = target.parent / f".{target.name}.staging-{uuid.uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=False)
    files = [
        _write_npy(staging / "calendar_ns.npy", calendar.to_numpy(dtype="datetime64[ns]").astype(np.int64)),
        _write_npy(staging / "context.npy", values),
        _write_npy(staging / "available.npy", available),
        _write_npy(staging / "missing.npy", missing),
    ]
    manifest = {
        "schema_version": "absolute_return_market_feature_overlay_v1",
        "experiment_id": EXPERIMENT_ID,
        "decision": "PASS_RESEARCH_ETF_AND_PIT_INDUSTRY_OVERLAY",
        "source_role": "research_only_not_production",
        "provider_catalog_sha256": _sha256(provider.root / "_courage_strict_v1_qlib_catalog.json"),
        "etf_sources": sources,
        "opening_auction_policy": OPENING_AUCTION_POLICY_VERSION,
        "feature_ready_rule": "merged_minute_window_end_plus_one_minute",
        "features": list(OVERLAY_FEATURES),
        "etf_features": list(ETF_FEATURES),
        "sector_features": list(SECTOR_FEATURES),
        "sector_audit": sector_audit,
        "coverage": {name: float(available[:, i].mean()) for i, name in enumerate(OVERLAY_FEATURES)},
        "calendar_rows": int(len(calendar)),
        "calendar_start": str(calendar.min()),
        "calendar_end_inclusive": str(calendar.max()),
        "read_end_exclusive": SOURCE_END_EXCLUSIVE,
        "files": files,
        "april_2026_or_later_read": False,
        "training_executed": False,
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, target)
    return target / "manifest.json"


__all__ = ["ETF_FEATURES", "EXPERIMENT_ID", "OVERLAY_FEATURES", "SECTOR_FEATURES", "build_overlay"]
