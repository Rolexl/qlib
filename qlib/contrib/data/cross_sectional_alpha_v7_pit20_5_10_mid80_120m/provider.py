"""Hybrid immutable provider: accepted V5 bins plus V7-only stock supplements."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.feature_kernels import (
    STOCK_FEATURES,
    build_slow_context_v1,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.source_kernels import (
    load_symbol_source_v2,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.provider import SourceSemanticsV2MinuteProvider, sha256_file


DYNAMIC = (
    "stock_ret_1", "stock_ret_5", "stock_vwap_bias_20", "stock_high_low_range_20",
    "stock_realized_vol_20", "stock_volume_ratio_20", "stock_amount_ratio_20",
)
SLOW_STORED = ("daily_ret_5", "daily_ma20_bias", "daily_vol_20", "market_cap_log")
FIELDS = (
    *(item for feature in DYNAMIC for item in (feature, f"{feature}__available", f"{feature}__data_missing")),
    *(item for feature in SLOW_STORED for item in (feature, f"{feature}__available", f"{feature}__data_missing")),
    "industry_id", "industry_known",
)
STOCK_INDEX = {name: index for index, name in enumerate(STOCK_FEATURES)}


class V7ProviderError(RuntimeError):
    pass


class _DailyRepeatedArray:
    """Array-like daily identity without allocating a 58k-row copy."""

    def __init__(self, daily: np.ndarray, length: int) -> None:
        self.daily = np.asarray(daily, dtype=np.float32)
        self.length = int(length)

    def __getitem__(self, key: object) -> np.ndarray | np.float32:
        index = np.arange(self.length, dtype=np.int64)[key] // 240
        return self.daily[index]


def _canonical(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def build_supplement(
    *, root: Path, membership_path: Path, output_root: Path, base_catalog_sha256: str
) -> Path:
    root = root.resolve(); output_root = output_root.resolve()
    membership_sha256 = sha256_file(membership_path)
    if output_root.exists():
        manifest = output_root / "manifest.json"
        if not manifest.is_file():
            raise V7ProviderError("unaccepted supplement root exists")
        value = json.loads(manifest.read_text(encoding="utf-8"))
        if (
            value.get("decision") != "PASS_V7_SOURCE_SEMANTICS_V2_SUPPLEMENT"
            or value.get("base_catalog_sha256") != base_catalog_sha256
            or value.get("membership_sha256") != membership_sha256
        ):
            raise V7ProviderError("existing supplement identity drift")
        for item in value.get("records", ()):
            path = output_root / str(item["path"])
            if not path.is_file() or path.stat().st_size != int(item["bytes"]) or sha256_file(path) != item["sha256"]:
                raise V7ProviderError(f"existing supplement file drift: {path}")
        return manifest
    base = SourceSemanticsV2MinuteProvider(root / "data/absolute_return_direct_v1/qlib_provider_source_semantics_v2", expected_catalog_sha256=base_catalog_sha256)
    membership = pd.read_parquet(membership_path)
    symbols = sorted(membership["instrument"].astype(str).unique())
    missing = sorted(set(symbols) - set(base.symbols))
    if not missing:
        raise V7ProviderError("V7 supplement unexpectedly empty")

    axis = pd.read_parquet(root / "data/absolute_return_direct_v1/source/official_axis/official_minute_axis.parquet")
    axis = axis.loc[axis["exchange"].eq("SSE") & axis["is_official_open_minute"].eq(True)].sort_values(["session_date", "minute_slot"], kind="mergesort").reset_index(drop=True)
    axis["global_minute_offset"] = np.arange(len(axis), dtype=np.int64)
    for column in ("minute_window_start", "minute_window_end", "feature_ready_time"):
        axis[column] = pd.to_datetime(axis[column], utc=True).dt.tz_convert("Asia/Shanghai")
    sessions = pd.DatetimeIndex(pd.to_datetime(axis["session_date"]).dt.normalize().unique())
    starts = np.arange(0, len(axis), 240, dtype=np.int64)
    if len(axis) != len(base.calendar) or len(starts) != len(sessions):
        raise V7ProviderError("supplement axis/base geometry drift")
    vocabulary = json.loads((base.root / "industry_vocabulary.json").read_text(encoding="utf-8"))
    daily_industry = pd.read_parquet(root / "data/absolute_return_direct_v1/source/daily_industry/daily_industry.parquet", columns=["instrument", "session_date", "industry_code", "industry_known"])
    daily_industry["session_date"] = pd.to_datetime(daily_industry["session_date"]).dt.normalize()
    industry_lookup = {(str(row.instrument), pd.Timestamp(row.session_date)): int(vocabulary.get(str(row.industry_code), 0)) if bool(row.industry_known) else 0 for row in daily_industry.itertuples(index=False) if str(row.instrument) in set(missing)}

    status = pd.read_parquet(root / "artifacts/absolute_return_pit_10_15_v1/source_semantics_v2/effective_dated_status_v2_preapril.parquet")
    status_by_symbol = {str(symbol): group.copy() for symbol, group in status.groupby("instrument", sort=False)}
    actions = pd.read_parquet(root / "data/absolute_return_direct_v1/source/accepted_actions/accepted_effective_dated_corporate_actions.parquet")
    quarantines = pd.read_parquet(root / "data/absolute_return_direct_v1/source/quarantined_actions/quarantined_factor_changes.parquet")
    normalized_daily = pd.read_parquet(root / "data/absolute_return_direct_v1/source/normalized_daily/normalized_daily.parquet")
    date_start = {pd.Timestamp(date): int(start) for date, start in zip(sessions, starts, strict=True)}
    identity = json.loads((root / "data/absolute_return_direct_v1/source/minute_snapshot/_source_identity_manifest.json").read_text(encoding="utf-8"))
    legacy = {Path(item["relative_path"]).stem: item for item in identity["files"]}
    bounded_manifest = json.loads(Path("/data1/lxl/workspace/datasets/.tmp/dataset/xianyu/bounded_research_202406_202606_v1/_research_bounded_source_manifest.json").read_text(encoding="utf-8"))
    bounded = {str(item["symbol"]): item for item in bounded_manifest["files"]}
    bounded_root = Path("/data1/lxl/workspace/datasets/.tmp/dataset/xianyu/bounded_research_202406_202606_v1/stock_1min")
    relocation = root / "data/absolute_return_direct_v1/source/minute_snapshot/stock_1min"

    staging = output_root.parent / f".{output_root.name}.staging-{uuid.uuid4().hex}"
    staging.mkdir(parents=True)
    records = []
    for completed, symbol in enumerate(missing, start=1):
        if symbol in bounded:
            item = dict(bounded[symbol]); item["absolute_path"] = str((bounded_root / f"{symbol}.parquet").resolve())
        else:
            item = dict(legacy[symbol]); item["absolute_path"] = str((relocation / item["relative_path"]).resolve())
        event_dates = pd.to_datetime(actions.loc[actions["instrument"].eq(symbol), "ex_date"]).dt.normalize()
        quarantine_dates = pd.to_datetime(quarantines.loc[quarantines["instrument"].eq(symbol), "factor_change_date"]).dt.normalize()
        event_offsets = np.array(sorted({date_start[date] for date in pd.concat([event_dates, quarantine_dates]) if date in date_start}), dtype=np.int64)
        quarantine_offsets = np.array(sorted({date_start[date] for date in quarantine_dates if date in date_start}), dtype=np.int64)
        values, available, missing_mask, _ = load_symbol_source_v2(symbol=symbol, item=item, axis=axis, status=status_by_symbol.get(symbol, status.iloc[0:0]), event_offsets=event_offsets, quarantine_offsets=quarantine_offsets, start="2025-04-01", end="2026-04-01")
        matrix = np.zeros((len(FIELDS), len(axis)), dtype=np.float32)
        for feature_index, feature in enumerate(DYNAMIC):
            base_row = 3 * feature_index
            if feature.startswith("stock_"):
                source_index = STOCK_INDEX[feature]
                matrix[base_row] = values[:, source_index]
                matrix[base_row + 1] = available[:, source_index]
                matrix[base_row + 2] = missing_mask[:, source_index]
        symbol_membership = membership.loc[membership["instrument"].astype(str).eq(symbol), ["instrument", "session_date", "turnover_mean_20_percent"]].rename(columns={"session_date": "signal_date", "turnover_mean_20_percent": "turnover_mean_60_percent"}).copy()
        symbol_membership["strict_T_minus_1"] = True
        slow = build_slow_context_v1(
            membership=symbol_membership,
            daily=normalized_daily.loc[normalized_daily["instrument"].astype(str).eq(symbol)].copy(),
            official_dates=sessions,
            actions=actions.loc[actions["instrument"].eq(symbol)].copy(),
            quarantined_actions=quarantines.loc[quarantines["instrument"].eq(symbol)].copy(),
        )
        for row in slow.itertuples(index=False):
            session_index = int(sessions.get_loc(pd.Timestamp(row.signal_date)))
            start = int(starts[session_index])
            for feature in SLOW_STORED:
                base_row = FIELDS.index(feature)
                matrix[base_row, start : start + 240] = float(getattr(row, feature))
                matrix[base_row + 1, start : start + 240] = float(getattr(row, f"{feature}__available"))
                matrix[base_row + 2, start : start + 240] = float(getattr(row, f"{feature}__data_missing"))
        industry_row = FIELDS.index("industry_id")
        known_row = FIELDS.index("industry_known")
        for date, start in zip(sessions, starts, strict=True):
            code = industry_lookup.get((symbol, date), 0)
            matrix[industry_row, start : start + 240] = code
            matrix[known_row, start : start + 240] = float(code > 0)
        path = staging / f"{symbol}.npy"
        np.save(path, matrix, allow_pickle=False)
        records.append({"symbol": symbol, "path": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
        if completed % 25 == 0 or completed == len(missing):
            print(f"V7 feature supplement {completed}/{len(missing)}", flush=True)
    manifest = {
        "schema_version": "cross_sectional_alpha_v7_hybrid_provider_supplement_v1", "decision": "PASS_V7_SOURCE_SEMANTICS_V2_SUPPLEMENT",
        "base_catalog_sha256": base_catalog_sha256, "membership_sha256": membership_sha256,
        "fields": list(FIELDS), "calendar_rows": len(axis), "symbols": missing,
        "records": records, "april_or_later_read": False, "model_training_executed": False,
    }
    (staging / "manifest.json").write_bytes(_canonical(manifest)); output_root.parent.mkdir(parents=True, exist_ok=True); os.replace(staging, output_root)
    return output_root / "manifest.json"


class V7HybridProvider:
    def __init__(self, *, root: Path, symbols: list[str], base_catalog_sha256: str, supplement_root: Path) -> None:
        self.base = SourceSemanticsV2MinuteProvider(root / "data/absolute_return_direct_v1/qlib_provider_source_semantics_v2", expected_catalog_sha256=base_catalog_sha256)
        self.calendar = self.base.calendar; self.symbols = tuple(symbols); self.symbol_to_position = {symbol: index for index, symbol in enumerate(self.symbols)}
        self.base_position = {symbol: self.base.symbol_to_position[symbol] for symbol in self.symbols if symbol in self.base.symbol_to_position}
        self.supplement_root = supplement_root.resolve(); self.manifest = json.loads((self.supplement_root / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("decision") != "PASS_V7_SOURCE_SEMANTICS_V2_SUPPLEMENT" or self.manifest.get("base_catalog_sha256") != base_catalog_sha256 or tuple(self.manifest.get("fields", ())) != FIELDS:
            raise V7ProviderError("supplement manifest drift")
        for item in self.manifest.get("records", ()):
            path = self.supplement_root / str(item["path"])
            # Full byte verification is performed once by ``build_supplement``.
            # Dataset construction happens independently on every DDP rank, so
            # repeating a multi-GB digest here would multiply startup I/O by 8.
            if not path.is_file() or path.stat().st_size != int(item["bytes"]):
                raise V7ProviderError(f"supplement file drift: {path}")
        self.catalog_sha256 = sha256_file(self.supplement_root / "manifest.json")
        self.catalog = {"coverage": {"industry_vocabulary": int(self.base.catalog["coverage"]["industry_vocabulary"]), "calendar_rows": len(self.calendar), "instruments": len(self.symbols)}}
        self.field_index = {field: index for index, field in enumerate(FIELDS)}; self._supplement_cache: dict[str, np.ndarray] = {}
        self._base_daily_identity_cache: dict[tuple[str, str], _DailyRepeatedArray] = {}
        self._minute_slot = np.tile(np.arange(240, dtype=np.float32), len(self.calendar) // 240)
        self._session_id = (self._minute_slot >= 120).astype(np.float32)

    def array(self, position: int, field: str) -> np.ndarray:
        symbol = self.symbols[int(position)]
        if symbol in self.base_position:
            if field in {"industry_id", "industry_known"}:
                key = (symbol, field)
                value = self._base_daily_identity_cache.get(key)
                if value is None:
                    source = np.asarray(self.base.array(self.base_position[symbol], field), dtype=np.float32)
                    value = _DailyRepeatedArray(source[::240], len(source))
                    self._base_daily_identity_cache[key] = value
                return value
            return self.base.array(self.base_position[symbol], field)
        if field == "minute_slot":
            return self._minute_slot
        if field == "session_id":
            return self._session_id
        if field == "signal_legal":
            return self.base.array(0, field)
        if field not in self.field_index:
            raise V7ProviderError(f"supplement field unavailable: {field}")
        matrix = self._supplement_cache.get(symbol)
        if matrix is None:
            matrix = np.load(self.supplement_root / f"{symbol}.npy", mmap_mode="r"); self._supplement_cache[symbol] = matrix
        return matrix[self.field_index[field]]


__all__ = ["DYNAMIC", "FIELDS", "V7HybridProvider", "V7ProviderError", "build_supplement"]
