"""Build a sequence-ready Qlib provider with V2 source semantics.

The builder is deliberately copy-on-write: unchanged V1 provider files are
hard-linked into a new immutable tree, while raw OHLCVA and dynamic feature
bins are rebuilt from the accepted source bytes.  Labels, membership and slow
features are never recomputed.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c2_identity_v1 import (
    sha256_file_v1,
)
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c4_features_v1 import (
    DYNAMIC_FEATURES,
    SECTOR_FEATURES,
    STOCK_FEATURES,
    compute_sector_features_day_v1,
    compute_stock_features_v1,
)
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c4_golden_v1 import (
    _minute_record_map,
)
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c4_sequence_v1 import (
    _axis_frame,
    _industry_code_map,
)
from qlib.contrib.data.absolute_return_direct_v1.source_semantics_v2 import (
    OPENING_AUCTION_POLICY_VERSION,
    SUSPENSION_SEMANTICS_VERSION,
    correct_effective_dated_status_v2,
)


class CourageFeatureSequenceV2Error(RuntimeError):
    """Raised when V2 materialization cannot preserve the frozen comparison."""


RAW_FIELDS = ("open", "high", "low", "close", "volume", "amount")
LABEL_PREFIXES = (
    "label_return_",
    "label_valid_",
    "label_target_end_index_",
    "label_available_index_",
)
_WORKER_STATE: dict[str, Any] = {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode()


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CourageFeatureSequenceV2Error(f"JSON object required: {path}")
    return value


def _qlib_symbol(symbol: str) -> str:
    code, exchange = symbol.split(".")
    if exchange not in {"SH", "SZ"} or len(code) != 6:
        raise CourageFeatureSequenceV2Error(f"invalid symbol: {symbol}")
    return f"{exchange}{code}".lower()


def _array(path: Path, length: int) -> np.memmap:
    expected = (length + 1) * 4
    if not path.is_file() or path.stat().st_size != expected:
        raise CourageFeatureSequenceV2Error(f"invalid Qlib bin: {path}")
    return np.memmap(path, dtype="<f4", mode="r", offset=4, shape=(length,))


def _write_bin(path: Path, values: np.ndarray) -> dict[str, Any]:
    payload = np.empty(len(values) + 1, dtype="<f4")
    payload[0] = 0.0
    payload[1:] = np.asarray(values, dtype="<f4")
    temporary = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex}"
    with temporary.open("xb") as stream:
        payload.tofile(stream)
        stream.flush()
    os.replace(temporary, path)
    observed = np.fromfile(path, dtype="<f4")
    if not np.array_equal(observed.view("u4"), payload.view("u4")):
        raise CourageFeatureSequenceV2Error(f"bin readback mismatch: {path}")
    return {
        "bytes": path.stat().st_size,
        "rows": int(len(values)),
        "sha256": _sha256(path),
    }


def _merge_opening_auction_vectorized(bars: pd.DataFrame) -> pd.DataFrame:
    """Vectorized equivalent of the accepted V2 auction transform."""

    frame = bars.copy()
    if {"trade_date", "trade_time"} - set(frame.columns):
        frame = frame.reset_index(drop=False)
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.normalize()
    frame["trade_time"] = pd.to_datetime(frame["trade_time"])
    if frame["trade_time"].isna().any() or frame["trade_time"].duplicated().any():
        raise CourageFeatureSequenceV2Error("invalid or duplicate minute timestamps")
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
        raise CourageFeatureSequenceV2Error(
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
        raise CourageFeatureSequenceV2Error("merged session cardinality drift")
    return result.reset_index(drop=True)


def _hardlink_tree(source: Path, target: Path) -> None:
    if target.exists():
        raise CourageFeatureSequenceV2Error(f"output already exists: {target}")
    target.mkdir(parents=True)
    for directory, names, files in os.walk(source):
        relative = Path(directory).relative_to(source)
        destination = target / relative
        destination.mkdir(exist_ok=True)
        for name in names:
            (destination / name).mkdir(exist_ok=True)
        for name in files:
            if name == "_courage_strict_v1_qlib_catalog.json":
                continue
            os.link(Path(directory) / name, destination / name)


def _load_symbol_v2(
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
    if source.is_symlink() or sha256_file_v1(source) != item["sha256"]:
        raise CourageFeatureSequenceV2Error(f"minute source drift: {symbol}")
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
        raise CourageFeatureSequenceV2Error(f"minute source symbol drift: {symbol}")
    if bars.empty:
        merged = bars
    else:
        merged = _merge_opening_auction_vectorized(bars)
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
        raise CourageFeatureSequenceV2Error(f"duplicate official slots: {symbol}")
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


def _load_worker_v2(
    item: tuple[int, str],
) -> tuple[
    int,
    str,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, np.ndarray] | None,
]:
    """Fork worker using read-only parent state to avoid GIL serialization."""

    index, symbol = item
    state = _WORKER_STATE
    value, available, missing, raw = _load_symbol_v2(
        symbol=symbol,
        item=state["minute_records"][symbol],
        axis=state["axis"],
        status=state["status_by_symbol"].get(symbol, state["empty_status"]),
        event_offsets=state["events"][symbol],
        quarantine_offsets=state["quarantines"][symbol],
        start=state["start"],
        end=state["end"],
    )
    return (
        index,
        symbol,
        value,
        available,
        missing,
        raw if symbol in state["provider_set"] else None,
    )


def build_source_semantics_v2_provider(
    *,
    project_root: Path,
    output_root: Path,
    workers: int = 64,
) -> dict[str, Any]:
    root = project_root.resolve()
    output_root = output_root.resolve()
    base = root / "data/absolute_return_direct_v1/qlib_provider"
    base_catalog_path = base / "_courage_strict_v1_qlib_catalog.json"
    base_catalog_sha = _sha256(base_catalog_path)
    base_catalog = _read_json(base_catalog_path)
    if base_catalog.get("decision") != "PASS_V1_QLIB_MATERIALIZATION_AND_PARITY":
        raise CourageFeatureSequenceV2Error("base provider is not accepted V1")
    semantics_manifest_path = (
        root
        / "artifacts/absolute_return_pit_10_15_v1/source_semantics_v2/_source_semantics_v2_manifest.json"
    )
    semantics_manifest = _read_json(semantics_manifest_path)
    if semantics_manifest.get("decision") != (
        "PASS_V2_PARITY_FEATURE_REBUILD_REQUIRED_LABEL_REBUILD_NOT_REQUIRED"
    ):
        raise CourageFeatureSequenceV2Error("V2 parity decision missing")

    sequence_config = _read_json(
        root / "examples/absolute_return_direct_v1/configs/runtime/sequence.json"
    )
    inputs = {
        name: Path(item["path"]).resolve()
        for name, item in sequence_config["inputs"].items()
    }
    axis = _axis_frame(inputs["official_axis"], **sequence_config["source_interval"])
    length = len(axis)
    scope = pd.read_parquet(inputs["mainboard_scope"])
    symbols = sorted(scope["instrument"].astype(str).unique())
    if len(symbols) != 3214:
        raise CourageFeatureSequenceV2Error("mainboard coverage drift")
    provider_symbols = [
        f"{line[2:8]}.{line[:2]}"
        for line in (base / "instruments/all.txt").read_text().splitlines()
        if line
    ]
    if len(provider_symbols) != int(base_catalog["coverage"]["instruments"]):
        raise CourageFeatureSequenceV2Error("provider symbol coverage drift")

    identity = _read_json(inputs["source_identity_manifest"])
    minute_records = _minute_record_map(identity)
    if set(symbols) - set(minute_records):
        raise CourageFeatureSequenceV2Error("minute source coverage missing")
    status = pd.read_parquet(inputs["normalized_status"])
    status = correct_effective_dated_status_v2(status)
    status = status.loc[status["instrument"].isin(symbols)].copy()
    status_by_symbol = {
        symbol: frame.copy()
        for symbol, frame in status.groupby("instrument", sort=True)
    }
    empty_status = status.iloc[0:0].copy()
    actions = pd.read_parquet(inputs["accepted_actions"])
    quarantine = pd.read_parquet(inputs["quarantined_actions"])
    date_start = {
        pd.Timestamp(date): int(frame["global_minute_offset"].iloc[0])
        for date, frame in axis.groupby("session_date", sort=True)
    }
    events: dict[str, np.ndarray] = {}
    quarantines: dict[str, np.ndarray] = {}
    for symbol in symbols:
        action_dates = pd.to_datetime(
            actions.loc[actions["instrument"].eq(symbol), "ex_date"]
        ).dt.normalize()
        quarantine_dates = pd.to_datetime(
            quarantine.loc[
                quarantine["instrument"].eq(symbol), "factor_change_date"
            ]
        ).dt.normalize()
        accepted_offsets = [date_start[date] for date in action_dates if date in date_start]
        quarantine_offsets = [
            date_start[date] for date in quarantine_dates if date in date_start
        ]
        events[symbol] = np.array(
            sorted(set(accepted_offsets + quarantine_offsets)), dtype=np.int64
        )
        quarantines[symbol] = np.array(quarantine_offsets, dtype=np.int64)

    stock_values = np.zeros((len(symbols), length, len(STOCK_FEATURES)), dtype=np.float32)
    stock_available = np.zeros_like(stock_values, dtype=bool)
    stock_missing = np.zeros_like(stock_values, dtype=bool)
    raw_by_selected: dict[str, dict[str, np.ndarray]] = {}
    provider_set = set(provider_symbols)

    global _WORKER_STATE
    _WORKER_STATE = {
        "minute_records": minute_records,
        "axis": axis,
        "status_by_symbol": status_by_symbol,
        "empty_status": empty_status,
        "events": events,
        "quarantines": quarantines,
        "start": sequence_config["source_interval"]["start"],
        "end": sequence_config["source_interval"]["end"],
        "provider_set": provider_set,
    }
    context = mp.get_context("fork")
    with context.Pool(processes=int(workers)) as pool:
        results = pool.imap(_load_worker_v2, enumerate(symbols), chunksize=1)
        for completed, result in enumerate(results, start=1):
            index, symbol, value, available, missing, raw = result
            stock_values[index] = value
            stock_available[index] = available
            stock_missing[index] = missing
            if raw is not None:
                raw_by_selected[symbol] = raw
            if completed % 250 == 0 or completed == len(symbols):
                print(f"V2 stock features {completed}/{len(symbols)}", flush=True)
    _WORKER_STATE = {}

    industry = pd.read_parquet(inputs["daily_industry"])
    industry["session_date"] = pd.to_datetime(industry["session_date"]).dt.normalize()
    industry = industry.loc[
        industry["instrument"].isin(symbols)
        & industry["session_date"].isin(axis["session_date"].unique())
    ]
    industry_lookup = _industry_code_map(industry)
    scope_indexed = scope.set_index("instrument").reindex(symbols)
    list_date = pd.to_datetime(scope_indexed["list_date"]).to_numpy(dtype="datetime64[D]")
    delist_date = pd.to_datetime(scope_indexed["delist_date"]).to_numpy(dtype="datetime64[D]")
    sector_by_date: dict[pd.Timestamp, dict[str, tuple[np.ndarray, ...]]] = {}
    for completed, date in enumerate(sorted(date_start), start=1):
        day = np.datetime64(date.date())
        active = (list_date <= day) & (np.isnat(delist_date) | (delist_date >= day))
        codes = np.array(
            [industry_lookup.get((symbol, date), None) for symbol in symbols],
            dtype=object,
        )
        offset = date_start[date]
        sector_by_date[date] = compute_sector_features_day_v1(
            stock_values=stock_values[:, offset : offset + 240],
            stock_available=stock_available[:, offset : offset + 240],
            stock_missing=stock_missing[:, offset : offset + 240],
            sector_codes=codes,
            active_symbols=active,
            minimum_coverage=float(sequence_config["sector_gate"]["minimum_coverage"]),
            minimum_valid_count=int(sequence_config["sector_gate"]["minimum_valid_count"]),
        )
        if completed % 40 == 0 or completed == len(date_start):
            print(f"V2 sector states {completed}/{len(date_start)}", flush=True)

    staging = output_root.parent / f".{output_root.name}.staging-{uuid.uuid4().hex}"
    _hardlink_tree(base, staging)
    record_map = {str(item["path"]): dict(item) for item in base_catalog["files"]}
    symbol_index = {symbol: index for index, symbol in enumerate(symbols)}
    selected_industry = _industry_code_map(
        industry.loc[industry["instrument"].isin(provider_symbols)]
    )
    changed_files = 0
    unchanged_files = 0
    changed_cells_by_field: dict[str, int] = {}

    def replace_if_changed(symbol: str, field: str, values: np.ndarray) -> None:
        nonlocal changed_files, unchanged_files
        relative = f"features/{_qlib_symbol(symbol)}/{field.lower()}.1min.bin"
        destination = staging / relative
        old = _array(base / relative, length)
        new = np.asarray(values, dtype=np.float32)
        changed = old.view("u4") != new.view("u4")
        count = int(changed.sum())
        if count == 0:
            unchanged_files += 1
            return
        details = _write_bin(destination, new)
        record = record_map[relative]
        record.update(details)
        record_map[relative] = record
        changed_files += 1
        changed_cells_by_field[field] = changed_cells_by_field.get(field, 0) + count

    for completed, symbol in enumerate(provider_symbols, start=1):
        index = symbol_index[symbol]
        values = np.zeros((length, len(DYNAMIC_FEATURES)), dtype=np.float32)
        available = np.zeros_like(values, dtype=bool)
        missing = np.zeros_like(values, dtype=bool)
        values[:, : len(STOCK_FEATURES)] = stock_values[index]
        available[:, : len(STOCK_FEATURES)] = stock_available[index]
        missing[:, : len(STOCK_FEATURES)] = stock_missing[index]
        for date, start_offset in date_start.items():
            code = selected_industry.get((symbol, date), None)
            state = sector_by_date[date].get(code) if code is not None else None
            if state is None:
                continue
            output, output_available, output_missing, _ = state
            values[start_offset : start_offset + 240, len(STOCK_FEATURES) :] = output
            available[start_offset : start_offset + 240, len(STOCK_FEATURES) :] = output_available
            missing[start_offset : start_offset + 240, len(STOCK_FEATURES) :] = output_missing
        for position, feature in enumerate(DYNAMIC_FEATURES):
            usable = available[:, position] & ~missing[:, position]
            payload = np.where(usable, values[:, position], 0.0).astype(np.float32)
            replace_if_changed(symbol, feature, payload)
            replace_if_changed(symbol, f"{feature}__available", available[:, position].astype(np.float32))
            replace_if_changed(symbol, f"{feature}__data_missing", missing[:, position].astype(np.float32))
        raw = raw_by_selected[symbol]
        raw_valid = np.logical_and.reduce(
            [np.isfinite(raw[name]) for name in RAW_FIELDS]
        ) & np.logical_and.reduce([raw[name] > 0 for name in RAW_FIELDS])
        for field in RAW_FIELDS:
            replace_if_changed(symbol, field, raw[field].astype(np.float32))
        replace_if_changed(symbol, "bar_available", raw_valid.astype(np.float32))
        replace_if_changed(symbol, "bar_data_missing", (~raw_valid).astype(np.float32))
        if completed % 200 == 0 or completed == len(provider_symbols):
            print(f"V2 provider shards {completed}/{len(provider_symbols)}", flush=True)

    if _sha256(base_catalog_path) != base_catalog_sha:
        raise CourageFeatureSequenceV2Error("V1 provider was mutated")
    records = sorted(record_map.values(), key=lambda item: str(item["path"]))
    label_records_unchanged = all(
        record_map[str(item["path"])]["sha256"] == item["sha256"]
        for item in base_catalog["files"]
        if str(item.get("field", "")).startswith(LABEL_PREFIXES)
    )
    if not label_records_unchanged:
        raise CourageFeatureSequenceV2Error("label bytes changed")
    catalog = dict(base_catalog)
    catalog.update(
        {
            "schema_version": "courage_strict_source_semantics_v2_qlib_catalog_v1",
            "decision": "PASS_SOURCE_SEMANTICS_V2_FEATURE_SEQUENCE_MATERIALIZATION",
            "base_provider_catalog_sha256": base_catalog_sha,
            "source_semantics_manifest_sha256": _sha256(semantics_manifest_path),
            "suspension_semantics_version": SUSPENSION_SEMANTICS_VERSION,
            "opening_auction_policy_version": OPENING_AUCTION_POLICY_VERSION,
            "feature_sequence_rebuilt": True,
            "labels_rebuilt": False,
            "labels_byte_identical_to_v1": True,
            "slow_features_byte_identical_to_v1": True,
            "membership_byte_identical_to_v1": True,
            "changed_files": changed_files,
            "unchanged_candidate_files": unchanged_files,
            "changed_cells_by_field": dict(sorted(changed_cells_by_field.items())),
            "files": records,
            "file_set_sha256": _canonical_sha(records),
            "training_executed": False,
            "checkpoint_or_lookback_selection_executed": False,
        }
    )
    catalog_path = staging / "_courage_strict_v1_qlib_catalog.json"
    catalog_path.write_bytes(_canonical(catalog))
    output_root.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, output_root)
    return {
        "decision": catalog["decision"],
        "provider_root": str(output_root),
        "provider_catalog_sha256": _sha256(output_root / catalog_path.name),
        "changed_files": changed_files,
        "changed_cells_by_field": catalog["changed_cells_by_field"],
        "labels_byte_identical_to_v1": True,
    }
