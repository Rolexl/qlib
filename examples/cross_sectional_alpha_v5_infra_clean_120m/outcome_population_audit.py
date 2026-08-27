"""No-training outcome/population audit for the V5 clean-infrastructure route.

The audit deliberately starts from the signal-time C3 sample population and
does not let a future label status decide whether a signal exists.  It never
reads April 2026 or later, never trains a model, and never treats an observed
one-price limit-locked bar as executable.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from qlib.contrib.data.absolute_return_direct_v1.feature_sequence_source_semantics_v2 import (
    _merge_opening_auction_vectorized,
)


class OutcomePopulationAuditError(RuntimeError):
    """Raised when the bounded population audit cannot fail closed."""


EXPERIMENT_ID = "cross_sectional_alpha_v5_infra_clean_120m"
SCHEMA_VERSION = "cross_sectional_alpha_v5_outcome_population_audit_v1"
MANIFEST_SCHEMA = "cross_sectional_alpha_v5_outcome_population_audit_manifest_v1"

EXECUTION_STATES = (
    "NORMAL",
    "ENTRY_LIMIT_LOCKED",
    "TARGET_LIMIT_LOCKED",
    "ENTRY_MISSING_OR_INVALID",
    "TARGET_MISSING_OR_INVALID",
    "ENTRY_SUSPENDED",
    "TARGET_SUSPENDED",
    "CORPORATE_ACTION_CROSSING",
    "SEGMENT_CUTOFF",
)
EXECUTION_TO_CODE = {name: index for index, name in enumerate(EXECUTION_STATES)}

PERIOD_NAMES = ("train", "january", "february", "march")
PERIOD_TO_CODE = {name: index for index, name in enumerate(PERIOD_NAMES)}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode()


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex}"
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex}"
    temporary.write_bytes(canonical_json(value))
    os.replace(temporary, path)


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex}"
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _write_parquet_chunks(
    path: Path,
    frame: pd.DataFrame,
    columns: list[str],
    chunk_rows: int = 262_144,
) -> None:
    """Write a large frame without constructing one full-size Arrow copy."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex}"
    writer: pq.ParquetWriter | None = None
    try:
        for start in range(0, len(frame), chunk_rows):
            table = pa.Table.from_pandas(
                frame.iloc[start : start + chunk_rows].loc[:, columns],
                preserve_index=False,
            )
            if writer is None:
                writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
            writer.write_table(table, row_group_size=chunk_rows)
        if writer is None:
            table = pa.Table.from_pandas(frame.loc[:, columns], preserve_index=False)
            pq.write_table(table, temporary, compression="zstd")
        else:
            writer.close()
            writer = None
        os.replace(temporary, path)
    finally:
        if writer is not None:
            writer.close()
        if temporary.exists():
            temporary.unlink()


def _load_config(config_path: Path) -> tuple[dict[str, Any], Path, dict[str, Path]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        config.get("schema_version") != SCHEMA_VERSION
        or config.get("experiment_id") != EXPERIMENT_ID
        or config["scope"].get("april_or_later_read") is not False
        or config["scope"].get("end_exclusive") != "2026-04-01"
        or int(config["scope"].get("horizon_official_minutes", -1)) != 120
        or tuple(config["scope"]["periods"]) != PERIOD_NAMES
    ):
        raise OutcomePopulationAuditError("V5 audit contract drift")
    authority = config["authority"]
    if (
        authority.get("pre_april_read") is not True
        or authority.get("no_training_audit") is not True
    ):
        raise OutcomePopulationAuditError("bounded audit read authority is absent")
    forbidden = (
        "feature_or_sequence_materialization",
        "model_training",
        "checkpoint_selection",
        "april_or_later_read",
        "strategy",
        "backtest",
        "trading",
        "remote_push",
    )
    if any(authority.get(key) is not False for key in forbidden):
        raise OutcomePopulationAuditError("forbidden authority became active")
    root = Path(config["roots"]["project_root"]).resolve()
    expected_config = (
        root / "examples" / EXPERIMENT_ID / "outcome_population_audit_contract.json"
    )
    if config_path.resolve() != expected_config:
        raise OutcomePopulationAuditError("config path drift")
    inputs: dict[str, Path] = {}
    for label, identity in config["inputs"].items():
        path = (root / identity["path"]).resolve()
        if not path.is_file() or sha256_file(path) != identity["sha256"]:
            raise OutcomePopulationAuditError(f"input identity drift: {label}")
        inputs[label] = path
    return config, root, inputs


def _raw_axis_arrays(
    raw_path: Path,
    axis: pd.DataFrame,
    expected_sha256: str,
    expected_symbol: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read accepted raw bytes, apply V2 auction semantics, and align to the axis."""

    if not raw_path.is_file() or sha256_file(raw_path) != expected_sha256:
        raise OutcomePopulationAuditError(f"raw source identity drift: {raw_path}")
    bars = (
        pq.read_table(
            raw_path,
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
                ("trade_date", ">=", pd.Timestamp("2025-04-01")),
                ("trade_date", "<", pd.Timestamp("2026-04-01")),
            ],
        )
        .to_pandas()
        .reset_index(drop=False)
    )
    if not bars.empty and bars["ts_code"].astype(str).ne(expected_symbol).any():
        raise OutcomePopulationAuditError(f"raw source symbol drift: {raw_path}")
    source_rows = len(bars)
    minimum_trade_date = (
        str(pd.to_datetime(bars["trade_date"]).min().date()) if source_rows else None
    )
    maximum_trade_date = (
        str(pd.to_datetime(bars["trade_date"]).max().date()) if source_rows else None
    )
    merged = _merge_opening_auction_vectorized(bars) if not bars.empty else bars
    length = len(axis)
    result = {
        field: np.full(length, np.nan, dtype=np.float64)
        for field in ("open", "high", "low", "close", "volume", "amount")
    }
    if merged.empty:
        return result, {
            "predicate_source_rows": source_rows,
            "merged_official_rows": 0,
            "aligned_official_rows": 0,
            "minimum_trade_date": minimum_trade_date,
            "maximum_trade_date": maximum_trade_date,
        }
    lookup = pd.Series(
        np.arange(length, dtype=np.int64),
        index=axis["minute_window_end"].dt.tz_localize(None).astype("int64"),
    )
    timestamps = pd.to_datetime(merged["trade_time"], errors="coerce")
    offsets = timestamps.astype("int64").map(lookup)
    selected = offsets.notna()
    indices = offsets.loc[selected].to_numpy(dtype=np.int64)
    if len(np.unique(indices)) != len(indices):
        raise OutcomePopulationAuditError(f"duplicate official raw slots: {raw_path}")
    subset = merged.loc[selected]
    for field, source in (
        ("open", "open"),
        ("high", "high"),
        ("low", "low"),
        ("close", "close"),
        ("volume", "vol"),
        ("amount", "amount"),
    ):
        result[field][indices] = pd.to_numeric(
            subset[source], errors="coerce"
        ).to_numpy(dtype=np.float64)
    return result, {
        "predicate_source_rows": source_rows,
        "merged_official_rows": len(merged),
        "aligned_official_rows": int(selected.sum()),
        "minimum_trade_date": minimum_trade_date,
        "maximum_trade_date": maximum_trade_date,
    }


def _provider_raw_arrays(
    provider_root: Path,
    qlib_symbol: str,
    length: int,
    records: dict[str, dict[str, Any]],
) -> dict[str, np.ndarray]:
    """Read and authenticate corrected-provider raw fields."""

    result: dict[str, np.ndarray] = {}
    for field in ("open", "high", "low", "close", "volume", "amount"):
        relative = f"features/{qlib_symbol}/{field}.1min.bin"
        record = records.get(relative)
        path = provider_root / relative
        expected_bytes = (length + 1) * np.dtype("<f4").itemsize
        if (
            record is None
            or not path.is_file()
            or int(record.get("bytes", -1)) != expected_bytes
            or path.stat().st_size != expected_bytes
            or sha256_file(path) != record.get("sha256")
        ):
            raise OutcomePopulationAuditError(
                f"corrected-provider raw identity drift: {relative}"
            )
        result[field] = np.memmap(
            path, dtype="<f4", mode="r", offset=4, shape=(length,)
        )
    return result


def _provider_raw_parity(
    raw: dict[str, np.ndarray], provider: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Prove exact float32 parity wherever the corrected provider is finite."""

    finite_cells = 0
    mismatches = 0
    maximum_absolute_delta = 0.0
    by_field: dict[str, dict[str, Any]] = {}
    for field in ("open", "high", "low", "close", "volume", "amount"):
        provider_value = np.asarray(provider[field], dtype=np.float32)
        raw_value = np.asarray(raw[field], dtype=np.float32)
        finite = np.isfinite(provider_value)
        mismatch = finite & (
            ~np.isfinite(raw_value)
            | (provider_value.view(np.uint32) != raw_value.view(np.uint32))
        )
        delta = np.abs(
            provider_value[finite].astype(np.float64)
            - raw_value[finite].astype(np.float64)
        )
        field_maximum = float(np.nanmax(delta)) if len(delta) else 0.0
        field_result = {
            "finite_provider_cells": int(finite.sum()),
            "float32_bit_mismatches": int(mismatch.sum()),
            "maximum_absolute_delta": field_maximum,
        }
        by_field[field] = field_result
        finite_cells += field_result["finite_provider_cells"]
        mismatches += field_result["float32_bit_mismatches"]
        maximum_absolute_delta = max(maximum_absolute_delta, field_maximum)
    return {
        "finite_provider_cells": finite_cells,
        "float32_bit_mismatches": mismatches,
        "maximum_absolute_delta": maximum_absolute_delta,
        "by_field": by_field,
    }


def recompute_source_semantics_v2_price_outcome(
    amount: np.ndarray,
    volume: np.ndarray,
    entry: np.ndarray,
    target: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return entry/target VWAP1 and price outcome without execution filtering.

    This is intentionally reusable by a future inference-only population
    loader.  A finite result says that a price outcome was observable; it says
    nothing about whether either one-price limit-locked bar was executable.
    """

    entry_vwap = np.full(len(entry), np.nan, dtype=np.float64)
    target_vwap = np.full(len(entry), np.nan, dtype=np.float64)
    result = np.full(len(entry), np.nan, dtype=np.float64)
    inside = (
        (entry >= 0) & (target >= 0) & (entry < len(amount)) & (target < len(amount))
    )
    if not inside.any():
        return {
            "entry_vwap1": entry_vwap,
            "target_vwap1": target_vwap,
            "price_return": result,
            "raw_price_outcome_observed": np.zeros(len(entry), dtype=bool),
        }
    selected = np.flatnonzero(inside)
    entry_price = np.divide(
        np.asarray(amount[entry[selected]], dtype=np.float64),
        np.asarray(volume[entry[selected]], dtype=np.float64),
        out=np.full(len(selected), np.nan, dtype=np.float64),
        where=np.asarray(volume[entry[selected]], dtype=np.float64) > 0,
    )
    target_price = np.divide(
        np.asarray(amount[target[selected]], dtype=np.float64),
        np.asarray(volume[target[selected]], dtype=np.float64),
        out=np.full(len(selected), np.nan, dtype=np.float64),
        where=np.asarray(volume[target[selected]], dtype=np.float64) > 0,
    )
    valid = (
        np.isfinite(entry_price)
        & np.isfinite(target_price)
        & (entry_price > 0)
        & (target_price > 0)
    )
    entry_vwap[selected] = entry_price
    target_vwap[selected] = target_price
    result[selected[valid]] = target_price[valid] / entry_price[valid] - 1.0
    return {
        "entry_vwap1": entry_vwap,
        "target_vwap1": target_vwap,
        "price_return": result,
        "raw_price_outcome_observed": np.isfinite(result),
    }


def _price_return(
    amount: np.ndarray, volume: np.ndarray, entry: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """Backward-compatible small helper used by focused unit tests."""

    return recompute_source_semantics_v2_price_outcome(amount, volume, entry, target)[
        "price_return"
    ]


def _limit_locked(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    upper: np.ndarray,
    lower: np.ndarray,
) -> np.ndarray:
    one_price = (
        np.isfinite(open_)
        & np.isfinite(high)
        & np.isfinite(low)
        & np.isfinite(close)
        & np.isclose(open_, high, rtol=0.0, atol=1e-10)
        & np.isclose(high, low, rtol=0.0, atol=1e-10)
        & np.isclose(low, close, rtol=0.0, atol=1e-10)
    )
    at_upper = np.isfinite(upper) & np.isclose(close, upper, rtol=0.0, atol=0.005)
    at_lower = np.isfinite(lower) & np.isclose(close, lower, rtol=0.0, atol=0.005)
    return one_price & (at_upper | at_lower)


def classify_execution_state(
    period_mature: np.ndarray,
    action_crossing: np.ndarray,
    entry_suspended: np.ndarray,
    target_suspended: np.ndarray,
    entry_price_valid: np.ndarray,
    target_price_valid: np.ndarray,
    entry_status_available: np.ndarray,
    target_status_available: np.ndarray,
    entry_locked: np.ndarray,
    target_locked: np.ndarray,
) -> np.ndarray:
    """Apply the frozen mutually-exclusive state priority.

    Priority: segment cutoff; action crossing; suspended/missing; locked;
    normal.  Independent flags remain available in the row-level artifact, so
    simultaneous entry/target conditions are never lost.
    """

    arrays = (
        period_mature,
        action_crossing,
        entry_suspended,
        target_suspended,
        entry_price_valid,
        target_price_valid,
        entry_status_available,
        target_status_available,
        entry_locked,
        target_locked,
    )
    length = len(period_mature)
    if any(len(value) != length for value in arrays):
        raise OutcomePopulationAuditError("execution-state flag geometry drift")
    state = np.full(length, EXECUTION_TO_CODE["NORMAL"], dtype=np.int8)
    remaining = np.asarray(period_mature, dtype=bool).copy()
    state[~remaining] = EXECUTION_TO_CODE["SEGMENT_CUTOFF"]
    selected = remaining & action_crossing
    state[selected] = EXECUTION_TO_CODE["CORPORATE_ACTION_CROSSING"]
    remaining &= ~selected
    selected = remaining & entry_suspended
    state[selected] = EXECUTION_TO_CODE["ENTRY_SUSPENDED"]
    remaining &= ~selected
    selected = remaining & target_suspended
    state[selected] = EXECUTION_TO_CODE["TARGET_SUSPENDED"]
    remaining &= ~selected
    selected = remaining & (~entry_status_available | ~entry_price_valid)
    state[selected] = EXECUTION_TO_CODE["ENTRY_MISSING_OR_INVALID"]
    remaining &= ~selected
    selected = remaining & (~target_status_available | ~target_price_valid)
    state[selected] = EXECUTION_TO_CODE["TARGET_MISSING_OR_INVALID"]
    remaining &= ~selected
    selected = remaining & entry_locked
    state[selected] = EXECUTION_TO_CODE["ENTRY_LIMIT_LOCKED"]
    remaining &= ~selected
    selected = remaining & target_locked
    state[selected] = EXECUTION_TO_CODE["TARGET_LIMIT_LOCKED"]
    return state


def _status_for_days(
    status: pd.DataFrame,
    days: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map effective-dated V2 suspension/limit facts to session-day integers."""

    if status.empty:
        length = len(days)
        return (
            np.zeros(length, dtype=bool),
            np.zeros(length, dtype=bool),
            np.full(length, np.nan),
            np.full(length, np.nan),
        )
    indexed = status.set_index("session_day", verify_integrity=True)
    selected = indexed.reindex(days)
    available = selected["is_suspended"].notna().to_numpy()
    # Missing status is tracked independently and classified fail-closed as
    # missing, not silently called a suspension.
    suspended = selected["is_suspended"].eq(True).to_numpy(dtype=bool)
    upper = pd.to_numeric(selected["limit_up_price"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    lower = pd.to_numeric(selected["limit_down_price"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    return available, suspended, upper, lower


def _action_crossing(
    action_days: np.ndarray,
    entry_days: np.ndarray,
    target_days: np.ndarray,
    period_mature: np.ndarray,
) -> np.ndarray:
    """Return crossings for the frozen interval ``(entry_date, target_date]``."""

    if not len(action_days):
        return np.zeros(len(entry_days), dtype=bool)
    ordered = np.sort(np.unique(np.asarray(action_days, dtype=np.int64)))
    left = np.searchsorted(ordered, entry_days, side="right")
    right = np.searchsorted(ordered, target_days, side="right")
    return np.asarray(period_mature, dtype=bool) & (right > left)


def _turnover_band(values: pd.Series, edges: list[float]) -> pd.Categorical:
    labels = [
        f"[{edges[index]:g},{edges[index + 1]:g}{']' if index + 2 == len(edges) else ')'}"
        for index in range(len(edges) - 1)
    ]
    adjusted = values.copy()
    adjusted.loc[np.isclose(adjusted, edges[-1], rtol=0.0, atol=1e-10)] = np.nextafter(
        edges[-1], -np.inf
    )
    return pd.cut(adjusted, bins=edges, labels=labels, right=False, include_lowest=True)


def _summary(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    required = list(dict.fromkeys([*keys, "signal_offset", "price_return"]))
    work = frame.loc[:, required].copy()
    work["price_observed"] = work["price_return"].notna()
    work["up"] = work["price_return"].gt(0)
    work["down"] = work["price_return"].lt(0)
    grouped = work.groupby(keys, observed=True, sort=True)
    result = grouped.agg(
        rows=("signal_offset", "size"),
        price_observed_rows=("price_observed", "sum"),
        up_rows=("up", "sum"),
        down_rows=("down", "sum"),
        price_return_mean=("price_return", "mean"),
        price_return_median=("price_return", "median"),
    ).reset_index()
    result["price_observed_rate"] = result["price_observed_rows"] / result["rows"]
    result["up_rate_observed"] = np.divide(
        result["up_rows"],
        result["price_observed_rows"],
        out=np.full(len(result), np.nan),
        where=result["price_observed_rows"].to_numpy() > 0,
    )
    return result


def _signal_centers(
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    minimum_count: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mature = frame.loc[frame["execution_state"] != "SEGMENT_CUTOFF"].copy()
    survivor = mature.loc[
        mature["execution_state"].eq("NORMAL") & mature["price_outcome_observed"]
    ]
    expanded = mature.loc[
        mature["execution_state"].isin(
            ("NORMAL", "ENTRY_LIMIT_LOCKED", "TARGET_LIMIT_LOCKED")
        )
        & mature["price_outcome_observed"]
    ]
    meta = mature.groupby("signal_offset", sort=True, observed=True).agg(
        period=("period", "first"), signal_population_rows=("signal_offset", "size")
    )
    survivor_stats = survivor.groupby("signal_offset", sort=True)["price_return"].agg(
        survivor_count="size", survivor_median="median"
    )
    expanded_stats = expanded.groupby("signal_offset", sort=True)["price_return"].agg(
        expanded_count="size", expanded_median="median"
    )
    lock_counts = (
        expanded.loc[expanded["execution_state"].ne("NORMAL")]
        .groupby(["signal_offset", "execution_state"], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    centers = (
        meta.join(survivor_stats, how="left")
        .join(expanded_stats, how="left")
        .join(lock_counts, how="left")
    )
    for column in ("ENTRY_LIMIT_LOCKED", "TARGET_LIMIT_LOCKED"):
        if column not in centers:
            centers[column] = 0
    centers = centers.rename(
        columns={
            "ENTRY_LIMIT_LOCKED": "entry_locked_price_rows",
            "TARGET_LIMIT_LOCKED": "target_locked_price_rows",
        }
    )
    centers[
        [
            "survivor_count",
            "expanded_count",
            "entry_locked_price_rows",
            "target_locked_price_rows",
        ]
    ] = (
        centers[
            [
                "survivor_count",
                "expanded_count",
                "entry_locked_price_rows",
                "target_locked_price_rows",
            ]
        ]
        .fillna(0)
        .astype(np.int32)
    )
    centers["center_delta"] = centers["expanded_median"] - centers["survivor_median"]
    centers["center_abs_delta"] = centers["center_delta"].abs()
    centers["survivor_minimum_pool_pass"] = centers["survivor_count"].ge(minimum_count)
    centers["expanded_minimum_pool_pass"] = centers["expanded_count"].ge(minimum_count)
    offsets = centers.index.to_numpy(dtype=np.int64)
    centers.insert(0, "signal_time", calendar[offsets].astype(str))
    centers.insert(0, "signal_offset", offsets)
    centers = centers.reset_index(drop=True)

    industry_meta = mature.groupby(
        ["signal_offset", "industry_code"], sort=True, observed=True
    ).agg(
        period=("period", "first"),
        signal_industry_population_rows=("signal_offset", "size"),
    )
    survivor_industry = survivor.groupby(
        ["signal_offset", "industry_code"], sort=True, observed=True
    )["price_return"].agg(
        survivor_industry_count="size", survivor_industry_median="median"
    )
    expanded_industry = expanded.groupby(
        ["signal_offset", "industry_code"], sort=True, observed=True
    )["price_return"].agg(
        expanded_industry_count="size", expanded_industry_median="median"
    )
    industry_centers = industry_meta.join(survivor_industry, how="left").join(
        expanded_industry, how="left"
    )
    industry_centers[["survivor_industry_count", "expanded_industry_count"]] = (
        industry_centers[["survivor_industry_count", "expanded_industry_count"]]
        .fillna(0)
        .astype(np.int32)
    )
    industry_centers["industry_center_delta"] = (
        industry_centers["expanded_industry_median"]
        - industry_centers["survivor_industry_median"]
    )
    industry_centers["industry_center_abs_delta"] = industry_centers[
        "industry_center_delta"
    ].abs()
    industry_offsets = industry_centers.index.get_level_values(
        "signal_offset"
    ).to_numpy(dtype=np.int64)
    industry_centers.insert(0, "signal_time", calendar[industry_offsets].astype(str))
    industry_centers = industry_centers.reset_index()

    locked = expanded.loc[expanded["execution_state"].ne("NORMAL")].copy()
    survivor_center = centers.set_index("signal_offset")["survivor_median"]
    locked["survivor_median"] = survivor_center.reindex(
        locked["signal_offset"]
    ).to_numpy()
    locked["return_minus_survivor_median"] = (
        locked["price_return"] - locked["survivor_median"]
    )
    quantiles = (
        expanded.groupby("signal_offset")["price_return"].quantile([0.1, 0.9]).unstack()
    )
    locked["expanded_q10"] = quantiles[0.1].reindex(locked["signal_offset"]).to_numpy()
    locked["expanded_q90"] = quantiles[0.9].reindex(locked["signal_offset"]).to_numpy()
    locked["in_expanded_bottom10"] = locked["price_return"].le(locked["expanded_q10"])
    locked["in_expanded_top10"] = locked["price_return"].ge(locked["expanded_q90"])
    locked["above_survivor_median"] = locked["price_return"].gt(
        locked["survivor_median"]
    )
    locked_summary = (
        locked.groupby(["period", "execution_state"], observed=True, sort=True)
        .agg(
            rows=("price_return", "size"),
            mean_price_return=("price_return", "mean"),
            median_price_return=("price_return", "median"),
            mean_return_minus_survivor_median=("return_minus_survivor_median", "mean"),
            median_return_minus_survivor_median=(
                "return_minus_survivor_median",
                "median",
            ),
            above_survivor_median_rate=("above_survivor_median", "mean"),
            expanded_top10_rate=("in_expanded_top10", "mean"),
            expanded_bottom10_rate=("in_expanded_bottom10", "mean"),
        )
        .reset_index()
    )
    return centers, industry_centers, locked_summary


def _center_summary(centers: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for period, frame in centers.groupby("period", observed=True, sort=False):
        valid_delta = frame["center_delta"].dropna()
        rows.append(
            {
                "period": str(period),
                "signal_times": len(frame),
                "signal_population_rows": int(frame["signal_population_rows"].sum()),
                "survivor_rows": int(frame["survivor_count"].sum()),
                "expanded_rows": int(frame["expanded_count"].sum()),
                "recovered_locked_price_rows": int(
                    frame["entry_locked_price_rows"].sum()
                    + frame["target_locked_price_rows"].sum()
                ),
                "signals_with_center_comparison": len(valid_delta),
                "signals_center_changed": int(valid_delta.ne(0).sum()),
                "center_changed_rate": float(valid_delta.ne(0).mean())
                if len(valid_delta)
                else np.nan,
                "median_center_delta": float(valid_delta.median())
                if len(valid_delta)
                else np.nan,
                "median_abs_center_delta": float(valid_delta.abs().median())
                if len(valid_delta)
                else np.nan,
                "p95_abs_center_delta": float(valid_delta.abs().quantile(0.95))
                if len(valid_delta)
                else np.nan,
                "max_abs_center_delta": float(valid_delta.abs().max())
                if len(valid_delta)
                else np.nan,
                "survivor_minimum_pool_fail_signals": int(
                    (~frame["survivor_minimum_pool_pass"]).sum()
                ),
                "expanded_minimum_pool_fail_signals": int(
                    (~frame["expanded_minimum_pool_pass"]).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def _records(root: Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.name == "manifest.json":
            continue
        if path.suffix not in {".csv", ".json", ".parquet"}:
            continue
        rows = None
        if path.suffix == ".csv":
            rows = sum(1 for _ in path.open("rb")) - 1
        elif path.suffix == ".parquet":
            rows = pq.ParquetFile(path).metadata.num_rows
        result.append(
            {
                "path": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "rows": rows,
            }
        )
    return result


def _report(
    manifest: dict[str, Any],
    center_summary: pd.DataFrame,
    status_period: pd.DataFrame,
    locked: pd.DataFrame,
) -> str:
    status_view = status_period.loc[
        status_period["status"].isin(
            [
                "NORMAL",
                "ENTRY_LIMIT_LOCKED",
                "TARGET_LIMIT_LOCKED",
                "ENTRY_SUSPENDED",
                "ENTRY_MISSING_OR_INVALID",
                "TARGET_SUSPENDED",
                "TARGET_MISSING_OR_INVALID",
                "CORPORATE_ACTION_CROSSING",
                "SEGMENT_CUTOFF",
            ]
        ),
        [
            "period",
            "status",
            "rows",
            "population_rate",
            "price_observed_rows",
            "up_rate_observed",
        ],
    ]
    lines = [
        "# Cross-Sectional Alpha V5：120m Outcome / Population Audit",
        "",
        "## 结论",
        "",
        f"机器状态：`{manifest['decision']}`。",
        "",
        (
            "本审计从 signal-time PIT 人口出发，不再用未来 `label_valid` 删除股票。结果只覆盖 "
            "`[2025-07-01, 2026-04-01)`，没有训练、checkpoint 选择或 April 数据读取。"
        ),
        "",
        (
            "`expanded_observed_price` 仅把 entry/target 涨跌停锁死且两端 VWAP1 可观测的行补回；"
            "它仍是研究价格结果，不是可成交收益。企业行动 crossing 与真正缺失/停牌都没有被填值。"
        ),
        (
            "`raw_price_outcome_observed` 只表示原始两端 VWAP 可重算；正式 `price_outcome_observed` "
            "还要求 period mature、无企业行动、无停牌/缺失，且状态为 NORMAL 或 entry/target limit-locked。"
        ),
        "",
        "## 原始数据来源闭包",
        "",
        (
            f"- canonical bounded：{manifest['raw_source_classes']['canonical_bounded']['symbols']:,} 只，"
            f"{manifest['raw_source_classes']['canonical_bounded']['sample_rows']:,} 个 PIT 样本；"
        ),
        (
            "- governed relocation fallback："
            f"{manifest['raw_source_classes']['legacy_governed_relocation_fallback']['symbols']:,} 只，"
            f"{manifest['raw_source_classes']['legacy_governed_relocation_fallback']['sample_rows']:,} 个 PIT 样本；"
        ),
        (
            "- fallback 清单："
            + ", ".join(
                manifest["raw_source_classes"]["legacy_governed_relocation_fallback"][
                    "symbol_list"
                ]
            )
            + "。"
        ),
        "- 两类源均逐文件校验 manifest SHA/bytes，并在 parquet scan 层严格 predicate 到 `<2026-04-01`；这不是静默混源。",
        "",
        "## 人口与状态",
        "",
        status_view.to_markdown(index=False, floatfmt=".8f"),
        "",
        "## Survivor 中位数与扩展价格人口中位数",
        "",
        center_summary.to_markdown(index=False, floatfmt=".8f"),
        "",
        "## 涨跌停价格结果相对 survivor 中位数的位置",
        "",
        locked.to_markdown(index=False, floatfmt=".8f")
        if not locked.empty
        else "无可重算的锁死价格结果。",
        "",
        "## 科学解释边界",
        "",
        "- V1–V4 的指标仍准确描述未来 Label 有效的 survivor population。",
        "- 本审计判断 survivor conditioning 对总体人口和截面中心的影响，但不把锁死 bar 解释为可成交。",
        "- `CORPORATE_ACTION_CROSSING` 即使存在原始价格，也因未做复权而不进入 expanded center。",
        "- 本次已冻结 price-return alpha-existence 合同；locked VWAP 可观测结果可进入研究目标，但不代表可成交。",
        (
            "- 冻结 V4 checkpoint 不能直接给被旧 Dataset 删除的行出分；完整人口 score-decile 审计需要一个"
            "只推理、不过滤未来 outcome 的新 loader，应在 outcome 合同冻结后单独执行。"
        ),
        "",
        "## 输出",
        "",
        "- `population_status_by_period.csv`：四段人口状态总表；",
        "- `population_status_by_date.csv`：逐日状态；",
        "- `population_status_by_minute.csv`：分钟位置状态；",
        "- `population_status_by_industry.csv`：PIT 行业状态；",
        "- `population_status_by_turnover.csv`：60日 PIT 换手率分档；",
        "- `old_label_vs_v5_outcome_diagnostic.csv`：旧 Label 与重算状态/收益差异（仅诊断，不作硬门）；",
        "- `signal_pool_center_comparison.csv`：逐 signal survivor/expanded center；",
        "- `signal_industry_center_comparison.parquet`：逐 signal×PIT industry center；",
        "- `population_outcomes_120m.parquet`：可复用的逐样本全人口、独立状态 flags、VWAP、offset 与 center；",
        "- `pool_center_summary.csv`：center 漂移摘要；",
        "- `locked_price_outcome_position.csv`：锁死价格结果的方向与 tail 位置；",
        "- `manifest.json`：输入、代码、输出哈希和边界。",
        "",
    ]
    return "\n".join(lines)


def run(config_path: Path) -> Path:
    config, root, inputs = _load_config(config_path.resolve())
    provider_root = (root / config["roots"]["provider_root"]).resolve()
    provider_catalog = json.loads(
        inputs["source_semantics_v2_provider_catalog"].read_text(encoding="utf-8")
    )
    if (
        provider_catalog.get("decision")
        != "PASS_SOURCE_SEMANTICS_V2_FEATURE_SEQUENCE_MATERIALIZATION"
        or provider_catalog.get("provider_scope") != ["2025-04-01", "2026-04-01"]
        or provider_catalog.get("may_read") is not False
        or provider_catalog.get("june_read") is not False
    ):
        raise OutcomePopulationAuditError("source-semantics-v2 provider scope drift")
    provider_file_records = {
        str(item["path"]): item for item in provider_catalog.get("files", [])
    }

    axis = pd.read_parquet(inputs["official_minute_axis"])
    axis = axis.loc[
        axis["exchange"].eq("SSE") & axis["is_official_open_minute"].eq(True)
    ].copy()
    axis = axis.sort_values(
        ["session_date", "minute_slot"], kind="mergesort"
    ).reset_index(drop=True)
    for column in ("minute_window_start", "minute_window_end", "feature_ready_time"):
        axis[column] = pd.to_datetime(axis[column], utc=True).dt.tz_convert(
            "Asia/Shanghai"
        )
    if len(axis) != int(provider_catalog["coverage"]["calendar_rows"]):
        raise OutcomePopulationAuditError("official-axis/provider cardinality drift")
    # The accepted axis stores its canonical order rather than a redundant
    # offset column.  Freeze the post-sort row position as global offset.
    axis["global_minute_offset"] = np.arange(len(axis), dtype=np.int64)
    signal_calendar = pd.DatetimeIndex(
        pd.to_datetime(
            (provider_root / "calendars/1min.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )
    )
    expected_signal_calendar = pd.DatetimeIndex(
        axis["feature_ready_time"].dt.tz_localize(None)
    )
    if not signal_calendar.equals(expected_signal_calendar):
        raise OutcomePopulationAuditError("canonical signal-time calendar drift")
    if signal_calendar.max() >= pd.Timestamp("2026-04-01"):
        raise OutcomePopulationAuditError("provider calendar escaped pre-April scope")
    axis_days = (
        pd.to_datetime(axis["session_date"])
        .to_numpy(dtype="datetime64[D]")
        .astype(np.int64)
    )

    label_catalog = json.loads(inputs["label_manifest"].read_text(encoding="utf-8"))
    if (
        label_catalog.get("decision") != "PASS_C3_B_LABEL_AND_SAMPLE_CATALOG"
        or label_catalog.get("record_read_interval") != ["2025-07-01", "2026-04-01"]
        or label_catalog.get("development_test_read") is not False
    ):
        raise OutcomePopulationAuditError("label catalog scope drift")
    sample_root = (
        inputs["label_manifest"].parent
        / config["roots"]["sample_root_relative_to_label_manifest"]
    )
    sample_records = {str(item["instrument"]): item for item in label_catalog["files"]}
    if len(sample_records) != int(label_catalog["coverage"]["sample_partitions"]):
        raise OutcomePopulationAuditError("sample partition inventory drift")

    # The historical source manifest is retained as provenance only.  Its
    # absolute paths are deliberately ignored; current reads resolve from the
    # pinned canonical bounded root and are checked against the independently
    # pinned bounded manifest.
    legacy_source = json.loads(
        inputs["raw_minute_source_identity"].read_text(encoding="utf-8")
    )
    legacy_records = {
        Path(item["relative_path"]).stem: item
        for item in legacy_source.get("files", [])
        if item.get("roles") == ["one_minute_OHLCVA_bars"]
    }
    bounded = json.loads(
        inputs["canonical_bounded_minute_manifest"].read_text(encoding="utf-8")
    )
    if bounded.get("decision") != "PASS_PHYSICALLY_BOUNDED_RESEARCH_MINUTE_SOURCE":
        raise OutcomePopulationAuditError("canonical bounded source is not accepted")
    bounded_records = {str(item["symbol"]): item for item in bounded["files"]}
    bounded_root = Path(config["roots"]["canonical_bounded_minute_root"]).resolve()
    if not bounded_root.is_dir():
        raise OutcomePopulationAuditError("canonical bounded minute root is absent")
    legacy_relocation_root = (
        root / config["roots"]["legacy_governed_relocation_minute_root"]
    ).resolve()
    if not legacy_relocation_root.is_dir():
        raise OutcomePopulationAuditError("legacy governed relocation root is absent")
    symbols = sorted(sample_records)
    if set(symbols) - set(legacy_records) or set(symbols) - (
        set(bounded_records) | set(legacy_records)
    ):
        raise OutcomePopulationAuditError("raw source identity lacks a PIT symbol")
    canonical_symbols = sorted(set(symbols) & set(bounded_records))
    fallback_symbols = sorted(set(symbols) - set(bounded_records))
    if (
        fallback_symbols
        != config["source_resolution"][
            "legacy_governed_relocation_fallback_exact_symbols"
        ]
        or config["source_resolution"].get("legacy_absolute_path_resolution")
        is not False
    ):
        raise OutcomePopulationAuditError("raw source resolution contract drift")

    vocabulary = json.loads(
        (provider_root / "industry_vocabulary.json").read_text(encoding="utf-8")
    )
    inverse_vocabulary = {int(value): str(key) for key, value in vocabulary.items()}
    provider_symbols: list[str] = []
    for line in (
        (provider_root / "instruments/all.txt").read_text(encoding="utf-8").splitlines()
    ):
        qlib_symbol = line.split("\t", 1)[0]
        provider_symbols.append(f"{qlib_symbol[2:]}.{qlib_symbol[:2]}")
    symbol_positions = {symbol: index for index, symbol in enumerate(provider_symbols)}
    if set(symbols) - set(symbol_positions):
        raise OutcomePopulationAuditError("provider symbol identity is incomplete")

    status_frame = pd.read_parquet(
        inputs["source_semantics_v2_status"],
        columns=[
            "instrument",
            "session_date",
            "is_suspended",
            "limit_up_price",
            "limit_down_price",
        ],
    )
    status_frame["session_day"] = (
        pd.to_datetime(status_frame["session_date"])
        .to_numpy(dtype="datetime64[D]")
        .astype(np.int64)
    )
    status_by_symbol = {
        str(symbol): group.drop(columns=["instrument", "session_date"]).copy()
        for symbol, group in status_frame.groupby("instrument", sort=False)
    }
    accepted = pd.read_parquet(
        inputs["accepted_actions"], columns=["instrument", "ex_date"]
    )
    quarantine = pd.read_parquet(
        inputs["quarantined_actions"], columns=["instrument", "factor_change_date"]
    )
    action_by_symbol: dict[str, np.ndarray] = {}
    for symbol in symbols:
        accepted_days = (
            pd.to_datetime(accepted.loc[accepted["instrument"].eq(symbol), "ex_date"])
            .to_numpy(dtype="datetime64[D]")
            .astype(np.int64)
        )
        quarantine_days = (
            pd.to_datetime(
                quarantine.loc[
                    quarantine["instrument"].eq(symbol), "factor_change_date"
                ]
            )
            .to_numpy(dtype="datetime64[D]")
            .astype(np.int64)
        )
        action_by_symbol[symbol] = np.unique(
            np.concatenate([accepted_days, quarantine_days])
        )

    period_bounds = {
        name: (
            np.datetime64(bounds[0], "D").astype(np.int64),
            np.datetime64(bounds[1], "D").astype(np.int64),
            int(signal_calendar.searchsorted(np.datetime64(bounds[1]), side="left")),
        )
        for name, bounds in config["scope"]["periods"].items()
    }
    required_columns = [
        "instrument",
        "signal_date",
        "signal_time",
        "turnover_mean_60_percent",
        "turnover_valid_observations",
        "strict_T_minus_1",
        "minute_slot",
        "entry_global_minute_offset",
        "industry_code",
        "industry_known",
        "gross_return_vwap1_120m",
        "objective_gross_valid_vwap1_120m",
        "target_global_minute_offset_vwap1_120m",
        "label_status_vwap1_120m",
    ]

    def process(symbol: str) -> tuple[pd.DataFrame, dict[str, Any]]:
        sample_record = sample_records[symbol]
        sample_path = sample_root / Path(sample_record["path"]).name
        if (
            not sample_path.is_file()
            or sha256_file(sample_path) != sample_record["sha256"]
        ):
            raise OutcomePopulationAuditError(
                f"sample partition identity drift: {symbol}"
            )
        sample = pd.read_parquet(sample_path, columns=required_columns)
        if sample.empty or sample["instrument"].ne(symbol).any():
            raise OutcomePopulationAuditError(f"sample symbol drift: {symbol}")
        if symbol in bounded_records:
            source_record = bounded_records[symbol]
            raw_path = bounded_root / f"{symbol}.parquet"
            source_class = "canonical_bounded"
        else:
            source_record = legacy_records[symbol]
            # Resolve the governed relocation by relative filename only.  The
            # legacy manifest's historical absolute_path is never parsed.
            raw_path = (
                legacy_relocation_root / Path(source_record["relative_path"]).name
            )
            source_class = "legacy_governed_relocation_fallback"
        if not raw_path.is_file() or raw_path.stat().st_size != int(
            source_record["bytes"]
        ):
            raise OutcomePopulationAuditError(
                f"raw source bytes drift: {symbol} ({source_class})"
            )
        # The legacy snapshot covered a different physical interval and is
        # never byte-compared to the canonical multi-year source.
        raw, raw_slice = _raw_axis_arrays(
            raw_path, axis, source_record["sha256"], symbol
        )
        qlib_symbol = f"{symbol[-2:].lower()}{symbol[:6]}"
        provider_raw = _provider_raw_arrays(
            provider_root, qlib_symbol, len(axis), provider_file_records
        )
        provider_parity = _provider_raw_parity(raw, provider_raw)

        entry_all = sample["entry_global_minute_offset"].to_numpy(dtype=np.int64)
        target_all = sample["target_global_minute_offset_vwap1_120m"].to_numpy(
            dtype=np.int64
        )
        signal_all = entry_all - 2
        signal_day_all = (
            pd.to_datetime(sample["signal_date"])
            .to_numpy(dtype="datetime64[D]")
            .astype(np.int64)
        )
        period_code_all = np.full(len(sample), -1, dtype=np.int8)
        cutoff_all = np.full(len(sample), -1, dtype=np.int64)
        for name, (start_day, end_day, cutoff_index) in period_bounds.items():
            selected = (signal_day_all >= start_day) & (signal_day_all < end_day)
            period_code_all[selected] = PERIOD_TO_CODE[name]
            cutoff_all[selected] = cutoff_index
        selected = period_code_all >= 0
        sample = sample.loc[selected].reset_index(drop=True)
        entry = entry_all[selected]
        target = target_all[selected]
        signal = signal_all[selected]
        signal_day = signal_day_all[selected]
        period_code = period_code_all[selected]
        cutoff = cutoff_all[selected]
        if (
            (signal < 0).any()
            or (entry >= len(axis)).any()
            or ((target >= 0) & (target != entry + 120)).any()
        ):
            raise OutcomePopulationAuditError(f"120m offset geometry drift: {symbol}")
        sample_signal = pd.DatetimeIndex(
            pd.to_datetime(sample["signal_time"])
        ).tz_localize(None)
        signal_time_mismatches = int(
            np.sum(sample_signal.to_numpy() != signal_calendar[signal].to_numpy())
        )

        period_mature = (target >= 0) & (target < cutoff) & (target < len(axis))
        safe_entry = np.clip(entry, 0, len(axis) - 1)
        safe_target = np.clip(target, 0, len(axis) - 1)
        entry_days = axis_days[safe_entry]
        target_days = axis_days[safe_target]
        symbol_status = status_by_symbol.get(symbol, pd.DataFrame())
        (
            entry_status_available,
            entry_suspended,
            entry_upper,
            entry_lower,
        ) = _status_for_days(symbol_status, entry_days)
        (
            target_status_available,
            target_suspended,
            target_upper,
            target_lower,
        ) = _status_for_days(symbol_status, target_days)
        raw_outcome = recompute_source_semantics_v2_price_outcome(
            raw["amount"], raw["volume"], entry, target
        )
        entry_price_valid = np.isfinite(raw_outcome["entry_vwap1"]) & (
            raw_outcome["entry_vwap1"] > 0
        )
        target_price_valid = np.isfinite(raw_outcome["target_vwap1"]) & (
            raw_outcome["target_vwap1"] > 0
        )
        entry_locked = _limit_locked(
            raw["open"][safe_entry],
            raw["high"][safe_entry],
            raw["low"][safe_entry],
            raw["close"][safe_entry],
            entry_upper,
            entry_lower,
        )
        target_locked = _limit_locked(
            raw["open"][safe_target],
            raw["high"][safe_target],
            raw["low"][safe_target],
            raw["close"][safe_target],
            target_upper,
            target_lower,
        )
        action_crossing = _action_crossing(
            action_by_symbol[symbol], entry_days, target_days, period_mature
        )
        execution = classify_execution_state(
            period_mature,
            action_crossing,
            entry_suspended,
            target_suspended,
            entry_price_valid,
            target_price_valid,
            entry_status_available,
            target_status_available,
            entry_locked,
            target_locked,
        )
        formal_price_outcome_observed = (
            period_mature
            & np.isin(
                execution,
                [
                    EXECUTION_TO_CODE["NORMAL"],
                    EXECUTION_TO_CODE["ENTRY_LIMIT_LOCKED"],
                    EXECUTION_TO_CODE["TARGET_LIMIT_LOCKED"],
                ],
            )
            & raw_outcome["raw_price_outcome_observed"]
        )
        price_return = np.where(
            formal_price_outcome_observed,
            raw_outcome["price_return"],
            np.nan,
        )
        source_valid = sample["objective_gross_valid_vwap1_120m"].to_numpy(dtype=bool)
        source_return = sample["gross_return_vwap1_120m"].to_numpy(dtype=np.float64)
        derived_survivor = execution == EXECUTION_TO_CODE["NORMAL"]
        parity_population = period_mature
        survivor_parity_mismatches = int(
            np.sum(
                source_valid[parity_population] != derived_survivor[parity_population]
            )
        )
        parity_mask = (
            source_valid & period_mature & raw_outcome["raw_price_outcome_observed"]
        )
        parity_delta = np.abs(
            raw_outcome["price_return"][parity_mask] - source_return[parity_mask]
        )
        industry = (
            sample["industry_code"]
            .fillna("UNKNOWN")
            .astype(str)
            .map(vocabulary)
            .fillna(0)
            .to_numpy(dtype=np.int16)
        )
        output = pd.DataFrame(
            {
                "symbol_position": np.full(
                    len(sample), symbol_positions[symbol], dtype=np.int16
                ),
                "period_code": period_code,
                "signal_day": signal_day.astype(np.int32),
                "signal_offset": signal.astype(np.int32),
                "entry_offset": entry.astype(np.int32),
                "target_offset": target.astype(np.int32),
                "minute_slot": sample["minute_slot"].to_numpy(dtype=np.int16),
                "industry_id": industry,
                "turnover_mean_60_percent": sample["turnover_mean_60_percent"].to_numpy(
                    dtype=np.float32
                ),
                "execution_code": execution,
                "original_label_status": pd.Categorical(
                    sample["label_status_vwap1_120m"].astype(str)
                ),
                "period_mature": period_mature,
                "action_crossing": action_crossing,
                "entry_status_available": entry_status_available,
                "target_status_available": target_status_available,
                "entry_suspended": entry_suspended,
                "target_suspended": target_suspended,
                "entry_locked": entry_locked,
                "target_locked": target_locked,
                "entry_price_valid": entry_price_valid,
                "target_price_valid": target_price_valid,
                "raw_price_outcome_observed": raw_outcome["raw_price_outcome_observed"],
                "price_outcome_observed": formal_price_outcome_observed,
                "entry_vwap1": raw_outcome["entry_vwap1"].astype(np.float32),
                "target_vwap1": raw_outcome["target_vwap1"].astype(np.float32),
                "raw_price_return": raw_outcome["price_return"].astype(np.float32),
                "price_return": price_return.astype(np.float32),
                "original_label_valid": source_valid,
                "original_label_return": source_return.astype(np.float32),
            }
        )
        evidence = {
            "rows": len(output),
            "pit_band_violations": int(
                (
                    ~sample["turnover_mean_60_percent"].between(
                        5.0, 15.0, inclusive="both"
                    )
                ).sum()
            ),
            "minimum_observation_violations": int(
                sample["turnover_valid_observations"].lt(50).sum()
            ),
            "strict_t_minus_1_violations": int(
                sample["strict_T_minus_1"].ne(True).sum()
            ),
            "signal_time_mismatches": signal_time_mismatches,
            "survivor_parity_mismatches": survivor_parity_mismatches,
            "valid_price_parity_rows": int(parity_mask.sum()),
            "valid_price_parity_missing": int(
                (
                    source_valid
                    & period_mature
                    & ~raw_outcome["raw_price_outcome_observed"]
                ).sum()
            ),
            "valid_price_parity_abs_values": parity_delta.astype(np.float32),
            "valid_price_parity_max_abs": float(parity_delta.max())
            if len(parity_delta)
            else 0.0,
            "provider_finite_raw_cells": provider_parity["finite_provider_cells"],
            "provider_raw_float32_bit_mismatches": provider_parity[
                "float32_bit_mismatches"
            ],
            "provider_raw_maximum_absolute_delta": provider_parity[
                "maximum_absolute_delta"
            ],
            "raw_predicate_source_rows": raw_slice["predicate_source_rows"],
            "raw_merged_official_rows": raw_slice["merged_official_rows"],
            "raw_aligned_official_rows": raw_slice["aligned_official_rows"],
            "raw_source_class": source_class,
            "raw_source_bytes": int(source_record["bytes"]),
            "raw_source_sha256": str(source_record["sha256"]),
        }
        return output, evidence

    workers = int(config["resources"]["workers"])
    frames: list[pd.DataFrame] = []
    evidences: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for index, (frame, evidence) in enumerate(
            executor.map(process, symbols), start=1
        ):
            frames.append(frame)
            evidences.append(evidence)
            if index % 100 == 0 or index == len(symbols):
                print(f"V5 outcome audit partitions {index}/{len(symbols)}", flush=True)
    population = pd.concat(frames, ignore_index=True)
    del frames
    population["instrument"] = pd.Categorical(
        population["symbol_position"].map(
            {index: symbol for index, symbol in enumerate(provider_symbols)}
        )
    )
    population["period"] = pd.Categorical.from_codes(
        population.pop("period_code").to_numpy(dtype=np.int8),
        PERIOD_NAMES,
        ordered=True,
    )
    population["execution_state"] = pd.Categorical.from_codes(
        population.pop("execution_code").to_numpy(dtype=np.int8),
        EXECUTION_STATES,
        ordered=True,
    )
    population["signal_date"] = pd.to_datetime(
        population.pop("signal_day").to_numpy(dtype=np.int64), unit="D"
    )
    population["signal_time"] = signal_calendar[
        population["signal_offset"].to_numpy(dtype=np.int64)
    ].to_numpy()
    population["industry_code"] = pd.Categorical(
        population["industry_id"].map(inverse_vocabulary).fillna("UNKNOWN")
    )
    population["calendar_index"] = population["signal_offset"]
    population["turnover_band"] = _turnover_band(
        population["turnover_mean_60_percent"],
        [float(value) for value in config["turnover_bands_percent"]],
    )
    population["signal_time_population_member"] = True
    population["survivor_outcome_member"] = (
        population["execution_state"].eq("NORMAL")
        & population["price_outcome_observed"]
    )
    population["expanded_price_outcome_member"] = population["price_outcome_observed"]
    population["corporate_action_raw_price_observed"] = (
        population["execution_state"].eq("CORPORATE_ACTION_CROSSING")
        & population["raw_price_outcome_observed"]
    )
    if not population["expanded_price_outcome_member"].equals(
        population["price_outcome_observed"]
    ):
        raise OutcomePopulationAuditError("formal price outcome mask drift")

    centers, industry_centers, locked_summary = _signal_centers(
        population,
        signal_calendar,
        int(config["minimum_pool_members"]),
    )
    center_summary = _center_summary(centers)
    pool_lookup = centers.set_index("signal_offset")
    for source, target_name in (
        ("survivor_count", "survivor_pool_count"),
        ("survivor_median", "survivor_pool_center"),
        ("expanded_count", "expanded_pool_count"),
        ("expanded_median", "expanded_pool_center"),
    ):
        population[target_name] = (
            pool_lookup[source].reindex(population["signal_offset"]).to_numpy()
        )
    industry_lookup = industry_centers.set_index(["signal_offset", "industry_code"])
    population_industry_index = pd.MultiIndex.from_arrays(
        [population["signal_offset"], population["industry_code"]],
        names=["signal_offset", "industry_code"],
    )
    for source, target_name in (
        ("survivor_industry_count", "survivor_industry_count"),
        ("survivor_industry_median", "survivor_industry_center"),
        ("expanded_industry_count", "expanded_industry_count"),
        ("expanded_industry_median", "expanded_industry_center"),
    ):
        population[target_name] = (
            industry_lookup[source].reindex(population_industry_index).to_numpy()
        )
    for center, target_name in (
        ("survivor_pool_center", "survivor_pool_relative_return"),
        ("expanded_pool_center", "expanded_pool_relative_return"),
        ("survivor_industry_center", "survivor_industry_relative_return"),
        ("expanded_industry_center", "expanded_industry_relative_return"),
    ):
        population[target_name] = population["price_return"] - population[center]

    population["status"] = population["execution_state"]
    status_period = _summary(population, ["period", "status"])
    period_totals = status_period.groupby("period", observed=True)["rows"].transform(
        "sum"
    )
    status_period["population_rate"] = status_period["rows"] / period_totals
    status_date = _summary(population, ["period", "signal_date", "status"])
    status_minute = _summary(population, ["period", "minute_slot", "status"])
    status_industry = _summary(population, ["period", "industry_code", "status"])
    status_turnover = _summary(population, ["period", "turnover_band", "status"])
    independent_flags = (
        population.groupby("period", observed=True, sort=False)
        .agg(
            rows=("signal_offset", "size"),
            period_mature_rows=("period_mature", "sum"),
            action_crossing_rows=("action_crossing", "sum"),
            entry_suspended_rows=("entry_suspended", "sum"),
            target_suspended_rows=("target_suspended", "sum"),
            entry_locked_rows=("entry_locked", "sum"),
            target_locked_rows=("target_locked", "sum"),
            entry_price_valid_rows=("entry_price_valid", "sum"),
            target_price_valid_rows=("target_price_valid", "sum"),
            price_outcome_observed_rows=("price_outcome_observed", "sum"),
        )
        .reset_index()
    )
    both_locked = (
        (population["entry_locked"] & population["target_locked"])
        .groupby(population["period"], observed=True)
        .sum()
    )
    independent_flags.insert(
        8,
        "both_locked_rows",
        both_locked.reindex(independent_flags["period"]).to_numpy(),
    )
    parity_work = population.loc[
        :,
        [
            "period",
            "original_label_status",
            "execution_state",
            "signal_offset",
            "original_label_valid",
            "survivor_outcome_member",
            "period_mature",
            "raw_price_outcome_observed",
            "raw_price_return",
            "original_label_return",
        ],
    ].copy()
    parity_work["survivor_membership_changed"] = (
        parity_work["original_label_valid"] != parity_work["survivor_outcome_member"]
    )
    parity_work["old_valid_return_abs_delta"] = np.where(
        parity_work["original_label_valid"]
        & parity_work["period_mature"]
        & parity_work["raw_price_outcome_observed"],
        np.abs(parity_work["raw_price_return"] - parity_work["original_label_return"]),
        np.nan,
    )
    parity_diagnostic = (
        parity_work.groupby(
            ["period", "original_label_status", "execution_state"],
            observed=True,
            sort=True,
        )
        .agg(
            rows=("signal_offset", "size"),
            original_valid_rows=("original_label_valid", "sum"),
            v5_survivor_rows=("survivor_outcome_member", "sum"),
            survivor_membership_changed_rows=("survivor_membership_changed", "sum"),
            raw_price_observed_rows=("raw_price_outcome_observed", "sum"),
            old_valid_return_abs_delta_mean=("old_valid_return_abs_delta", "mean"),
            old_valid_return_abs_delta_p95=(
                "old_valid_return_abs_delta",
                lambda value: value.quantile(0.95),
            ),
            old_valid_return_abs_delta_max=("old_valid_return_abs_delta", "max"),
        )
        .reset_index()
    )
    del parity_work
    population.pop("status")

    invariant = {
        key: int(sum(item[key] for item in evidences))
        for key in (
            "rows",
            "pit_band_violations",
            "minimum_observation_violations",
            "strict_t_minus_1_violations",
            "signal_time_mismatches",
            "survivor_parity_mismatches",
            "valid_price_parity_rows",
            "valid_price_parity_missing",
            "provider_finite_raw_cells",
            "provider_raw_float32_bit_mismatches",
            "raw_predicate_source_rows",
            "raw_merged_official_rows",
            "raw_aligned_official_rows",
        )
    }
    parity_abs_values = np.concatenate(
        [item.pop("valid_price_parity_abs_values") for item in evidences]
    )
    invariant["valid_price_parity_mean_abs"] = (
        float(parity_abs_values.mean()) if len(parity_abs_values) else 0.0
    )
    invariant["valid_price_parity_p95_abs"] = (
        float(np.quantile(parity_abs_values, 0.95)) if len(parity_abs_values) else 0.0
    )
    invariant["valid_price_parity_max_abs"] = float(
        max(item["valid_price_parity_max_abs"] for item in evidences)
    )
    invariant["provider_raw_maximum_absolute_delta"] = float(
        max(item["provider_raw_maximum_absolute_delta"] for item in evidences)
    )
    del parity_abs_values
    evidence_by_symbol = dict(zip(symbols, evidences, strict=True))
    source_classes = {
        "canonical_bounded": {
            "manifest_path": config["inputs"]["canonical_bounded_minute_manifest"][
                "path"
            ],
            "manifest_sha256": config["inputs"]["canonical_bounded_minute_manifest"][
                "sha256"
            ],
            "symbols": len(canonical_symbols),
            "sample_rows": int(
                sum(evidence_by_symbol[symbol]["rows"] for symbol in canonical_symbols)
            ),
            "predicate_source_rows": int(
                sum(
                    evidence_by_symbol[symbol]["raw_predicate_source_rows"]
                    for symbol in canonical_symbols
                )
            ),
            "physical_bytes": int(
                sum(
                    evidence_by_symbol[symbol]["raw_source_bytes"]
                    for symbol in canonical_symbols
                )
            ),
        },
        "legacy_governed_relocation_fallback": {
            "manifest_path": config["inputs"]["raw_minute_source_identity"]["path"],
            "manifest_sha256": config["inputs"]["raw_minute_source_identity"]["sha256"],
            "relocation_root": config["roots"][
                "legacy_governed_relocation_minute_root"
            ],
            "symbols": len(fallback_symbols),
            "symbol_list": fallback_symbols,
            "sample_rows": int(
                sum(evidence_by_symbol[symbol]["rows"] for symbol in fallback_symbols)
            ),
            "predicate_source_rows": int(
                sum(
                    evidence_by_symbol[symbol]["raw_predicate_source_rows"]
                    for symbol in fallback_symbols
                )
            ),
            "physical_bytes": int(
                sum(
                    evidence_by_symbol[symbol]["raw_source_bytes"]
                    for symbol in fallback_symbols
                )
            ),
            "files": [
                {
                    "relative_path": str(legacy_records[symbol]["relative_path"]),
                    "bytes": int(legacy_records[symbol]["bytes"]),
                    "sha256": str(legacy_records[symbol]["sha256"]),
                    "predicate_source_rows": int(
                        evidence_by_symbol[symbol]["raw_predicate_source_rows"]
                    ),
                    "sample_rows": int(evidence_by_symbol[symbol]["rows"]),
                }
                for symbol in fallback_symbols
            ],
        },
    }
    if (
        invariant["rows"] != int(label_catalog["coverage"]["samples"])
        or any(
            invariant[key] != 0
            for key in (
                "pit_band_violations",
                "minimum_observation_violations",
                "strict_t_minus_1_violations",
                "signal_time_mismatches",
                "provider_raw_float32_bit_mismatches",
            )
        )
        or invariant["raw_aligned_official_rows"]
        != invariant["raw_merged_official_rows"]
    ):
        raise OutcomePopulationAuditError(f"population invariant failure: {invariant}")

    output = (root / config["roots"]["artifact_root"]).resolve()
    staging = output.parent / f".{output.name}.staging-{uuid.uuid4().hex}"
    if staging.exists() or staging.is_symlink():
        raise OutcomePopulationAuditError("unsafe staging path")
    staging.mkdir(parents=True)
    try:
        _write_csv(staging / "population_status_by_period.csv", status_period)
        _write_csv(staging / "population_status_by_date.csv", status_date)
        _write_csv(staging / "population_status_by_minute.csv", status_minute)
        _write_csv(staging / "population_status_by_industry.csv", status_industry)
        _write_csv(staging / "population_status_by_turnover.csv", status_turnover)
        _write_csv(staging / "independent_flags_by_period.csv", independent_flags)
        _write_csv(
            staging / "old_label_vs_v5_outcome_diagnostic.csv",
            parity_diagnostic,
        )
        _write_csv(staging / "signal_pool_center_comparison.csv", centers)
        _write_csv(staging / "pool_center_summary.csv", center_summary)
        _write_csv(staging / "locked_price_outcome_position.csv", locked_summary)
        pq.write_table(
            pa.Table.from_pandas(industry_centers, preserve_index=False),
            staging / "signal_industry_center_comparison.parquet",
            compression="zstd",
            row_group_size=131072,
        )
        row_columns = [
            "instrument",
            "symbol_position",
            "period",
            "signal_date",
            "signal_time",
            "calendar_index",
            "signal_offset",
            "entry_offset",
            "target_offset",
            "minute_slot",
            "industry_id",
            "industry_code",
            "turnover_mean_60_percent",
            "turnover_band",
            "signal_time_population_member",
            "period_mature",
            "execution_state",
            "original_label_status",
            "action_crossing",
            "entry_status_available",
            "target_status_available",
            "entry_suspended",
            "target_suspended",
            "entry_locked",
            "target_locked",
            "entry_price_valid",
            "target_price_valid",
            "raw_price_outcome_observed",
            "price_outcome_observed",
            "entry_vwap1",
            "target_vwap1",
            "raw_price_return",
            "price_return",
            "original_label_valid",
            "original_label_return",
            "survivor_outcome_member",
            "expanded_price_outcome_member",
            "corporate_action_raw_price_observed",
            "survivor_pool_count",
            "survivor_pool_center",
            "expanded_pool_count",
            "expanded_pool_center",
            "survivor_pool_relative_return",
            "expanded_pool_relative_return",
            "survivor_industry_count",
            "survivor_industry_center",
            "expanded_industry_count",
            "expanded_industry_center",
            "survivor_industry_relative_return",
            "expanded_industry_relative_return",
        ]
        _write_parquet_chunks(
            staging / "population_outcomes_120m.parquet",
            population,
            row_columns,
        )
        manifest = {
            "schema_version": MANIFEST_SCHEMA,
            "experiment_id": EXPERIMENT_ID,
            "decision": "PASS_V5_NO_TRAINING_OUTCOME_POPULATION_AUDIT_PRICE_RETURN_CONTRACT_READY",
            "config_sha256": sha256_file(config_path.resolve()),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "scope": config["scope"],
            "population_contract": config["population_contract"],
            "input_identities": config["inputs"],
            "physical_source_note": (
                "canonical bounded files contain dates outside the audit window; every parquet read used "
                "predicate filters trade_date >= 2025-04-01 and trade_date < 2026-04-01"
            ),
            "legacy_source_note": (
                "the legacy filtered snapshot manifest is provenance-only; its historical absolute paths "
                "were not resolved and its files were not byte-compared with the multi-year canonical source; "
                "14 canonical-manifest-missing symbols used the governed repository relocation explicitly"
            ),
            "raw_source_classes": source_classes,
            "price_outcome_semantics": {
                "raw_price_outcome_observed": (
                    "positive finite raw entry and target VWAP1 before execution censoring"
                ),
                "price_outcome_observed": (
                    "period mature, raw observed, and execution state NORMAL or entry/target limit-locked"
                ),
                "price_return": (
                    "raw price return on price_outcome_observed rows; null on all censored rows"
                ),
                "limit_locked_is_executable": False,
            },
            "execution_state_priority": [
                "SEGMENT_CUTOFF",
                "CORPORATE_ACTION_CROSSING",
                "SUSPENDED_OR_MISSING",
                "LIMIT_LOCKED",
                "NORMAL",
            ],
            "invariants": invariant,
            "old_label_parity_is_diagnostic_not_gate": True,
            "row_level_artifact": {
                "path": "population_outcomes_120m.parquet",
                "rows": len(population),
                "columns": row_columns,
                "signal_offset_semantics": "canonical signal offset; entry_offset = signal_offset + 2",
                "calendar_index_semantics": "alias of canonical signal_offset for prediction joins",
            },
            "coverage": {
                "sample_partitions": len(symbols),
                "signal_population_rows": len(population),
                "signal_times": int(population["signal_offset"].nunique()),
                "period_rows": {
                    str(key): int(value)
                    for key, value in population.groupby("period", observed=True)
                    .size()
                    .items()
                },
            },
            "execution": {
                "model_training": False,
                "checkpoint_selection": False,
                "feature_or_sequence_materialization": False,
                "april_or_later_read": False,
                "strategy_backtest_trading": False,
                "remote_push": False,
            },
        }
        manifest["files"] = _records(staging)
        _atomic_json(staging / "manifest.json", manifest)
        if output.exists():
            existing = (
                json.loads((output / "manifest.json").read_text(encoding="utf-8"))
                if (output / "manifest.json").is_file()
                else None
            )
            if existing == manifest:
                shutil.rmtree(staging)
            else:
                raise OutcomePopulationAuditError("existing V5 audit output differs")
        else:
            os.replace(staging, output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    documentation = (root / config["roots"]["documentation_root"]).resolve()
    documentation.mkdir(parents=True, exist_ok=True)
    report = _report(manifest, center_summary, status_period, locked_summary)
    _atomic_text(documentation / "OUTCOME_POPULATION_AUDIT.md", report)
    return output / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__)
        .resolve()
        .with_name("outcome_population_audit_contract.json"),
    )
    args = parser.parse_args()
    print(run(args.config))


if __name__ == "__main__":
    main()
