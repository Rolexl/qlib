"""Build an isolated, inference-only April 2026 Courage Strict V1 provider.

The provider contains exactly a 1,200-official-minute March context plus April
sessions.  It never needs a May minute: heads whose target cannot mature before
``2026-05-01`` are individually masked, exactly as in the frozen label contract.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow import ipc

from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c2_official_axis_v1 import (
    build_official_minute_axis_for_dates_v1,
)
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c3_labels_v1 import (
    HORIZONS,
    build_symbol_sample_partition_v1,
)
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c3_membership_v1 import (
    build_membership_v1,
    build_signal_grid_v1,
)
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c4_features_v1 import (
    SECTOR_FEATURES,
    SLOW_FEATURES,
    STOCK_FEATURES,
    build_slow_context_v1,
    compute_sector_features_day_v1,
    compute_stock_features_v1,
)
from qlib.contrib.data.absolute_return_direct_v1.qlib_materializer import (
    _empty_values,
    _fill_axis_identity,
)

APRIL_START = pd.Timestamp("2026-04-01")
APRIL_END = pd.Timestamp("2026-05-01")
LOOKBACK = 1200
DECISION = "PASS_V1_APRIL_REPLAY_PROVIDER_MATERIALIZATION"


class CourageStrictAprilReplayError(RuntimeError):
    """Raised when the bounded April replay closure cannot be established."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def _write_bin(path: Path, values: np.ndarray) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = np.empty(len(values) + 1, dtype="<f4")
    payload[0] = 0.0
    payload[1:] = np.asarray(values, dtype="<f4")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("xb") as stream:
        payload.tofile(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return {
        "path": path,
        "rows": len(values),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _qlib(symbol: str) -> str:
    code, exchange = symbol.split(".")
    if exchange not in {"SH", "SZ"} or len(code) != 6:
        raise CourageStrictAprilReplayError(f"bad symbol: {symbol}")
    return f"{exchange}{code}"


def _read_table(
    path: Path,
    *,
    columns: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    date_column: str,
) -> pd.DataFrame:
    table = pq.read_table(
        path,
        columns=columns,
        filters=[(date_column, ">=", start), (date_column, "<", end)],
    )
    return table.to_pandas().reset_index()


def _build_april_axis(calendar_path: Path) -> pd.DataFrame:
    calendar = _read_table(
        calendar_path,
        columns=["trade_date", "exchange", "is_open"],
        start=APRIL_START,
        end=APRIL_END,
        date_column="trade_date",
    )
    calendar["trade_date"] = pd.to_datetime(calendar["trade_date"]).dt.normalize()
    dates = sorted(
        calendar.loc[
            calendar["exchange"].eq("SSE_REFERENCE") & calendar["is_open"].eq(1),
            "trade_date",
        ].unique()
    )
    if len(dates) not in {20, 21}:
        raise CourageStrictAprilReplayError("April official session count drift")
    return build_official_minute_axis_for_dates_v1(
        pd.DatetimeIndex(dates), exchanges=("SSE",)
    )


def _read_context_axis(path: Path) -> pd.DataFrame:
    with pa.memory_map(str(path), "r") as source:
        frame = ipc.open_file(source).read_all().to_pandas()
    frame["session_date"] = pd.to_datetime(frame["session_date"]).dt.normalize()
    frame = frame.sort_values(["session_date", "minute_slot"], kind="mergesort")
    if len(frame) < LOOKBACK:
        raise CourageStrictAprilReplayError("frozen provider lacks March context")
    return frame.iloc[-LOOKBACK:].copy()


def _minute_records(identity_path: Path) -> dict[str, dict[str, Any]]:
    value = json.loads(identity_path.read_text(encoding="utf-8"))
    records = {
        Path(item["relative_path"]).stem: item
        for item in value["files"]
        if item.get("roles") == ["one_minute_OHLCVA_bars"]
    }
    if len(records) != 3214:
        raise CourageStrictAprilReplayError("minute source identity coverage drift")
    return records


def _load_stock_arrays(
    *,
    path: Path,
    axis: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    status: pd.DataFrame,
    events: np.ndarray,
    quarantines: np.ndarray,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray, np.ndarray]:
    bars = _read_table(
        path,
        columns=[
            "trade_date",
            "trade_time",
            "open",
            "high",
            "low",
            "close",
            "vol",
            "amount",
        ],
        start=start,
        end=end,
        date_column="trade_date",
    )
    lookup = pd.Series(
        axis["global_minute_offset"].to_numpy(),
        index=pd.to_datetime(axis["minute_window_end"], utc=True)
        .dt.tz_convert("Asia/Shanghai")
        .dt.tz_localize(None)
        .astype("int64"),
    )
    offsets = (
        pd.to_datetime(bars["trade_time"], errors="coerce").astype("int64").map(lookup)
    )
    raw = [np.full(len(axis), np.nan, dtype=np.float64) for _ in range(6)]
    selected = offsets.notna()
    for target, column in zip(
        raw, ("open", "high", "low", "close", "vol", "amount"), strict=True
    ):
        target[offsets.loc[selected].to_numpy(dtype=np.int64)] = pd.to_numeric(
            bars.loc[selected, column], errors="coerce"
        ).to_numpy(dtype=np.float64)
    status = status.copy()
    status["session_date"] = pd.to_datetime(status["session_date"]).dt.normalize()
    status = status.set_index("session_date")
    dates = pd.DatetimeIndex(axis["session_date"])
    suspended = (
        status["is_suspended"]
        .reindex(dates)
        .astype("boolean")
        .fillna(True)
        .to_numpy(dtype=bool)
    )
    upper = status["limit_up_price"].reindex(dates).to_numpy(dtype=np.float64)
    lower = status["limit_down_price"].reindex(dates).to_numpy(dtype=np.float64)
    raw_matrix = np.column_stack(raw).astype(np.float32, copy=False)
    raw_available = np.isfinite(raw_matrix).all(axis=1)
    _, high, low, close, volume, amount = [value.copy() for value in raw]
    locked = (
        np.isfinite(close)
        & np.isclose(close, high, rtol=0.0, atol=1e-10)
        & np.isclose(close, low, rtol=0.0, atol=1e-10)
    )
    locked &= (np.isfinite(upper) & np.isclose(close, upper, rtol=0.0, atol=0.005)) | (
        np.isfinite(lower) & np.isclose(close, lower, rtol=0.0, atol=0.005)
    )
    feature_inputs = (close, high, low, volume, amount)
    for value in feature_inputs:
        value[suspended | locked] = np.nan
    return (
        compute_stock_features_v1(
            close=close,
            high=high,
            low=low,
            volume=volume,
            amount=amount,
            event_offsets=events,
            quarantine_offsets=quarantines,
        ),
        raw_matrix,
        raw_available,
    )


def _source_paths(root: Path) -> dict[str, Path]:
    """Return only project-owned source facts; raw vendor paths never appear."""
    source = root / "data/absolute_return_direct_v1/source"
    result = {
        "scope": source / "mainboard_scope/mainboard_security_scope.parquet",
        "calendar": source / "full_calendar/20260807T055950097364Z-72f9e5b6.parquet",
        "daily": source / "normalized_daily/normalized_daily.parquet",
        "status": source / "normalized_status/effective_dated_status.parquet",
        "industry": source / "daily_industry/daily_industry.parquet",
        "actions": source
        / "accepted_actions/accepted_effective_dated_corporate_actions.parquet",
        "quarantines": source
        / "quarantined_actions/quarantined_factor_changes.parquet",
        "extended_quarantines": root
        / "data/absolute_return_direct_v1/may_postterminal_source"
        / "authorization-824053b3bea48307585648fa"
        / "quarantined_factor_changes_april_may.parquet",
        "identity": source / "source_identity_manifest/_source_identity_manifest.json",
        "minutes": source / "minute_snapshot/stock_1min",
        "frozen_axis": root
        / "artifacts/absolute_return_direct_v1/stages/features/sequence-4ccbebe2edc87b6dbb0bdba3/official_axis.arrow",
        "frozen_provider": root / "data/absolute_return_direct_v1/qlib_provider",
        "april_pit": root / "data/absolute_return_direct_v1/source/april_pit_extension_v1",
    }
    missing = [str(path) for path in result.values() if not path.exists()]
    if missing:
        raise CourageStrictAprilReplayError(
            f"project-owned source fact missing: {missing}"
        )
    return result


def _date_bounded(
    path: Path, columns: list[str], start: pd.Timestamp, end: pd.Timestamp, column: str
) -> pd.DataFrame:
    """One mandatory bounded read.  Its upper bound is always May 1 exclusive."""
    if end != APRIL_END:
        raise CourageStrictAprilReplayError(
            "April source closure must end at May 1 exclusive"
        )
    return _read_table(path, columns=columns, start=start, end=end, date_column=column)


def _extension_path(paths: dict[str, Path], name: str) -> Path:
    values = {
        "daily": "normalized_daily_april.parquet",
        "status": "effective_dated_status_april.parquet",
        "industry": "daily_industry_april.parquet",
    }
    path = paths["april_pit"] / values[name]
    if not path.is_file() or path.is_symlink():
        raise CourageStrictAprilReplayError(f"April PIT extension file missing: {name}")
    return path


def _combined_pit_source(
    paths: dict[str, Path],
    *,
    name: str,
    start: pd.Timestamp,
    columns: list[str],
    date_column: str,
) -> pd.DataFrame:
    """Combine frozen history and independent April extension with no overlap."""
    historic = _date_bounded(paths[name], columns, start, APRIL_END, date_column)
    april = _date_bounded(
        _extension_path(paths, name), columns, APRIL_START, APRIL_END, date_column
    )
    frame = pd.concat([historic, april], ignore_index=True)
    observed = pd.to_datetime(frame[date_column]).dt.normalize()
    if (observed >= APRIL_END).any() or not (observed >= APRIL_START).any():
        raise CourageStrictAprilReplayError(f"combined {name} April boundary drift")
    return frame


def _assert_april_pit_source_coverage(paths: dict[str, Path]) -> None:
    """Fail before any minute scan when a required April PIT fact is absent."""
    expected = APRIL_END - pd.Timedelta(days=1)
    missing: list[str] = []
    manifest = paths["april_pit"] / "_april_pit_source_manifest.json"
    if not manifest.is_file():
        raise CourageStrictAprilReplayError("April PIT extension manifest is absent")
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if (
        metadata.get("decision") != "PASS_V1_APRIL_PIT_SOURCE_CONSTRUCTED"
        or metadata.get("interval") != ["2026-04-01", "2026-05-01"]
        or metadata.get("may_read") is not False
        or metadata.get("june_read") is not False
    ):
        raise CourageStrictAprilReplayError("April PIT extension identity drift")
    for name, column in (
        ("daily", "session_date"),
        ("status", "session_date"),
        ("industry", "session_date"),
    ):
        maximum = (
            pq.read_table(_extension_path(paths, name), columns=[column])
            .column(0)
            .to_pandas()
            .max()
        )
        if pd.isna(maximum) or pd.Timestamp(maximum).normalize() < expected:
            missing.append(f"{name}: max={maximum}")
    if missing:
        raise CourageStrictAprilReplayError(
            "April replay blocked: required project-owned PIT source fact does not cover April; "
            + "; ".join(missing)
        )


def _industry_map(frame: pd.DataFrame) -> dict[tuple[str, pd.Timestamp], str | None]:
    if frame.duplicated(["instrument", "session_date"]).any():
        raise CourageStrictAprilReplayError("industry daily key duplication")
    return {
        (str(row.instrument), pd.Timestamp(row.session_date).normalize()): (
            str(row.sector_level2_code)
            if bool(row.industry_known) and pd.notna(row.sector_level2_code)
            else None
        )
        for row in frame.itertuples(index=False)
    }


def _event_offsets(
    frame: pd.DataFrame, axis: pd.DataFrame, column: str
) -> dict[str, np.ndarray]:
    dates = pd.to_datetime(frame[column], errors="coerce").dt.normalize()
    first = (
        axis.groupby("session_date", sort=True)["global_minute_offset"].min().to_dict()
    )
    result: dict[str, list[int]] = {}
    for symbol, date in zip(frame["instrument"].astype(str), dates, strict=True):
        if pd.isna(date) or date not in first:
            continue
        result.setdefault(symbol, []).append(int(first[date]))
    return {key: np.unique(value).astype(np.int64) for key, value in result.items()}


def _date_rows(axis: pd.DataFrame) -> dict[pd.Timestamp, np.ndarray]:
    return {
        pd.Timestamp(date).normalize(): group.index.to_numpy(dtype=np.int64)
        for date, group in axis.groupby("session_date", sort=True)
    }


def _timestamp_index(axis: pd.DataFrame) -> dict[int, int]:
    ts = pd.to_datetime(axis["feature_ready_time"], utc=True).astype("int64").to_numpy()
    if len(np.unique(ts)) != len(ts) or np.any(np.diff(ts) <= 0):
        raise CourageStrictAprilReplayError(
            "replay calendar is not strictly increasing"
        )
    return {int(value): index for index, value in enumerate(ts)}


def _write_symbol(
    *,
    staging: Path,
    symbol: str,
    axis: pd.DataFrame,
    stock: tuple[np.ndarray, np.ndarray, np.ndarray],
    raw_bars: tuple[np.ndarray, np.ndarray],
    sector_by_date: dict[
        pd.Timestamp, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    ],
    industry: dict[tuple[str, pd.Timestamp], str | None],
    membership: pd.DataFrame,
    slow: pd.DataFrame,
    samples: pd.DataFrame,
    industry_ids: dict[str, int],
    sessions: list[pd.Timestamp],
) -> tuple[list[dict[str, Any]], int]:
    values = _empty_values(len(axis))
    _fill_axis_identity(values, axis)
    raw_values, raw_available = raw_bars
    for column, field in enumerate(
        ("open", "high", "low", "close", "volume", "amount")
    ):
        values[field][:] = raw_values[:, column]
    values["bar_available"][:] = raw_available.astype(np.float32)
    values["bar_data_missing"][:] = (~raw_available).astype(np.float32)
    stock_values, stock_available, stock_missing = stock
    for index, feature in enumerate(STOCK_FEATURES):
        values[feature][:] = np.where(
            stock_available[:, index] & ~stock_missing[:, index],
            stock_values[:, index],
            0.0,
        )
        values[f"{feature}__available"][:] = stock_available[:, index].astype(
            np.float32
        )
        values[f"{feature}__data_missing"][:] = stock_missing[:, index].astype(
            np.float32
        )
    session_rows = _date_rows(axis)
    for date, indices in session_rows.items():
        code = industry.get((symbol, date))
        state = sector_by_date.get(date, {}).get(code) if code else None
        if state is None:
            continue
        output, available, missing, _ = state
        for index, feature in enumerate(SECTOR_FEATURES):
            values[feature][indices] = np.where(
                available[:, index] & ~missing[:, index], output[:, index], 0.0
            )
            values[f"{feature}__available"][indices] = available[:, index].astype(
                np.float32
            )
            values[f"{feature}__data_missing"][indices] = missing[:, index].astype(
                np.float32
            )
    for row in membership.itertuples(index=False):
        values["pit_member"][
            session_rows[pd.Timestamp(row.signal_date).normalize()]
        ] = 1.0
    for row in slow.itertuples(index=False):
        indices = session_rows[pd.Timestamp(row.signal_date).normalize()]
        for feature in SLOW_FEATURES:
            available = bool(getattr(row, f"{feature}__available"))
            missing = bool(getattr(row, f"{feature}__data_missing"))
            raw = float(getattr(row, feature))
            values[feature][indices] = (
                raw if available and not missing and np.isfinite(raw) else 0.0
            )
            values[f"{feature}__available"][indices] = float(available)
            values[f"{feature}__data_missing"][indices] = float(missing)
    calendar_index = _timestamp_index(axis)
    sample_rows = 0
    for row in samples.itertuples(index=False):
        index = calendar_index.get(
            int(pd.Timestamp(row.signal_time).tz_convert("UTC").value), -1
        )
        if index < 0:
            raise CourageStrictAprilReplayError(
                "April sample signal is outside replay calendar"
            )
        sample_rows += 1
        values["sample_present"][index] = 1.0
        known = bool(row.industry_known)
        code = str(row.industry_code) if known and pd.notna(row.industry_code) else ""
        values["industry_known"][index] = float(known)
        values["industry_id"][index] = float(industry_ids.get(code, 0) if known else 0)
        for horizon in HORIZONS:
            target = float(getattr(row, f"gross_return_vwap1_{horizon}m"))
            valid = bool(
                getattr(row, f"objective_gross_valid_vwap1_{horizon}m")
            ) and np.isfinite(target)
            target_index = int(
                getattr(row, f"target_global_minute_offset_vwap1_{horizon}m")
            )
            available_time = pd.Timestamp(
                getattr(row, f"label_target_available_time_vwap1_{horizon}m")
            )
            available_index = calendar_index.get(
                int(available_time.tz_convert("UTC").value), -1
            )
            valid = valid and 0 <= target_index < len(axis) and available_index >= 0
            values[f"label_return_{horizon}"][index] = target if valid else 0.0
            values[f"label_valid_{horizon}"][index] = float(valid)
            values[f"label_target_end_index_{horizon}"][index] = float(
                target_index if valid else 0
            )
            values[f"label_available_index_{horizon}"][index] = float(
                available_index if valid else 0
            )
    directory = staging / "features" / _qlib(symbol).lower()
    records: list[dict[str, Any]] = []
    for field in sorted(values):
        record = _write_bin(directory / f"{field.lower()}.1min.bin", values[field])
        record.update({"kind": "feature_bin", "instrument": symbol, "field": field})
        record["path"] = Path(record["path"]).relative_to(staging).as_posix()
        records.append(record)
    return records, sample_rows


def build_april_replay_provider_v1(
    *, project_root: Path, output_root: Path, workers: int = 32
) -> dict[str, Any]:
    """Materialize an isolated April-only provider without May/June reads."""
    root = project_root.resolve()
    output = output_root.resolve()
    if output.exists():
        raise CourageStrictAprilReplayError(f"replay output already exists: {output}")
    paths = _source_paths(root)
    _assert_april_pit_source_coverage(paths)
    april_axis = _build_april_axis(paths["calendar"])
    context = _read_context_axis(paths["frozen_axis"])
    context = context.sort_values("feature_ready_time", kind="mergesort").reset_index(
        drop=True
    )
    axis = pd.concat([context, april_axis], ignore_index=True)
    axis["global_minute_offset"] = np.arange(len(axis), dtype=np.int64)
    if len(axis) != LOOKBACK + len(april_axis):
        raise CourageStrictAprilReplayError("April replay axis count drift")
    source_start = pd.Timestamp(axis["session_date"].min()).normalize()
    scope = pq.read_table(paths["scope"]).to_pandas()
    symbols = sorted(scope["instrument"].astype(str))
    daily = _combined_pit_source(
        paths,
        name="daily",
        columns=list(pq.read_schema(paths["daily"]).names),
        start=source_start - pd.Timedelta(days=420),
        date_column="session_date",
    )
    status = _combined_pit_source(
        paths,
        name="status",
        columns=list(pq.read_schema(paths["status"]).names),
        start=source_start,
        date_column="session_date",
    )
    industry_frame = _combined_pit_source(
        paths,
        name="industry",
        columns=list(pq.read_schema(paths["industry"]).names),
        start=source_start,
        date_column="session_date",
    )
    action_history_start = source_start - pd.Timedelta(days=420)
    action_frame = _date_bounded(
        paths["actions"],
        list(pq.read_schema(paths["actions"]).names),
        action_history_start,
        APRIL_END,
        "ex_date",
    )
    quarantine_frame = _date_bounded(
        paths["quarantines"],
        list(pq.read_schema(paths["quarantines"]).names),
        action_history_start,
        APRIL_END,
        "factor_change_date",
    )
    if paths.get("extended_quarantines", Path("/__absent__")).is_file():
        extension = _date_bounded(
            paths["extended_quarantines"],
            list(pq.read_schema(paths["extended_quarantines"]).names),
            max(source_start, APRIL_START),
            APRIL_END,
            "factor_change_date",
        )
        quarantine_frame = pd.concat(
            [quarantine_frame, extension], ignore_index=True
        ).drop_duplicates(["instrument", "factor_change_date"], keep="last")
    full_calendar = _date_bounded(
        paths["calendar"],
        ["trade_date", "exchange", "is_open"],
        source_start - pd.Timedelta(days=550),
        APRIL_END,
        "trade_date",
    )
    full_open_dates = (
        pd.DatetimeIndex(
            pd.to_datetime(
                full_calendar.loc[
                    (full_calendar.exchange == "SSE_REFERENCE")
                    & (full_calendar.is_open == 1),
                    "trade_date",
                ]
            )
        )
        .sort_values()
        .to_numpy(dtype="datetime64[D]")
    )
    april_dates = pd.DatetimeIndex(sorted(april_axis["session_date"].unique()))
    membership = build_membership_v1(
        scope=scope,
        daily=daily,
        status=status,
        full_open_dates=full_open_dates,
        signal_dates=april_dates,
        role_by_date={date: "development_replay" for date in april_dates},
    )
    selected_symbols = sorted(membership["instrument"].unique())
    if not selected_symbols:
        raise CourageStrictAprilReplayError("April PIT turnover membership is empty")
    grid = build_signal_grid_v1(axis=axis, signal_dates=april_dates, stride=1)
    industry_lookup = _industry_map(
        industry_frame.loc[industry_frame.instrument.isin(symbols)].copy()
    )
    events = _event_offsets(action_frame, axis, "ex_date")
    quarantines = _event_offsets(quarantine_frame, axis, "factor_change_date")
    status_groups = {
        key: group for key, group in status.groupby("instrument", sort=False)
    }
    records = _minute_records(paths["identity"])
    if set(symbols) - set(records):
        raise CourageStrictAprilReplayError(
            "minute identity does not cover mainboard scope"
        )
    empty_status = pd.DataFrame(columns=status.columns)
    stock_values = np.zeros(
        (len(symbols), len(axis), len(STOCK_FEATURES)), dtype=np.float32
    )
    stock_available = np.zeros_like(stock_values, dtype=bool)
    stock_missing = np.zeros_like(stock_values, dtype=bool)
    symbol_index = {symbol: index for index, symbol in enumerate(symbols)}

    def load(
        symbol: str,
    ) -> tuple[
        str,
        tuple[np.ndarray, np.ndarray, np.ndarray],
        np.ndarray,
        np.ndarray,
    ]:
        item = records[symbol]
        path = paths["minutes"] / str(item["relative_path"])
        if not path.is_file() or _sha256(path) != str(item["sha256"]):
            raise CourageStrictAprilReplayError(f"minute source SHA drift: {symbol}")
        features, raw, raw_available = _load_stock_arrays(
            path=path,
            axis=axis,
            start=source_start,
            end=APRIL_END,
            status=status_groups.get(symbol, empty_status),
            events=events.get(symbol, np.empty(0, dtype=np.int64)),
            quarantines=quarantines.get(symbol, np.empty(0, dtype=np.int64)),
        )
        return symbol, features, raw, raw_available

    raw_values = np.full((len(symbols), len(axis), 6), np.nan, dtype=np.float32)
    raw_available = np.zeros((len(symbols), len(axis)), dtype=bool)

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futures = [pool.submit(load, symbol) for symbol in symbols]
        for complete, future in enumerate(as_completed(futures), start=1):
            symbol, result, raw, observed = future.result()
            index = symbol_index[symbol]
            stock_values[index], stock_available[index], stock_missing[index] = result
            raw_values[index] = raw
            raw_available[index] = observed
            if complete % 200 == 0 or complete == len(futures):
                print(
                    f"April replay feature state {complete}/{len(futures)}", flush=True
                )
    dates = pd.DatetimeIndex(axis["session_date"].unique())
    list_dates = pd.to_datetime(
        scope.set_index("instrument").reindex(symbols)["list_date"]
    ).to_numpy("datetime64[D]")
    delist_dates = pd.to_datetime(
        scope.set_index("instrument").reindex(symbols)["delist_date"]
    ).to_numpy("datetime64[D]")
    starts = (
        axis.groupby("session_date", sort=True).head(1).index.to_numpy(dtype=np.int64)
    )
    sector_by_date: dict[
        pd.Timestamp, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    ] = {}
    for date, offset in zip(dates, starts, strict=True):
        day = np.datetime64(pd.Timestamp(date).date())
        active = (list_dates <= day) & (np.isnat(delist_dates) | (delist_dates >= day))
        codes = np.asarray(
            [
                industry_lookup.get((symbol, pd.Timestamp(date).normalize()))
                for symbol in symbols
            ],
            dtype=object,
        )
        sector_by_date[pd.Timestamp(date).normalize()] = compute_sector_features_day_v1(
            stock_values=stock_values[:, offset : offset + 240],
            stock_available=stock_available[:, offset : offset + 240],
            stock_missing=stock_missing[:, offset : offset + 240],
            sector_codes=codes,
            active_symbols=active,
        )
    slow = build_slow_context_v1(
        membership=membership,
        daily=daily.loc[daily.instrument.isin(selected_symbols)],
        official_dates=pd.DatetimeIndex(full_open_dates),
        actions=action_frame,
        quarantined_actions=quarantine_frame,
    )
    frozen_vocab = json.loads(
        (paths["frozen_provider"] / "industry_vocabulary.json").read_text(
            encoding="utf-8"
        )
    )
    industry_ids = {
        str(key): int(value) for key, value in frozen_vocab.items() if key != "UNKNOWN"
    }
    membership_groups = {
        key: group for key, group in membership.groupby("instrument", sort=False)
    }
    slow_groups = {key: group for key, group in slow.groupby("instrument", sort=False)}
    bars_start = source_start
    cutoffs = {"development_replay": pd.Timestamp("2026-05-01", tz="Asia/Shanghai")}
    samples: dict[str, pd.DataFrame] = {}
    label_status_counts: dict[str, dict[str, int]] = {
        str(horizon): {} for horizon in HORIZONS
    }
    for complete, symbol in enumerate(selected_symbols, start=1):
        path = paths["minutes"] / str(records[symbol]["relative_path"])
        bars = _read_table(
            path,
            columns=[
                "trade_date",
                "trade_time",
                "open",
                "high",
                "low",
                "close",
                "vol",
                "amount",
            ],
            start=bars_start,
            end=APRIL_END,
            date_column="trade_date",
        )
        accepted_dates = pd.to_datetime(
            action_frame.loc[action_frame.instrument.eq(symbol), "ex_date"]
        ).to_numpy(dtype="datetime64[ns]")
        quarantined_dates = pd.to_datetime(
            quarantine_frame.loc[
                quarantine_frame.instrument.eq(symbol), "factor_change_date"
            ]
        ).to_numpy(dtype="datetime64[ns]")
        crossing_dates = np.unique(np.concatenate([accepted_dates, quarantined_dates]))
        frame, label_evidence = build_symbol_sample_partition_v1(
            instrument=symbol,
            membership=membership_groups[symbol],
            grid=grid,
            axis=axis,
            bars=bars,
            industry=industry_frame.loc[industry_frame.instrument.eq(symbol)],
            daily_status=status_groups.get(symbol, empty_status),
            action_dates=crossing_dates,
            role_cutoffs=cutoffs,
        )
        samples[symbol] = frame
        for horizon, counts in label_evidence["status_counts"].items():
            target = label_status_counts[str(horizon)]
            for status_name, count in counts.items():
                target[status_name] = target.get(status_name, 0) + int(count)
        if complete % 200 == 0 or complete == len(selected_symbols):
            print(f"April replay labels {complete}/{len(selected_symbols)}", flush=True)
    staging = output.parent / f".{output.name}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    all_records: list[dict[str, Any]] = []
    try:
        calendar_path = staging / "calendars/1min.txt"
        calendar_path.parent.mkdir()
        calendar_path.write_text(
            "\n".join(
                pd.to_datetime(axis.feature_ready_time, utc=True)
                .dt.tz_convert("Asia/Shanghai")
                .dt.strftime("%Y-%m-%d %H:%M:%S")
            )
            + "\n",
            encoding="utf-8",
        )
        all_records.append(
            {
                "kind": "calendar",
                "path": "calendars/1min.txt",
                "rows": len(axis),
                "bytes": calendar_path.stat().st_size,
                "sha256": _sha256(calendar_path),
            }
        )
        axis_path = staging / "official_axis.parquet"
        axis.loc[
            :,
            [
                "session_date",
                "minute_slot",
                "session",
                "minute_in_session",
                "minute_window_start",
                "minute_window_end",
                "feature_ready_time",
            ],
        ].to_parquet(axis_path, index=False, compression="zstd")
        all_records.append(
            {
                "kind": "official_axis",
                "path": "official_axis.parquet",
                "rows": len(axis),
                "bytes": axis_path.stat().st_size,
                "sha256": _sha256(axis_path),
            }
        )
        session_list = [pd.Timestamp(value).normalize() for value in dates]

        def write(symbol: str) -> tuple[list[dict[str, Any]], int]:
            index = symbol_index[symbol]
            return _write_symbol(
                staging=staging,
                symbol=symbol,
                axis=axis,
                stock=(
                    stock_values[index],
                    stock_available[index],
                    stock_missing[index],
                ),
                raw_bars=(raw_values[index], raw_available[index]),
                sector_by_date=sector_by_date,
                industry=industry_lookup,
                membership=membership_groups[symbol],
                slow=slow_groups[symbol],
                samples=samples[symbol],
                industry_ids=industry_ids,
                sessions=session_list,
            )

        with ThreadPoolExecutor(max_workers=max(1, min(int(workers), 32))) as pool:
            futures = [pool.submit(write, symbol) for symbol in selected_symbols]
            sample_total = 0
            for complete, future in enumerate(as_completed(futures), start=1):
                output_records, sample_count = future.result()
                all_records.extend(output_records)
                sample_total += sample_count
                if complete % 100 == 0 or complete == len(futures):
                    print(f"April replay bins {complete}/{len(futures)}", flush=True)
        inst = staging / "instruments/all.txt"
        inst.parent.mkdir()
        first = pd.Timestamp(axis.iloc[0].feature_ready_time).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        last = pd.Timestamp(axis.iloc[-1].feature_ready_time).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        inst.write_text(
            "\n".join(
                f"{_qlib(symbol)}\t{first}\t{last}" for symbol in selected_symbols
            )
            + "\n",
            encoding="utf-8",
        )
        all_records.append(
            {
                "kind": "instruments_all",
                "path": "instruments/all.txt",
                "rows": len(selected_symbols),
                "bytes": inst.stat().st_size,
                "sha256": _sha256(inst),
            }
        )
        vocab_path = staging / "industry_vocabulary.json"
        vocab_path.write_text(
            json.dumps(frozen_vocab, ensure_ascii=False, sort_keys=True, indent=2)
            + "\n",
            encoding="utf-8",
        )
        all_records.append(
            {
                "kind": "industry_vocabulary",
                "path": "industry_vocabulary.json",
                "rows": len(frozen_vocab),
                "bytes": vocab_path.stat().st_size,
                "sha256": _sha256(vocab_path),
            }
        )
        all_records.sort(key=lambda value: str(value["path"]))
        frozen_catalog = (
            paths["frozen_provider"] / "_courage_strict_v1_qlib_catalog.json"
        )
        manifest = {
            "schema_version": "courage_strict_v1_april_replay_provider_v1",
            "decision": DECISION,
            "run_id": "absolute_return_direct_v1",
            "provider_scope": [str(source_start.date()), "2026-05-01"],
            "development_replay_scope": ["2026-04-01", "2026-05-01"],
            "may_read": False,
            "june_read": False,
            "training_executed": False,
            "checkpoint_selection_executed": False,
            "frozen_context_provider_catalog_sha256": _sha256(frozen_catalog),
            "coverage": {
                "calendar_sessions": len(dates),
                "calendar_rows": len(axis),
                "instruments": len(selected_symbols),
                "membership_rows": len(membership),
                "sample_rows": sample_total,
                "label_status_counts": label_status_counts,
                "fields_per_instrument": len(all_records)
                // max(1, len(selected_symbols)),
            },
            "source_closure": {
                "all_date_bounded_reads_end_exclusive": "2026-05-01",
                "raw_minute_may_read": False,
                "june_read": False,
            },
            "files": all_records,
            "file_set_sha256": _canonical_sha(all_records),
        }
        catalog = staging / "_courage_strict_v1_qlib_catalog.json"
        catalog.write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        os.sync()
        os.replace(staging, output)
        return manifest
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    print(
        json.dumps(
            build_april_replay_provider_v1(
                project_root=args.project_root,
                output_root=args.output_root,
                workers=args.workers,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
