"""Construct the missing April 2026 PIT source facts for frozen V1 replay.

Only ``[2026-04-01, 2026-05-01)`` rows are selected from the external daily
vendor source.  Industry is intentionally *not* fetched from a later snapshot:
the last strictly-known March 31 effective assignment is carried forward, which
is conservative and point-in-time safe but may leave April reclassifications
unknown.  This module neither trains nor reads May/June data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c2_status_r2_v1 import (
    _fetch_cninfo_month,
    build_status_table_v1,
    classify_termination_events_v1,
)

APRIL_START = pd.Timestamp("2026-04-01")
APRIL_END = pd.Timestamp("2026-05-01")
DECISION = "PASS_V1_APRIL_PIT_SOURCE_CONSTRUCTED"
RAW_DAILY = Path(
    "/data1/lxl/workspace/datasets/.tmp/dataset/xianyu/full_20260724/"
    "行情数据(全量至20260724）/stock_daily.parquet"
)


class CourageStrictAprilPITError(RuntimeError):
    """Raised when the April PIT input closure cannot be constructed safely."""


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


def _record(root: Path, path: Path, kind: str, rows: int) -> dict[str, Any]:
    return {
        "kind": kind,
        "path": path.relative_to(root).as_posix(),
        "rows": rows,
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    pq.write_table(
        pa.Table.from_pandas(frame, preserve_index=False),
        temporary,
        compression="zstd",
        row_group_size=100_000,
    )
    os.replace(temporary, path)


def _read_daily(scope: set[str]) -> pd.DataFrame:
    if not RAW_DAILY.is_file() or RAW_DAILY.is_symlink():
        raise CourageStrictAprilPITError("external daily source is unavailable")
    columns = [
        "trade_date",
        "ts_code",
        "close",
        "vol",
        "turnover_rate",
        "turnover_rate_f",
        "total_share",
        "float_share",
        "free_share",
        "total_mv",
        "circ_mv",
        "is_st",
        "suspend_type",
        "up_limit",
        "down_limit",
    ]
    table = ds.dataset(RAW_DAILY, format="parquet").to_table(
        columns=columns,
        filter=(ds.field("trade_date") >= APRIL_START.to_pydatetime())
        & (ds.field("trade_date") < APRIL_END.to_pydatetime())
        & ds.field("ts_code").isin(sorted(scope)),
    )
    raw = table.to_pandas(ignore_metadata=True)
    raw["trade_date"] = pd.to_datetime(raw["trade_date"]).dt.normalize()
    if (
        raw.empty
        or raw["trade_date"].min() != APRIL_START
        or raw["trade_date"].max() != APRIL_END - pd.Timedelta(days=1)
    ):
        raise CourageStrictAprilPITError("bounded April raw-daily coverage drift")
    if (
        raw["trade_date"].ge(APRIL_END).any()
        or raw.duplicated(["ts_code", "trade_date"]).any()
    ):
        raise CourageStrictAprilPITError("raw daily boundary/key drift")
    return raw.sort_values(["trade_date", "ts_code"], kind="mergesort").reset_index(
        drop=True
    )


def _normalized_daily(raw: pd.DataFrame, ready: pd.Series) -> pd.DataFrame:
    frame = raw.copy()
    frame["daily_available_at"] = frame["trade_date"].map(ready)
    if frame["daily_available_at"].isna().any():
        raise CourageStrictAprilPITError("daily date missing from official April axis")
    result = pd.DataFrame(
        {
            "instrument": frame["ts_code"].astype(str),
            "session_date": frame["trade_date"],
            "daily_available_at": frame["daily_available_at"],
            "close_cny": pd.to_numeric(frame["close"], errors="coerce"),
            "volume_lots": pd.to_numeric(frame["vol"], errors="coerce"),
            "turnover_rate_percent": pd.to_numeric(
                frame["turnover_rate"], errors="coerce"
            ),
            "turnover_rate_f_percent": pd.to_numeric(
                frame["turnover_rate_f"], errors="coerce"
            ),
            "total_share_10k_shares": pd.to_numeric(
                frame["total_share"], errors="coerce"
            ),
            "float_share_10k_shares": pd.to_numeric(
                frame["float_share"], errors="coerce"
            ),
            "free_share_10k_shares": pd.to_numeric(
                frame["free_share"], errors="coerce"
            ),
            "total_mv_10k_cny": pd.to_numeric(frame["total_mv"], errors="coerce"),
            "circ_mv_10k_cny": pd.to_numeric(frame["circ_mv"], errors="coerce"),
        }
    )
    result["turnover_rate_unit_valid"] = result["turnover_rate_percent"].ge(0) & result[
        "turnover_rate_percent"
    ].lt(1000)
    result["turnover_rate_f_unit_valid"] = result["turnover_rate_f_percent"].ge(
        0
    ) & result["turnover_rate_f_percent"].lt(1000)
    result["total_mv_unit_valid"] = result["total_mv_10k_cny"].gt(0)
    result["circ_mv_unit_valid"] = result["circ_mv_10k_cny"].gt(0)
    result["strict_t_minus_1_source_use_authorized"] = True
    result["same_session_intraday_use_authorized"] = False
    if (
        result.duplicated(["instrument", "session_date"]).any()
        or result["same_session_intraday_use_authorized"].any()
    ):
        raise CourageStrictAprilPITError("normalized daily invariant drift")
    return result.sort_values(
        ["session_date", "instrument"], kind="mergesort"
    ).reset_index(drop=True)


def _april_industry(
    project_root: Path, scope: set[str], dates: pd.DatetimeIndex
) -> pd.DataFrame:
    source = (
        project_root
        / "data/absolute_return_direct_v1/source/daily_industry/daily_industry.parquet"
    )
    snapshot = pq.read_table(
        source, filters=[("session_date", "=", pd.Timestamp("2026-03-31"))]
    ).to_pandas()
    snapshot = snapshot.loc[snapshot["instrument"].isin(scope)].copy()
    if snapshot.duplicated("instrument").any():
        raise CourageStrictAprilPITError("March industry snapshot has duplicate key")
    # A delisted/absent historic row must remain explicit UNKNOWN rather than
    # borrowing a classification from an external later snapshot.
    missing = sorted(scope - set(snapshot["instrument"].astype(str)))
    if missing:
        unknown = pd.DataFrame(
            {
                "instrument": missing,
                "session_date": pd.Timestamp("2026-03-31"),
                "change_date": pd.NaT,
                "classification_standard_code": pd.NA,
                "industry_code": pd.NA,
                "sector_level2_code": pd.NA,
                "sector_level2_name": pd.NA,
                "industry_known": False,
                "same_change_date_use_authorized": False,
                "future_fill_authorized": False,
            }
        )
        snapshot = pd.concat([snapshot, unknown], ignore_index=True)
    parts = []
    for date in dates:
        block = snapshot.copy()
        block["session_date"] = pd.Timestamp(date)
        parts.append(block)
    result = pd.concat(parts, ignore_index=True).sort_values(
        ["session_date", "instrument"], kind="mergesort"
    )
    known = result["industry_known"].astype(bool)
    if result.loc[known, "change_date"].ge(result.loc[known, "session_date"]).any():
        raise CourageStrictAprilPITError(
            "carry-forward industry violates strict-before"
        )
    if (
        result["same_change_date_use_authorized"].any()
        or result["future_fill_authorized"].any()
    ):
        raise CourageStrictAprilPITError("industry authority drift")
    return result.reset_index(drop=True)


def build_april_pit_source_v1(
    *, project_root: Path, output_root: Path
) -> dict[str, Any]:
    """Create a standalone April source extension, never modifying frozen sources."""
    project_root = project_root.resolve()
    output_root = output_root.resolve()
    if output_root.exists():
        raise CourageStrictAprilPITError(
            f"April PIT extension already exists: {output_root}"
        )
    scope_path = (
        project_root
        / "data/absolute_return_direct_v1/source/mainboard_scope/mainboard_security_scope.parquet"
    )
    axis_path = (
        project_root
        / "data/absolute_return_direct_v1/source/official_axis/official_minute_axis.parquet"
    )
    scope_frame = pq.read_table(scope_path).to_pandas()
    scope = set(scope_frame["instrument"].astype(str))
    axis = pq.read_table(axis_path).to_pandas()
    axis["session_date"] = pd.to_datetime(axis["session_date"]).dt.normalize()
    april_axis = axis.loc[
        (axis["session_date"] >= APRIL_START) & (axis["session_date"] < APRIL_END)
    ].copy()
    # The frozen axis is only through March; the April calendar is constructed from
    # full_calendar by the replay builder, so construct the same official schedule here.
    if not april_axis.empty:
        raise CourageStrictAprilPITError(
            "frozen source axis unexpectedly contains April"
        )
    calendar = pq.read_table(
        project_root
        / "data/absolute_return_direct_v1/source/full_calendar/20260807T055950097364Z-72f9e5b6.parquet",
        filters=[("trade_date", ">=", APRIL_START), ("trade_date", "<", APRIL_END)],
    ).to_pandas()
    dates = pd.DatetimeIndex(
        sorted(
            pd.to_datetime(
                calendar.loc[
                    (calendar["exchange"] == "SSE_REFERENCE")
                    & (calendar["is_open"] == 1),
                    "trade_date",
                ]
            )
            .dt.normalize()
            .unique()
        )
    )
    if len(dates) != 21:
        raise CourageStrictAprilPITError("April official calendar coverage drift")
    ready = pd.Series(
        [pd.Timestamp(f"{date.date()} 15:01:00", tz="Asia/Shanghai") for date in dates],
        index=dates,
    )
    raw = _read_daily(scope)
    daily = _normalized_daily(raw, ready)
    announcements = _fetch_cninfo_month("2026-04-01~2026-04-30")
    termination_events = classify_termination_events_v1(
        announcements, admitted_instruments=scope
    )
    status = build_status_table_v1(
        daily=raw, session_ready=ready, termination_events=termination_events
    )
    industry = _april_industry(project_root, scope, dates)
    for name, frame, expected_rows in (
        ("daily", daily, len(raw)),
        ("status", status, len(raw)),
        ("industry", industry, len(scope) * len(dates)),
    ):
        observed_dates = pd.to_datetime(frame["session_date"]).dt.normalize()
        if (
            observed_dates.min() != APRIL_START
            or observed_dates.max() != APRIL_END - pd.Timedelta(days=1)
            or len(frame) != expected_rows
        ):
            raise CourageStrictAprilPITError(f"April {name} coverage drift")
    staging = output_root.parent / f".{output_root.name}.{uuid.uuid4().hex}.staging"
    staging.mkdir(parents=True)
    try:
        outputs = {
            "normalized_daily_april.parquet": daily,
            "effective_dated_status_april.parquet": status,
            "daily_industry_april.parquet": industry,
            "cninfo_termination_query_april.json": announcements,
        }
        records = []
        for name, frame in outputs.items():
            path = staging / name
            if isinstance(frame, pd.DataFrame):
                _write_parquet(path, frame)
            else:
                path.write_text(
                    json.dumps(frame, ensure_ascii=False, sort_keys=True, indent=2)
                    + "\n",
                    encoding="utf-8",
                )
            records.append(
                _record(staging, path, name.removesuffix("_april.parquet"), len(frame))
            )
        selected_raw_sha = _canonical_sha(
            {
                "rows": len(raw),
                "columns": list(raw.columns),
                "data": hashlib.sha256(
                    pd.util.hash_pandas_object(raw, index=False).values.tobytes()
                ).hexdigest(),
            }
        )
        records.sort(key=lambda value: value["path"])
        manifest = {
            "schema_version": "courage_strict_v1_april_pit_source_v1",
            "decision": DECISION,
            "run_id": "absolute_return_direct_v1",
            "interval": ["2026-04-01", "2026-05-01"],
            "may_read": False,
            "june_read": False,
            "external_daily_source": "xianyu_full_20260724_stock_daily.parquet",
            "external_daily_selected_april_rows_sha256": selected_raw_sha,
            "status_semantics": "same_v1_status_kernel_with_official_CNInfo_April_termination_snapshot; ST and unknown risk fail closed",
            "termination_events": [
                {
                    "instrument": item.instrument,
                    "announcement_time": item.announcement_time.isoformat(),
                    "announcement_id": item.announcement_id,
                    "title": item.title,
                }
                for item in termination_events
            ],
            "industry_semantics": "strict_known_as_of_2026-03-31_carry_forward; no_later_snapshot_or_future_fill",
            "files": records,
            "file_set_sha256": _canonical_sha(records),
        }
        manifest_path = staging / "_april_pit_source_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        os.sync()
        os.replace(staging, output_root)
        return manifest
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build_april_pit_source_v1(
                project_root=args.project_root, output_root=args.output_root
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
