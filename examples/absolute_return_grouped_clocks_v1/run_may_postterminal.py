"""Build and evaluate the frozen grouped-clock checkpoint on May 2026 once.

This is a post-terminal evaluation.  It cannot alter the accepted April
failure, select a checkpoint, fit a scaler, train, or read June and later.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from pyarrow import ipc
from torch.utils.data import DataLoader, Subset

from qlib.contrib.data.absolute_return_direct_v1 import april_replay as replay
from qlib.contrib.data.absolute_return_direct_v1.april_pit_source import (
    _normalized_daily,
    _write_parquet,
)
from qlib.contrib.data.absolute_return_direct_v1.dataset import CourageStrictV1Dataset
from qlib.contrib.data.absolute_return_direct_v1.evaluate import evaluate_predictions
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c2_corporate_action_r4_v1 import (
    build_quarantine_v1,
)
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c2_official_axis_v1 import (
    build_official_minute_axis_for_dates_v1,
)
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c2_status_r2_v1 import (
    _fetch_cninfo_month,
    build_status_table_v1,
    classify_termination_events_v1,
)
from qlib.contrib.model.absolute_return_grouped_clocks_v1 import enrich_metrics
from qlib.contrib.model.absolute_return_direct_v1 import _forward, _move
from qlib.contrib.model.patchtst_absolute_return_grouped_clocks_v1 import (
    PatchTSTCourageStrictGroupedClocksV1,
)
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import HORIZONS_V1

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/absolute_return_grouped_clocks_v1/may_postterminal_config.json"
OPERATOR_STATEMENT = "打开5月，因为我后面还有6-7-8月数据可用。"
MAY_START = pd.Timestamp("2026-05-01")
MAY_END = pd.Timestamp("2026-06-01")
SOURCE_BASE = ROOT / "data/absolute_return_direct_v1/may_postterminal_source"
PROVIDER_BASE = ROOT / "data/absolute_return_direct_v1/may_postterminal_provider"
OUTPUT_BASE = (
    ROOT / "artifacts/absolute_return_grouped_clocks_v1/may_postterminal_evaluation"
)
RAW_ROOT = Path("/data1/lxl/workspace/datasets/.tmp/dataset/xianyu")
RAW_MINUTES = RAW_ROOT / "full_20260724/行情数据(全量至20260724）/stock_1min"
RAW_DAILY = RAW_ROOT / "full_20260724/行情数据(全量至20260724）/stock_daily.parquet"
TRUE_AUTHORITIES = {
    "execution_authorized",
    "may_source_import_authorized",
    "may_provider_materialization_authorized",
    "may_frozen_inference_authorized",
    "may_metric_publication_authorized",
}
FALSE_AUTHORITIES = {
    "training_authorized",
    "checkpoint_selection_authorized",
    "scaler_fit_authorized",
    "june_read_authorized",
    "july_read_authorized",
    "august_read_authorized",
    "refit_authorized",
    "strategy_authorized",
    "backtest_authorized",
    "trading_authorized",
    "remote_push_authorized",
}


class MayPostterminalError(RuntimeError):
    """Raised when the bounded May evidence closure is not exact."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _controls(authorization_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    authorization = json.loads(authorization_path.read_text(encoding="utf-8"))
    if (
        config.get("operator_statement") != OPERATOR_STATEMENT
        or config.get("scope") != ["2026-05-01", "2026-06-01"]
        or config.get("evaluation", {}).get(
            "may_cannot_rescue_or_change_april_terminal_decision"
        )
        is not True
        or config.get("evaluation", {}).get("checkpoint_or_model_selection_from_may")
        is not False
    ):
        raise MayPostterminalError("May config identity drift")
    checkpoint = ROOT / config["checkpoint"]["path"]
    terminal = ROOT / config["april_terminal"]["path"]
    if (
        _sha256(checkpoint) != config["checkpoint"]["sha256"]
        or json.loads(terminal.read_text())["decision"]
        != config["april_terminal"]["decision"]
    ):
        raise MayPostterminalError("frozen checkpoint/April terminal drift")
    if authorization.get("operator_statement") != OPERATOR_STATEMENT:
        raise MayPostterminalError("operator statement drift")
    if (
        authorization.get("operator_statement_sha256")
        != hashlib.sha256(OPERATOR_STATEMENT.encode()).hexdigest()
    ):
        raise MayPostterminalError("operator statement SHA drift")
    if authorization.get("one_time_authorization") is not True:
        raise MayPostterminalError("authorization must be one-time")
    if authorization.get("consumed_when_final_manifest_written") is not True:
        raise MayPostterminalError("authorization lifecycle drift")
    if authorization.get("config") != {
        "path": CONFIG.relative_to(ROOT).as_posix(),
        "sha256": _sha256(CONFIG),
    }:
        raise MayPostterminalError("authorization config pin drift")
    runner = Path(__file__).resolve()
    if authorization.get("runner") != {
        "path": runner.relative_to(ROOT).as_posix(),
        "sha256": _sha256(runner),
    }:
        raise MayPostterminalError("authorization runner pin drift")
    authorities = authorization.get("authorities")
    if not isinstance(authorities, dict) or set(authorities) != (
        TRUE_AUTHORITIES | FALSE_AUTHORITIES
    ):
        raise MayPostterminalError("authorization authority-key drift")
    if any(authorities[key] is not True for key in TRUE_AUTHORITIES) or any(
        authorities[key] is not False for key in FALSE_AUTHORITIES
    ):
        raise MayPostterminalError("authorization scope drift")
    return config, authorization


def _calendar_dates(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    path = (
        ROOT
        / "data/absolute_return_direct_v1/source/full_calendar/20260807T055950097364Z-72f9e5b6.parquet"
    )
    table = pq.read_table(
        path,
        columns=["trade_date", "exchange", "is_open"],
        filters=[("trade_date", ">=", start), ("trade_date", "<", end)],
    ).to_pandas()
    return pd.DatetimeIndex(
        sorted(
            pd.to_datetime(
                table.loc[
                    table["exchange"].eq("SSE_REFERENCE") & table["is_open"].eq(1),
                    "trade_date",
                ]
            )
            .dt.normalize()
            .unique()
        )
    )


def _may_industry(scope: set[str], dates: pd.DatetimeIndex) -> pd.DataFrame:
    path = (
        ROOT
        / "data/absolute_return_direct_v1/source/april_pit_extension_v1/daily_industry_april.parquet"
    )
    snapshot = pq.read_table(
        path, filters=[("session_date", "=", pd.Timestamp("2026-04-30"))]
    ).to_pandas()
    snapshot = snapshot.loc[snapshot["instrument"].isin(scope)].copy()
    if snapshot.duplicated("instrument").any():
        raise MayPostterminalError("April 30 industry snapshot key drift")
    missing = sorted(scope - set(snapshot["instrument"].astype(str)))
    if missing:
        template = {column: pd.NA for column in snapshot.columns}
        unknown = []
        for symbol in missing:
            row = dict(template)
            row.update(
                {
                    "instrument": symbol,
                    "session_date": pd.Timestamp("2026-04-30"),
                    "change_date": pd.NaT,
                    "industry_known": False,
                    "same_change_date_use_authorized": False,
                    "future_fill_authorized": False,
                }
            )
            unknown.append(row)
        snapshot = pd.concat([snapshot, pd.DataFrame(unknown)], ignore_index=True)
    blocks = []
    for date in dates:
        block = snapshot.copy()
        block["session_date"] = pd.Timestamp(date)
        blocks.append(block)
    result = pd.concat(blocks, ignore_index=True)
    if (
        result["same_change_date_use_authorized"].any()
        or result["future_fill_authorized"].any()
    ):
        raise MayPostterminalError("May industry future authority drift")
    return result.sort_values(["session_date", "instrument"], kind="mergesort")


def _read_may_daily(scope: set[str]) -> pd.DataFrame:
    if not RAW_DAILY.is_file() or RAW_DAILY.is_symlink():
        raise MayPostterminalError("canonical external daily source missing")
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
        "adj_factor",
    ]
    raw = (
        ds.dataset(RAW_DAILY, format="parquet")
        .to_table(
            columns=columns,
            filter=(ds.field("trade_date") >= MAY_START.to_pydatetime())
            & (ds.field("trade_date") < MAY_END.to_pydatetime())
            & ds.field("ts_code").isin(sorted(scope)),
        )
        .to_pandas(ignore_metadata=True)
    )
    raw["trade_date"] = pd.to_datetime(raw["trade_date"]).dt.normalize()
    if raw.empty or raw["trade_date"].ge(MAY_END).any():
        raise MayPostterminalError("May raw daily boundary drift")
    return raw.sort_values(["trade_date", "ts_code"], kind="mergesort")


def _factor_quarantine(scope: set[str]) -> pd.DataFrame:
    raw = (
        ds.dataset(RAW_DAILY, format="parquet")
        .to_table(
            columns=["trade_date", "ts_code", "adj_factor"],
            filter=(
                ds.field("trade_date") >= pd.Timestamp("2026-04-01").to_pydatetime()
            )
            & (ds.field("trade_date") < MAY_END.to_pydatetime())
            & ds.field("ts_code").isin(sorted(scope)),
        )
        .to_pandas(ignore_metadata=True)
    )
    raw["trade_date"] = pd.to_datetime(raw["trade_date"]).dt.normalize()
    raw = raw.sort_values(["ts_code", "trade_date"], kind="mergesort")
    raw["previous_adjustment_factor"] = raw.groupby("ts_code", sort=False)[
        "adj_factor"
    ].shift()
    changed = raw.loc[
        raw["trade_date"].ge(pd.Timestamp("2026-04-20"))
        & raw["previous_adjustment_factor"].notna()
        & raw["adj_factor"].notna()
        & ~np.isclose(
            raw["adj_factor"].astype(float),
            raw["previous_adjustment_factor"].astype(float),
            rtol=0.0,
            atol=1e-12,
        )
    ].copy()
    changed = changed.rename(columns={"ts_code": "symbol"})
    changed["event_time"] = changed["trade_date"].map(
        lambda date: pd.Timestamp(f"{date.date()} 00:00:00", tz="Asia/Shanghai")
    )
    changed["factor_ratio"] = (
        changed["adj_factor"] / changed["previous_adjustment_factor"]
    )
    if changed.empty:
        columns = [
            "instrument",
            "factor_change_date",
            "factor_event_time",
            "observed_adjustment_factor",
            "previous_adjustment_factor",
            "factor_ratio",
            "quarantine_reason",
            "adjustment_factor_use_authorized",
            "canonical_action_inference_authorized",
            "label_head_crossing_event_valid",
            "feature_history_reset_required",
            "minimum_post_event_official_minutes_before_dynamic_use",
        ]
        return pd.DataFrame(columns=columns)
    return build_quarantine_v1(changed)


def build_source(authorization_path: Path, workers: int) -> Path:
    _, authorization = _controls(authorization_path)
    auth_sha = _sha256(authorization_path)
    target = SOURCE_BASE / f"authorization-{auth_sha[:24]}"
    manifest_path = target / "_may_source_manifest.json"
    if manifest_path.is_file():
        return manifest_path
    if target.exists() or target.is_symlink():
        raise MayPostterminalError("unsafe existing May source target")
    identity = json.loads(
        (
            ROOT
            / "data/absolute_return_direct_v1/source/source_identity_manifest/_source_identity_manifest.json"
        ).read_text()
    )
    symbols = sorted(Path(item["relative_path"]).stem for item in identity["files"])
    if len(symbols) != 3214:
        raise MayPostterminalError("frozen source symbol count drift")
    scope_frame = pq.read_table(
        ROOT
        / "data/absolute_return_direct_v1/source/mainboard_scope/mainboard_security_scope.parquet"
    ).to_pandas()
    scope = set(scope_frame["instrument"].astype(str))
    if set(symbols) != scope:
        raise MayPostterminalError("minute/source scope drift")
    may_dates = _calendar_dates(MAY_START, MAY_END)
    if len(may_dates) != 18:
        raise MayPostterminalError("May official session count drift")
    prior_dates = _calendar_dates(pd.Timestamp("2026-04-01"), MAY_START)[-5:]
    context_start = pd.Timestamp(prior_dates[0])
    all_axis = build_official_minute_axis_for_dates_v1(
        prior_dates.append(may_dates), exchanges=("SSE",)
    )
    context_axis = all_axis.loc[all_axis["session_date"].isin(prior_dates)].copy()
    if len(context_axis) != 1200:
        raise MayPostterminalError("May context axis drift")
    staging = target.parent / f".{target.name}.{uuid.uuid4().hex}.staging"
    (staging / "stock_1min").mkdir(parents=True)
    try:
        old_root = ROOT / "data/absolute_return_direct_v1/source/minute_snapshot/stock_1min"

        def extract(symbol: str) -> dict[str, Any]:
            old_path = old_root / f"{symbol}.parquet"
            raw_path = RAW_MINUTES / f"{symbol}.parquet"
            if not old_path.is_file() or old_path.is_symlink():
                raise MayPostterminalError(f"old source missing: {symbol}")
            if not raw_path.is_file() or raw_path.is_symlink():
                raise MayPostterminalError(f"external source missing: {symbol}")
            columns = pq.read_schema(old_path).names
            context = (
                pq.read_table(
                    old_path,
                    columns=columns,
                    filters=[
                        ("trade_date", ">=", context_start),
                        ("trade_date", "<", MAY_START),
                    ],
                )
                .to_pandas()
                .reset_index()
            )
            may = (
                pq.read_table(
                    raw_path,
                    columns=columns,
                    filters=[
                        ("trade_date", ">=", MAY_START),
                        ("trade_date", "<", MAY_END),
                    ],
                )
                .to_pandas()
                .reset_index()
            )
            frame = pd.concat([context, may], ignore_index=True).sort_values(
                ["trade_date", "trade_time"], kind="mergesort"
            )
            observed = pd.to_datetime(frame["trade_date"])
            if observed.ge(MAY_END).any() or frame.duplicated("trade_time").any():
                raise MayPostterminalError(f"minute boundary/key drift: {symbol}")
            output = staging / "stock_1min" / f"{symbol}.parquet"
            pq.write_table(
                pa.Table.from_pandas(frame, preserve_index=False),
                output,
                compression="zstd",
            )
            return {
                "absolute_path": str(target / "stock_1min" / f"{symbol}.parquet"),
                "path": f"stock_1min/{symbol}.parquet",
                "relative_path": f"stock_1min/{symbol}.parquet",
                "roles": ["one_minute_OHLCVA_bars"],
                "rows": len(frame),
                "bytes": output.stat().st_size,
                "sha256": _sha256(output),
            }

        records: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            futures = [pool.submit(extract, symbol) for symbol in symbols]
            for complete, future in enumerate(as_completed(futures), start=1):
                records.append(future.result())
                if complete % 200 == 0 or complete == len(futures):
                    print(f"May source minutes {complete}/{len(futures)}", flush=True)
        raw_daily = _read_may_daily(scope)
        ready = pd.Series(
            [
                pd.Timestamp(f"{date.date()} 15:01:00", tz="Asia/Shanghai")
                for date in may_dates
            ],
            index=may_dates,
        )
        normalized = _normalized_daily(raw_daily, ready)
        announcements = _fetch_cninfo_month("2026-05-01~2026-05-31")
        termination_events = classify_termination_events_v1(
            announcements, admitted_instruments=scope
        )
        status = build_status_table_v1(
            daily=raw_daily, session_ready=ready, termination_events=termination_events
        )
        industry = _may_industry(scope, may_dates)
        quarantine = _factor_quarantine(scope)
        outputs: dict[str, Any] = {
            "normalized_daily_may.parquet": normalized,
            "effective_dated_status_may.parquet": status,
            "daily_industry_may.parquet": industry,
            "quarantined_factor_changes_april_may.parquet": quarantine,
        }
        for name, frame in outputs.items():
            path = staging / name
            _write_parquet(path, frame)
            records.append(
                {
                    "path": name,
                    "roles": [name.removesuffix(".parquet")],
                    "rows": len(frame),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
        query_path = staging / "cninfo_termination_query_may.json"
        query_path.write_text(
            json.dumps(announcements, ensure_ascii=False, sort_keys=True, indent=2)
            + "\n",
            encoding="utf-8",
        )
        records.append(
            {
                "path": query_path.name,
                "roles": ["cninfo_termination_query_may"],
                "rows": len(announcements),
                "bytes": query_path.stat().st_size,
                "sha256": _sha256(query_path),
            }
        )
        axis_path = staging / "may_context_axis.arrow"
        with pa.OSFile(str(axis_path), "wb") as sink:
            table = pa.Table.from_pandas(context_axis, preserve_index=False)
            with ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)
        records.append(
            {
                "path": axis_path.name,
                "roles": ["may_context_axis"],
                "rows": len(context_axis),
                "bytes": axis_path.stat().st_size,
                "sha256": _sha256(axis_path),
            }
        )
        records.sort(key=lambda item: item["path"])
        manifest = {
            "schema_version": "courage_strict_v1_may_postterminal_source_v1",
            "decision": "PASS_BOUNDED_MAY_SOURCE_IMPORT",
            "operator_statement_sha256": authorization["operator_statement_sha256"],
            "authorization_sha256": auth_sha,
            "interval": ["2026-05-01", "2026-06-01"],
            "context_interval": [str(context_start.date()), "2026-05-01"],
            "may_read": True,
            "june_read": False,
            "factor_change_policy": "all_observed_changes_quarantined_fail_closed",
            "files": records,
            "file_set_sha256": _canonical(records),
            "training_executed": False,
            "checkpoint_selection_executed": False,
            "scaler_fit_executed": False,
        }
        _atomic_json(staging / "_may_source_manifest.json", manifest)
        os.sync()
        os.replace(staging, target)
        return manifest_path
    except BaseException:
        if staging.exists() and not staging.is_symlink():
            shutil.rmtree(staging)
        raise


def build_provider(authorization_path: Path, workers: int) -> Path:
    config, _ = _controls(authorization_path)
    auth_sha = _sha256(authorization_path)
    source_manifest = build_source(authorization_path, workers)
    source_root = source_manifest.parent
    target = PROVIDER_BASE / f"authorization-{auth_sha[:24]}"
    catalog_path = target / "_courage_strict_v1_qlib_catalog.json"
    if catalog_path.is_file():
        return catalog_path
    if target.exists() or target.is_symlink():
        raise MayPostterminalError("unsafe existing May provider target")
    temporary = target.parent / f".{target.name}.{uuid.uuid4().hex}.base"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    april_extension = ROOT / "data/absolute_return_direct_v1/source/april_pit_extension_v1"

    def source_paths(_: Path) -> dict[str, Path]:
        source = ROOT / "data/absolute_return_direct_v1/source"
        return {
            "scope": source / "mainboard_scope/mainboard_security_scope.parquet",
            "calendar": source
            / "full_calendar/20260807T055950097364Z-72f9e5b6.parquet",
            "daily": source / "normalized_daily/normalized_daily.parquet",
            "status": source / "normalized_status/effective_dated_status.parquet",
            "industry": source / "daily_industry/daily_industry.parquet",
            "actions": source
            / "accepted_actions/accepted_effective_dated_corporate_actions.parquet",
            "quarantines": source_root / "quarantined_factor_changes_april_may.parquet",
            "identity": source_manifest,
            "minutes": source_root,
            "frozen_axis": source_root / "may_context_axis.arrow",
            "frozen_provider": ROOT / "data/absolute_return_direct_v1/qlib_provider",
            "april_pit": april_extension,
            "may_pit": source_root,
        }

    def build_axis(calendar_path: Path) -> pd.DataFrame:
        dates = _calendar_dates(MAY_START, MAY_END)
        return build_official_minute_axis_for_dates_v1(
            dates, exchanges=("SSE",)
        )

    def extension_path(paths: dict[str, Path], name: str) -> Path:
        names = {
            "daily": "normalized_daily_may.parquet",
            "status": "effective_dated_status_may.parquet",
            "industry": "daily_industry_may.parquet",
        }
        return paths["may_pit"] / names[name]

    def combined(
        paths: dict[str, Path],
        *,
        name: str,
        start: pd.Timestamp,
        columns: list[str],
        date_column: str,
    ) -> pd.DataFrame:
        historical = replay._read_table(
            paths[name],
            columns=columns,
            start=start,
            end=MAY_END,
            date_column=date_column,
        )
        april_name = {
            "daily": "normalized_daily_april.parquet",
            "status": "effective_dated_status_april.parquet",
            "industry": "daily_industry_april.parquet",
        }[name]
        april = replay._read_table(
            april_extension / april_name,
            columns=columns,
            start=pd.Timestamp("2026-04-01"),
            end=MAY_START,
            date_column=date_column,
        )
        may = replay._read_table(
            extension_path(paths, name),
            columns=columns,
            start=MAY_START,
            end=MAY_END,
            date_column=date_column,
        )
        frame = pd.concat([historical, april, may], ignore_index=True)
        keys = ["instrument", date_column]
        if frame.duplicated(keys).any():
            raise MayPostterminalError(f"combined May {name} key drift")
        return frame

    def assert_source(paths: dict[str, Path]) -> None:
        manifest = json.loads(source_manifest.read_text())
        if (
            manifest.get("decision") != "PASS_BOUNDED_MAY_SOURCE_IMPORT"
            or manifest.get("interval") != ["2026-05-01", "2026-06-01"]
            or manifest.get("may_read") is not True
            or manifest.get("june_read") is not False
        ):
            raise MayPostterminalError("May source manifest drift")
        for name in ("daily", "status", "industry"):
            if not extension_path(paths, name).is_file():
                raise MayPostterminalError(f"May PIT source absent: {name}")

    original_sample_builder = replay.build_symbol_sample_partition_v1

    def may_sample_builder(**kwargs: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
        kwargs["role_cutoffs"] = {
            "development_replay": pd.Timestamp("2026-06-01", tz="Asia/Shanghai")
        }
        return original_sample_builder(**kwargs)

    saved = {
        "APRIL_START": replay.APRIL_START,
        "APRIL_END": replay.APRIL_END,
        "DECISION": replay.DECISION,
        "_source_paths": replay._source_paths,
        "_build_april_axis": replay._build_april_axis,
        "_extension_path": replay._extension_path,
        "_combined_pit_source": replay._combined_pit_source,
        "_assert_april_pit_source_coverage": replay._assert_april_pit_source_coverage,
        "build_symbol_sample_partition_v1": replay.build_symbol_sample_partition_v1,
    }
    try:
        replay.APRIL_START = MAY_START
        replay.APRIL_END = MAY_END
        replay.DECISION = "PASS_INTERNAL_MAY_PROVIDER_BUILD"
        replay._source_paths = source_paths
        replay._build_april_axis = build_axis
        replay._extension_path = extension_path
        replay._combined_pit_source = combined
        replay._assert_april_pit_source_coverage = assert_source
        replay.build_symbol_sample_partition_v1 = may_sample_builder
        base_manifest = replay.build_april_replay_provider_v1(
            project_root=ROOT, output_root=temporary, workers=workers
        )
    finally:
        for key, value in saved.items():
            setattr(replay, key, value)
    base_catalog = temporary / "_courage_strict_v1_qlib_catalog.json"
    manifest = dict(base_manifest)
    manifest.update(
        {
            "schema_version": "courage_strict_v1_may_postterminal_provider_v1",
            "decision": "PASS_BOUNDED_MAY_POSTTERMINAL_PROVIDER",
            "provider_scope": [base_manifest["provider_scope"][0], "2026-06-01"],
            "evaluation_scope": ["2026-05-01", "2026-06-01"],
            "development_replay_scope": None,
            "authorization_sha256": auth_sha,
            "config_sha256": _sha256(CONFIG),
            "source_manifest_sha256": _sha256(source_manifest),
            "frozen_checkpoint_sha256": config["checkpoint"]["sha256"],
            "may_read": True,
            "june_read": False,
            "post_terminal_only": True,
            "may_cannot_rescue_or_change_april_terminal_decision": True,
            "training_executed": False,
            "checkpoint_selection_executed": False,
            "scaler_fit_executed": False,
        }
    )
    manifest["source_closure"] = {
        "all_date_bounded_reads_end_exclusive": "2026-06-01",
        "may_read": True,
        "june_read": False,
    }
    _atomic_json(base_catalog, manifest)
    os.sync()
    os.replace(temporary, target)
    return catalog_path


def _render(metrics: dict[str, Any]) -> str:
    summary = metrics["summary"]
    lines = [
        "# Grouped-clock May 2026 Post-terminal Frozen Evaluation",
        "",
        "> 冻结 April 终态后的单次 May Test；不能用于训练、调参、checkpoint 选择或挽救 April 失败结论。",
        "",
        "## 汇总",
        "",
        f"- 7-head 等权 raw RMSE：`{summary['equal_head_raw_rmse']:.8f}`；zero skill：`{summary['equal_head_zero_rmse_skill']:+.3%}`。",
        f"- ACC：`{summary['equal_head_direction_accuracy']:.3%}`；balanced ACC：`{summary['equal_head_balanced_accuracy']:.3%}`；MCC：`{summary['equal_head_mcc']:+.5f}`；AUC：`{summary['equal_head_auc']:.3%}`。",
        f"- Pearson：`{summary['equal_head_pearson']:+.5f}`；Rank IC：`{summary['equal_head_rank_ic']:+.5f}`；Top−Bottom：`{summary['equal_head_top_bottom_spread']:+.6f}`。",
        "",
        "| H | Rows | RMSE | Zero skill | MAE | Bias | Pearson | Rank IC | Spread | ACC | BAcc | MCC | AUC |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS_V1:
        item = metrics["by_horizon"][str(horizon)]
        direction = item["direction"]
        lines.append(
            f"| {horizon} | {item['rows']:,} | {item['rmse']:.8f} | {item['zero_rmse_skill']:+.3%} | "
            f"{item['mae']:.8f} | {item['bias']:+.8f} | {item['pearson']:+.5f} | "
            f"{item['rank_ic_mean']:+.5f} | {item['top_bottom_spread_mean']:+.6f} | "
            f"{direction['accuracy']:.3%} | {direction['balanced_accuracy']:.3%} | "
            f"{direction['mcc']:+.5f} | {item['direction_auc']:.3%} |"
        )
    lines += [
        "",
        "## 边界",
        "",
        "May 已读取；June/July/August 未读取。训练、scaler fit、checkpoint selection、refit、策略、回测、交易和远端推送均未执行。",
        "",
    ]
    return "\n".join(lines)


def evaluate(authorization_path: Path) -> None:
    config, _ = _controls(authorization_path)
    auth_sha = _sha256(authorization_path)
    catalog_path = build_provider(authorization_path, workers=96)
    provider = catalog_path.parent
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    if world != 8 or torch.cuda.device_count() != 8:
        raise MayPostterminalError("May evaluation requires exact 8-GPU runtime")
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    checkpoint_path = ROOT / config["checkpoint"]["path"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    scalers = copy.deepcopy(checkpoint["scalers"])
    scalers["provider_catalog_sha256"] = _sha256(catalog_path)
    dataset = CourageStrictV1Dataset(
        provider_root=provider, segments={"may": ("2026-05-01", "2026-06-01")}
    )
    scaled = dataset.prepare("may", scalers=scalers, cache_capacity=8)
    indices = np.arange(rank, len(scaled), world, dtype=np.int64)
    loader = DataLoader(
        Subset(scaled, indices.tolist()),
        batch_size=256,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    device = torch.device("cuda", local)
    model = PatchTSTCourageStrictGroupedClocksV1(
        industry_vocab_size=int(checkpoint["industry_vocab_size"])
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    chunks = []
    with torch.no_grad():
        for batch in loader:
            moved = _move(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = _forward(model, moved).float()
            for position, horizon in enumerate(HORIZONS_V1):
                stats = checkpoint["scalers"]["targets"][str(horizon)]
                prediction[:, position] = (
                    prediction[:, position] * stats["iqr"] + stats["median"]
                )
            chunks.append(prediction.cpu().numpy())
    values = np.concatenate(chunks)
    output = OUTPUT_BASE / f"authorization-{auth_sha[:24]}"
    if rank == 0:
        if output.exists():
            raise MayPostterminalError("May evaluation output already exists")
        (output / "fragments").mkdir(parents=True)
    dist.barrier()
    fragment = pd.DataFrame({"row_index": indices})
    for position, horizon in enumerate(HORIZONS_V1):
        fragment[f"prediction_{horizon}"] = values[:, position]
    fragment.to_parquet(output / "fragments" / f"rank-{rank:02d}.parquet", index=False)
    dist.barrier()
    if rank == 0:
        merged = pd.concat(
            [
                pd.read_parquet(output / "fragments" / f"rank-{item:02d}.parquet")
                for item in range(world)
            ],
            ignore_index=True,
        ).sort_values("row_index")
        if not np.array_equal(merged.row_index.to_numpy(), np.arange(len(scaled))):
            raise MayPostterminalError("May prediction identity drift")
        raw = dataset.prepare("may", cache_capacity=8)
        columns = [f"prediction_{horizon}" for horizon in HORIZONS_V1]
        frame = pd.DataFrame(
            merged[columns].to_numpy(dtype=np.float64),
            index=pd.MultiIndex.from_arrays(
                [
                    raw.provider.calendar[raw.ends],
                    np.asarray(raw.provider.qlib_symbols)[raw.symbol_positions],
                ],
                names=["datetime", "instrument"],
            ),
            columns=columns,
        )
        metrics = enrich_metrics(
            metrics=evaluate_predictions(raw=raw, predictions=frame),
            raw=raw,
            predicted=frame.to_numpy(dtype=np.float64),
        )
        metrics.update(
            {
                "schema_version": "courage_strict_grouped_clocks_may_postterminal_evaluation_v1",
                "role": "may_one_time_test",
                "checkpoint_sha256": _sha256(checkpoint_path),
                "authorization_sha256": auth_sha,
                "provider_catalog_sha256": _sha256(catalog_path),
                "post_terminal_only": True,
                "may_cannot_rescue_or_change_april_terminal_decision": True,
                "may_read": True,
                "june_read": False,
            }
        )
        frame.to_parquet(output / "predictions.parquet", compression="zstd")
        _atomic_json(output / "metrics.json", metrics)
        (output / "MAY_POSTTERMINAL_REPORT.md").write_text(
            _render(metrics), encoding="utf-8"
        )
        terminal = {
            "schema_version": "courage_strict_grouped_clocks_may_postterminal_manifest_v1",
            "decision": "COMPLETE_MAY_POSTTERMINAL_EVIDENCE_APRIL_FAILURE_UNCHANGED",
            "authorization_consumed": True,
            "authorization_sha256": auth_sha,
            "checkpoint_sha256": _sha256(checkpoint_path),
            "provider_catalog_sha256": _sha256(catalog_path),
            "metrics_sha256": _sha256(output / "metrics.json"),
            "predictions_sha256": _sha256(output / "predictions.parquet"),
            "report_sha256": _sha256(output / "MAY_POSTTERMINAL_REPORT.md"),
            "may_read": True,
            "june_read": False,
            "july_read": False,
            "august_read": False,
            "training_executed": False,
            "checkpoint_selection_executed": False,
            "scaler_fit_executed": False,
            "refit_executed": False,
            "strategy_executed": False,
            "backtest_executed": False,
            "trading_executed": False,
            "remote_push_executed": False,
        }
        _atomic_json(output / "_may_postterminal_manifest.json", terminal)
    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("build-source", "build-provider", "evaluate")
    )
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=96)
    args = parser.parse_args()
    authorization = args.authorization.resolve()
    if args.command == "build-source":
        print(build_source(authorization, args.workers))
    elif args.command == "build-provider":
        print(build_provider(authorization, args.workers))
    else:
        evaluate(authorization)


if __name__ == "__main__":
    main()
