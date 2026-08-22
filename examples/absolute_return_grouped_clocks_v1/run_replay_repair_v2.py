"""Execute bounded data repair gates and frozen grouped-clock replay evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow import ipc

from qlib.contrib.data.absolute_return_direct_v1 import april_replay as replay
from qlib.contrib.data.absolute_return_direct_v1.dataset import _build_references, _Provider
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c2_official_axis_v1 import (
    build_official_minute_axis_for_dates_v1,
)
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c3_membership_v1 import (
    signal_state_masks_v1,
)
from qlib.contrib.data.absolute_return_direct_v1.replay_repair_audit import (
    _sha256,
    audit_corrected_provider_v1,
    audit_rolling_origin_purge_v1,
    write_json_v1,
)
from qlib.contrib.model.absolute_return_grouped_clocks_v1 import ROLLING_ORIGINS_V1

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifacts/absolute_return_grouped_clocks_v1/replay_repair_v2"
MAIN_PROVIDER = ROOT / "data/absolute_return_direct_v1/qlib_provider"
CORRECTED = ROOT / "data/absolute_return_direct_v1/corrected_replay_provider_v2"


class ReplayRepairRunnerError(RuntimeError):
    """Raised on a failed March control or unsafe replay condition."""


def _calendar_dates(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    path = (
        ROOT
        / "data/absolute_return_direct_v1/source/full_calendar"
        / "20260807T055950097364Z-72f9e5b6.parquet"
    )
    frame = pq.read_table(
        path,
        columns=["trade_date", "exchange", "is_open"],
        filters=[("trade_date", ">=", start), ("trade_date", "<", end)],
    ).to_pandas()
    return pd.DatetimeIndex(
        sorted(
            pd.to_datetime(
                frame.loc[
                    frame["exchange"].eq("SSE_REFERENCE") & frame["is_open"].eq(1),
                    "trade_date",
                ]
            )
            .dt.normalize()
            .unique()
        )
    )


def build_corrected_may(workers: int) -> Path:
    """Build May with the corrected generic replay builder and bounded source."""
    target = CORRECTED / "may"
    catalog = target / "_courage_strict_v1_qlib_catalog.json"
    if catalog.is_file():
        return catalog
    if target.exists():
        raise ReplayRepairRunnerError("incomplete corrected May target exists")
    source_root = (
        ROOT
        / "data/absolute_return_direct_v1/may_postterminal_source"
        / "authorization-824053b3bea48307585648fa"
    )
    source_manifest = source_root / "_may_source_manifest.json"
    april_extension = ROOT / "data/absolute_return_direct_v1/source/april_pit_extension_v1"
    context_dates = _calendar_dates(
        pd.Timestamp("2026-04-01"), pd.Timestamp("2026-05-01")
    )[-5:]
    context = build_official_minute_axis_for_dates_v1(context_dates, exchanges=("SSE",))
    context_path = CORRECTED / "may_context_axis.arrow"
    context_path.parent.mkdir(parents=True, exist_ok=True)
    with pa.OSFile(str(context_path), "wb") as sink:
        table = pa.Table.from_pandas(context, preserve_index=False)
        with ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)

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
            "frozen_axis": context_path,
            "frozen_provider": ROOT / "data/absolute_return_direct_v1/qlib_provider",
            "april_pit": april_extension,
            "may_pit": source_root,
        }

    def extension_path(paths: dict[str, Path], name: str) -> Path:
        return (
            paths["may_pit"]
            / {
                "daily": "normalized_daily_may.parquet",
                "status": "effective_dated_status_may.parquet",
                "industry": "daily_industry_may.parquet",
            }[name]
        )

    def combined(
        paths: dict[str, Path],
        *,
        name: str,
        start: pd.Timestamp,
        columns: list[str],
        date_column: str,
    ) -> pd.DataFrame:
        historic = replay._read_table(
            paths[name],
            columns=columns,
            start=start,
            end=pd.Timestamp("2026-04-01"),
            date_column=date_column,
        )
        april = replay._read_table(
            april_extension
            / {
                "daily": "normalized_daily_april.parquet",
                "status": "effective_dated_status_april.parquet",
                "industry": "daily_industry_april.parquet",
            }[name],
            columns=columns,
            start=pd.Timestamp("2026-04-01"),
            end=pd.Timestamp("2026-05-01"),
            date_column=date_column,
        )
        may = replay._read_table(
            extension_path(paths, name),
            columns=columns,
            start=pd.Timestamp("2026-05-01"),
            end=pd.Timestamp("2026-06-01"),
            date_column=date_column,
        )
        frame = pd.concat([historic, april, may], ignore_index=True)
        if frame.duplicated(["instrument", date_column]).any():
            raise ReplayRepairRunnerError(f"corrected May {name} key duplication")
        return frame

    def assert_source(_: dict[str, Path]) -> None:
        value = json.loads(source_manifest.read_text(encoding="utf-8"))
        if (
            value.get("decision") != "PASS_BOUNDED_MAY_SOURCE_IMPORT"
            or value.get("interval") != ["2026-05-01", "2026-06-01"]
            or value.get("june_read") is not False
        ):
            raise ReplayRepairRunnerError("bounded May source identity drift")

    original_sample_builder = replay.build_symbol_sample_partition_v1

    def may_sample_builder(**kwargs: object) -> tuple[pd.DataFrame, dict[str, object]]:
        kwargs["role_cutoffs"] = {
            "development_replay": pd.Timestamp("2026-06-01", tz="Asia/Shanghai")
        }
        return original_sample_builder(**kwargs)

    saved = {
        "APRIL_START": replay.APRIL_START,
        "APRIL_END": replay.APRIL_END,
        "_source_paths": replay._source_paths,
        "_build_april_axis": replay._build_april_axis,
        "_extension_path": replay._extension_path,
        "_combined_pit_source": replay._combined_pit_source,
        "_assert_april_pit_source_coverage": replay._assert_april_pit_source_coverage,
        "build_symbol_sample_partition_v1": replay.build_symbol_sample_partition_v1,
    }
    try:
        replay.APRIL_START = pd.Timestamp("2026-05-01")
        replay.APRIL_END = pd.Timestamp("2026-06-01")
        replay._source_paths = source_paths
        replay._build_april_axis = lambda _: build_official_minute_axis_for_dates_v1(
            _calendar_dates(pd.Timestamp("2026-05-01"), pd.Timestamp("2026-06-01")),
            exchanges=("SSE",),
        )
        replay._extension_path = extension_path
        replay._combined_pit_source = combined
        replay._assert_april_pit_source_coverage = assert_source
        replay.build_symbol_sample_partition_v1 = may_sample_builder
        replay.build_april_replay_provider_v1(
            project_root=ROOT, output_root=target, workers=workers
        )
    finally:
        for key, value in saved.items():
            setattr(replay, key, value)
    return catalog


def march_parity() -> dict[str, object]:
    provider = _Provider(MAIN_PROVIDER)
    axis_path = (
        ROOT
        / "artifacts/absolute_return_direct_v1/stages/features"
        / "sequence-4ccbebe2edc87b6dbb0bdba3/official_axis.arrow"
    )
    with pa.memory_map(str(axis_path), "r") as source:
        axis = ipc.open_file(source).read_all().to_pandas()
    axis["session_date"] = pd.to_datetime(axis["session_date"]).dt.normalize()
    march = axis.loc[
        axis["session_date"].between("2026-03-02", "2026-03-31")
    ].reset_index(drop=True)
    expected = build_official_minute_axis_for_dates_v1(
        pd.DatetimeIndex(march["session_date"].unique()), exchanges=("SSE",)
    )
    columns = [
        "session_date",
        "minute_slot",
        "session",
        "minute_in_session",
        "minute_window_start",
        "minute_window_end",
        "feature_ready_time",
    ]
    if not march.loc[:, columns].equals(expected.loc[:, columns]):
        raise ReplayRepairRunnerError("March canonical-axis parity failed")
    grid_path = next(
        (ROOT / "artifacts/absolute_return_direct_v1/stages/membership").glob(
            "authorization-*/signal_grid.parquet"
        )
    )
    grid = pd.read_parquet(grid_path)
    grid["session_date"] = pd.to_datetime(grid["session_date"]).dt.normalize()
    grid = grid.loc[
        grid["session_date"].between("2026-03-02", "2026-03-31")
    ].reset_index(drop=True)
    grid_dates = pd.DatetimeIndex(grid["session_date"].unique())
    grid_axis = march.loc[march["session_date"].isin(grid_dates)].reset_index(drop=True)
    legal, selected, legal_index = signal_state_masks_v1(grid_axis, stride=5)
    selected_axis = grid_axis.loc[selected].reset_index(drop=True)
    if not np.array_equal(
        grid["minute_slot"].to_numpy(dtype=np.int16),
        selected_axis["minute_slot"].to_numpy(dtype=np.int16),
    ) or not np.array_equal(
        grid["legal_state_index"].to_numpy(dtype=np.int16),
        legal_index[selected].astype(np.int16),
    ):
        raise ReplayRepairRunnerError("March signal-grid parity failed")
    symbol_positions, ends = _build_references(
        provider, start="2026-03-02", end="2026-04-01", signal_stride=5
    )
    prediction_path = (
        ROOT
        / "artifacts/absolute_return_grouped_clocks_v1/run_v1"
        / "evaluation/march/predictions.parquet"
    )
    predictions = pd.read_parquet(prediction_path)
    expected_time = provider.calendar[ends]
    expected_symbol = np.asarray(provider.qlib_symbols)[symbol_positions]
    if len(predictions) != len(ends):
        raise ReplayRepairRunnerError("March prediction row parity failed")
    if not np.array_equal(
        pd.DatetimeIndex(predictions.index.get_level_values("datetime")), expected_time
    ) or not np.array_equal(
        predictions.index.get_level_values("instrument").astype(str), expected_symbol
    ):
        raise ReplayRepairRunnerError("March prediction identity parity failed")
    metrics_path = prediction_path.with_name("metrics.json")
    return {
        "schema_version": "courage_strict_march_rebuild_control_v1",
        "decision": "PASS_MARCH_CANONICAL_BUILDER_PREDICTION_METRIC_PARITY",
        "canonical_axis_rows": len(march),
        "legal_states": int(legal.sum()),
        "stride5_states": int(selected.sum()),
        "prediction_rows": len(predictions),
        "provider_catalog_sha256": _sha256(
            MAIN_PROVIDER / "_courage_strict_v1_qlib_catalog.json"
        ),
        "prediction_sha256": _sha256(prediction_path),
        "metrics_sha256": _sha256(metrics_path),
        "metrics": json.loads(metrics_path.read_text(encoding="utf-8"))["summary"],
        "training_executed": False,
        "checkpoint_selection_executed": False,
    }


def render_report(evidence: dict[str, object]) -> str:
    march = evidence["march_parity"]
    lines = [
        "# Courage Strict V1 数据修复与冻结重放报告",
        "",
        "## 结论",
        "",
        f"- March 控制：`{march['decision']}`，预测行 `{march['prediction_rows']:,}`。",
        "- 修复项：唯一官方轴、grid/loader 同索引、Development stride=1、完整历史慢特征、PIT 公司行动调整、跨行动 Label mask、逐 origin/head purge。",
        "- 训练与 checkpoint 选择：均未执行。",
        "",
    ]
    for period in ("april", "may"):
        item = evidence.get(period)
        if not isinstance(item, dict):
            continue
        lines += [
            f"## {period.title()} provider 硬门",
            "",
            f"- 决策：`{item['decision']}`；样本 `{item['grid']['observed_samples']:,}`。",
            f"- 行业覆盖 `{item['industry_coverage']:.3%}`；raw bar 覆盖 `{item['raw_bar_coverage']:.3%}`。",
            "- AM/PM valid Label：",
            "",
            "| H | AM | PM |",
            "|---:|---:|---:|",
        ]
        for horizon, counts in item["label_counts"].items():
            lines.append(f"| {horizon} | {counts['AM']:,} | {counts['PM']:,} |")
        lines.append("")
    lines += [
        "## 边界",
        "",
        "仅重建/评估 March、April、May；未读取 June 及以后；未训练、未选模、未 refit、未执行策略/回测/交易/远端推送。",
        "",
    ]
    return "\n".join(lines)


def audit(periods: list[str]) -> Path:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, object] = {
        "schema_version": "courage_strict_replay_repair_evidence_v2",
        "march_parity": march_parity(),
        "rolling_origin_purge": audit_rolling_origin_purge_v1(
            provider_root=MAIN_PROVIDER, origins=ROLLING_ORIGINS_V1
        ),
    }
    bounds = {
        "april": ("2026-04-01", "2026-05-01"),
        "may": ("2026-05-01", "2026-06-01"),
    }
    for period in periods:
        start, end = bounds[period]
        evidence[period] = audit_corrected_provider_v1(
            provider_root=CORRECTED / period,
            start=start,
            end=end,
            signal_stride=1,
        )
    evidence["june_read"] = False
    evidence["training_executed"] = False
    evidence["checkpoint_selection_executed"] = False
    path = OUTPUT / "data_repair_evidence.json"
    write_json_v1(path, evidence)
    (OUTPUT / "DATA_REPAIR_AND_REPLAY_REPORT.md").write_text(
        render_report(evidence), encoding="utf-8"
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("march", "build-may", "audit-april", "audit-all")
    )
    parser.add_argument("--workers", type=int, default=96)
    args = parser.parse_args()
    if args.command == "march":
        OUTPUT.mkdir(parents=True, exist_ok=True)
        path = OUTPUT / "march_parity.json"
        write_json_v1(path, march_parity())
    elif args.command == "build-may":
        path = build_corrected_may(args.workers)
    elif args.command == "audit-april":
        path = audit(["april"])
    else:
        path = audit(["april", "may"])
    print(path)


if __name__ == "__main__":
    main()
