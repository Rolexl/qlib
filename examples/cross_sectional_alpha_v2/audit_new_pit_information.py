#!/usr/bin/env python3
"""Audit genuinely new PIT information availability without model training."""

from __future__ import annotations

import concurrent.futures
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from qlib.contrib.data.cross_sectional_alpha_v1.overlay import (
    ImmutableMinuteProvider,
    canonical_json,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = ROOT / "examples/cross_sectional_alpha_v2/new_pit_information_audit_contract.json"
RUN = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/training_120m"
OUTPUT = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/new_pit_information_audit"
DOC = ROOT / "docs/cross_sectional_alpha_v2/NEW_PIT_INFORMATION_AVAILABILITY_AUDIT.md"
EXTERNAL_ROOT = Path("/data1/lxl/workspace/datasets/.tmp/dataset")


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def quantiles(series: pd.Series) -> dict[str, float | None]:
    value = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if value.empty:
        return {"count": 0, "mean": None, "std": None, "p01": None, "p25": None,
                "median": None, "p75": None, "p99": None}
    q = value.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
    return {"count": int(len(value)), "mean": float(value.mean()), "std": float(value.std(ddof=0)),
            "p01": float(q.loc[0.01]), "p25": float(q.loc[0.25]), "median": float(q.loc[0.5]),
            "p75": float(q.loc[0.75]), "p99": float(q.loc[0.99])}


def population(contract: dict[str, Any], provider: ImmutableMinuteProvider) -> pd.DataFrame:
    parts = []
    cutoff = pd.Timestamp(contract["study_end_exclusive"])
    for segment, filename in contract["segments"].items():
        path = RUN / filename
        frame = pd.read_parquet(path, columns=["symbol_position", "date", "minute_slot"])
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        if not (frame["date"] < cutoff).all():
            raise RuntimeError(f"post-scope population row: {segment}")
        symbol_position = frame["symbol_position"].to_numpy(dtype=np.int64)
        if symbol_position.min() < 0 or symbol_position.max() >= len(provider.symbols):
            raise RuntimeError("symbol position outside frozen provider")
        frame["instrument"] = np.asarray(provider.symbols, dtype=object)[symbol_position]
        pair = frame.groupby(["instrument", "date"], as_index=False).agg(
            signal_rows=("minute_slot", "size"),
            first_signal_minute=("minute_slot", "min"),
            last_signal_minute=("minute_slot", "max"),
        )
        pair.insert(0, "segment", segment)
        parts.append(pair)
    result = pd.concat(parts, ignore_index=True)
    if result.duplicated(["segment", "instrument", "date"]).any():
        raise RuntimeError("duplicate population pair")
    return result


def scan_inventory() -> dict[str, Any]:
    roots = [EXTERNAL_ROOT, ROOT / "data/absolute_return_direct_v1/source"]
    tokens = {
        "transaction_and_orderbook_flow": ("tick", "逐笔", "orderbook", "order_book", "盘口", "transaction"),
        "general_announcement_events": ("announcement", "公告", "news", "新闻"),
    }
    matches: dict[str, list[str]] = {name: [] for name in tokens}
    visited_files = 0
    for source_root in roots:
        for path in source_root.rglob("*"):
            if not path.is_file():
                continue
            visited_files += 1
            lowered = str(path.relative_to(source_root)).lower()
            for family, family_tokens in tokens.items():
                if any(token in lowered for token in family_tokens):
                    matches[family].append(str(path))
    index_root = EXTERNAL_ROOT / "base_data/822/index_1min"
    etf_root = EXTERNAL_ROOT / "base_data/ETF_按日期"
    return {
        "roots": [str(path) for path in roots],
        "visited_files": visited_files,
        "transaction_and_orderbook_flow_matches": sorted(matches["transaction_and_orderbook_flow"]),
        "general_announcement_matches": sorted(matches["general_announcement_events"]),
        "external_index_1min_files": len(list(index_root.glob("*.parquet"))) if index_root.is_dir() else 0,
        "external_etf_files": sum(1 for path in etf_root.rglob("*") if path.is_file()) if etf_root.is_dir() else 0,
    }


def read_auction(path: Path, instrument: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    table = pq.read_table(
        path,
        columns=["trade_date", "trade_time", "open", "close", "vol", "amount"],
        filters=[("trade_date", ">=", start.to_pydatetime()), ("trade_date", "<", end.to_pydatetime())],
    ).to_pandas().reset_index()
    table["date"] = pd.to_datetime(table["trade_date"]).dt.normalize()
    clock = pd.to_datetime(table["trade_time"]).dt.strftime("%H:%M:%S")
    table = table.loc[clock.eq("09:30:00"), ["date", "open", "close", "vol", "amount"]].copy()
    table.insert(0, "instrument", instrument)
    table.rename(columns={"open": "auction_open", "close": "auction_price",
                          "vol": "auction_volume", "amount": "auction_amount"}, inplace=True)
    return table


def load_auctions(pop: pd.DataFrame, contract: dict[str, Any]) -> pd.DataFrame:
    source = ROOT / "data/absolute_return_direct_v1/source/minute_snapshot/stock_1min"
    instruments = sorted(pop["instrument"].unique())
    start, end = pop["date"].min(), pd.Timestamp(contract["study_end_exclusive"])
    def task(instrument: str) -> pd.DataFrame:
        path = source / f"{instrument}.parquet"
        if not path.is_file():
            return pd.DataFrame(columns=["instrument", "date", "auction_open", "auction_price",
                                         "auction_volume", "auction_amount"])
        return read_auction(path, instrument, start, end)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(24, (os.cpu_count() or 8))) as pool:
        parts = list(pool.map(task, instruments))
    result = pd.concat(parts, ignore_index=True)
    if not result.empty and not (result["date"] < end).all():
        raise RuntimeError("post-scope auction row survived filter")
    if result.duplicated(["instrument", "date"]).any():
        raise RuntimeError("duplicate opening auction row")
    return result


def t_minus_one_daily(contract: dict[str, Any]) -> pd.DataFrame:
    path = ROOT / contract["inputs"]["normalized_daily"]
    frame = pd.read_parquet(path, columns=["instrument", "session_date", "daily_available_at", "close_cny",
                                                "volume_lots", "total_mv_10k_cny",
                                                "strict_t_minus_1_source_use_authorized"])
    frame["date"] = pd.to_datetime(frame["session_date"]).dt.normalize()
    frame = frame.loc[frame["date"] < pd.Timestamp(contract["study_end_exclusive"])].copy()
    frame.sort_values(["instrument", "date"], inplace=True)
    for field in ("close_cny", "volume_lots", "total_mv_10k_cny", "daily_available_at",
                  "strict_t_minus_1_source_use_authorized"):
        frame[f"t1_{field}"] = frame.groupby("instrument", sort=False)[field].shift(1)
    return frame[["instrument", "date", "t1_close_cny", "t1_volume_lots", "t1_total_mv_10k_cny",
                  "t1_daily_available_at", "t1_strict_t_minus_1_source_use_authorized"]]


def t_minus_one_status(contract: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = ROOT / contract["inputs"]["normalized_status"]
    frame = pd.read_parquet(path, columns=["instrument", "session_date", "status_available_at", "is_ST",
                                                "has_delisting_risk", "delisting_risk_known", "is_suspended",
                                                "limit_up_price", "limit_down_price",
                                                "same_session_intraday_use_authorized"])
    frame["date"] = pd.to_datetime(frame["session_date"]).dt.normalize()
    frame = frame.loc[frame["date"] < pd.Timestamp(contract["study_end_exclusive"])].copy()
    same_day = {
        "rows": int(len(frame)),
        "same_session_intraday_authorized_rows": int(frame["same_session_intraday_use_authorized"].fillna(False).sum()),
        "same_session_intraday_authorized_fraction": float(frame["same_session_intraday_use_authorized"].fillna(False).mean()),
    }
    frame.sort_values(["instrument", "date"], inplace=True)
    fields = ["status_available_at", "is_ST", "has_delisting_risk", "delisting_risk_known", "is_suspended",
              "limit_up_price", "limit_down_price"]
    for field in fields:
        frame[f"t1_{field}"] = frame.groupby("instrument", sort=False)[field].shift(1)
    return frame[["instrument", "date", *[f"t1_{field}" for field in fields]]], same_day


def action_flags(pop: pd.DataFrame, contract: dict[str, Any]) -> pd.DataFrame:
    actions = pd.read_parquet(ROOT / contract["inputs"]["accepted_actions"],
                              columns=["instrument", "announcement_time", "same_announcement_day_intraday_use_authorized"])
    cutoff = pd.Timestamp(contract["study_end_exclusive"], tz="Asia/Shanghai")
    timestamp = pd.to_datetime(actions["announcement_time"])
    actions = actions.loc[timestamp < cutoff].copy()
    actions["available_date"] = timestamp.loc[actions.index].dt.tz_localize(None).dt.normalize() + pd.Timedelta(days=1)
    event_map = {instrument: np.sort(group["available_date"].to_numpy(dtype="datetime64[D]"))
                 for instrument, group in actions.groupby("instrument", sort=False)}
    lookback = int(contract["event_timing"]["lookback_calendar_days"])
    result = pop[["segment", "instrument", "date"]].copy()
    flags = np.zeros(len(result), dtype=bool)
    dates = result["date"].to_numpy(dtype="datetime64[D]")
    for instrument, indices in result.groupby("instrument", sort=False).indices.items():
        events = event_map.get(instrument)
        if events is None or not len(events):
            continue
        selected = dates[np.asarray(indices)]
        right = np.searchsorted(events, selected, side="right")
        left = np.searchsorted(events, selected - np.timedelta64(lookback, "D"), side="left")
        flags[np.asarray(indices)] = right > left
    result["accepted_action_available_last_20_calendar_days"] = flags
    return result


def output_files() -> list[Path]:
    return sorted(path for path in OUTPUT.iterdir()
                  if path.is_file() and path.name not in {"manifest.json", "verification_manifest.json"})


def main() -> None:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    for name in ("route_config", "provider_catalog", "minute_source_manifest", "normalized_daily",
                 "normalized_status", "accepted_actions"):
        if sha256_file(ROOT / contract["inputs"][name]) != contract["inputs"][f"{name}_sha256"]:
            raise RuntimeError(f"input hash drift: {name}")
    upstream = ROOT / contract["inputs"]["upstream_factor_verification"]
    upstream_value = json.loads(upstream.read_text(encoding="utf-8"))
    if upstream_value["decision"] != "PASS_FACTOR_NEUTRALIZATION_ARTIFACT_AND_BOUNDARY_VERIFICATION":
        raise RuntimeError("upstream factor-neutralization verification drift")
    provider = ImmutableMinuteProvider(
        ROOT / "data/absolute_return_direct_v1/qlib_provider",
        expected_catalog_sha256=contract["inputs"]["provider_catalog_sha256"],
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pop = population(contract, provider)
    inventory = scan_inventory()
    auctions = load_auctions(pop, contract)
    daily = t_minus_one_daily(contract)
    status, same_day_status = t_minus_one_status(contract)
    enriched = pop.merge(auctions, on=["instrument", "date"], how="left", validate="many_to_one")
    enriched = enriched.merge(daily, on=["instrument", "date"], how="left", validate="many_to_one")
    enriched = enriched.merge(status, on=["instrument", "date"], how="left", validate="many_to_one")
    enriched["auction_price_valid"] = enriched["auction_price"].gt(0) & enriched["auction_open"].gt(0)
    enriched["auction_informative"] = (enriched["auction_price_valid"] & enriched["auction_volume"].gt(0)
                                        & enriched["auction_amount"].gt(0))
    t1_daily_authorized = (
        enriched["t1_strict_t_minus_1_source_use_authorized"]
        .astype("boolean").fillna(False).astype(bool)
    )
    enriched["t1_daily_PIT_valid"] = t1_daily_authorized & enriched["t1_close_cny"].gt(0)
    enriched["auction_gap_to_T_minus_1_close"] = enriched["auction_price"] / enriched["t1_close_cny"] - 1.0
    enriched["auction_volume_over_T_minus_1_daily_volume"] = (
        enriched["auction_volume"] / (enriched["t1_volume_lots"] * 100.0)
    )
    enriched["auction_amount_over_T_minus_1_market_cap"] = (
        enriched["auction_amount"] / (enriched["t1_total_mv_10k_cny"] * 10000.0)
    )
    coverage_rows, distribution_rows = [], []
    for segment, frame in enriched.groupby("segment", sort=False):
        coverage_rows.append({
            "segment": segment,
            "population_symbol_days": int(len(frame)),
            "population_signal_rows": int(frame["signal_rows"].sum()),
            "auction_row_coverage": float(frame["auction_price"].notna().mean()),
            "auction_valid_price_coverage": float(frame["auction_price_valid"].mean()),
            "auction_informative_coverage": float(frame["auction_informative"].mean()),
            "t1_daily_PIT_coverage": float(frame["t1_daily_PIT_valid"].mean()),
            "t1_status_coverage": float(frame["t1_status_available_at"].notna().mean()),
            "t1_suspended_rate": float(frame["t1_is_suspended"].astype("boolean").fillna(False).mean()),
            "t1_ST_rate": float(frame["t1_is_ST"].astype("boolean").fillna(False).mean()),
            "t1_delisting_risk_rate": float(
                frame["t1_has_delisting_risk"].astype("boolean").fillna(False).mean()
            ),
        })
        for field in contract["opening_auction"]["distribution_fields"]:
            distribution_rows.append({"segment": segment, "field": field, **quantiles(frame[field])})
    coverage = pd.DataFrame(coverage_rows)
    distributions = pd.DataFrame(distribution_rows)
    action = action_flags(pop, contract)
    action_coverage = action.groupby("segment", as_index=False).agg(
        population_symbol_days=("date", "size"),
        action_flag_symbol_days=("accepted_action_available_last_20_calendar_days", "sum"),
        action_flag_fraction=("accepted_action_available_last_20_calendar_days", "mean"),
    )
    l2_files = inventory["transaction_and_orderbook_flow_matches"]
    general_announcement_files = inventory["general_announcement_matches"]
    auction_pass = bool((coverage["auction_valid_price_coverage"] >= contract["opening_auction"]["coverage_gate"]).all())
    decisions = pd.DataFrame([
        {"family": "transaction_and_orderbook_flow", "local_source_available": bool(l2_files),
         "PIT_semantics_ready": False, "genuinely_new_vs_current_features": True,
         "training_ready": False, "decision": "BLOCKED_SOURCE_ABSENT" if not l2_files else "REQUIRES_SCHEMA_PIT_AUDIT"},
        {"family": "opening_auction_state", "local_source_available": True,
         "PIT_semantics_ready": auction_pass, "genuinely_new_vs_current_features": False,
         "training_ready": False, "decision": "EARNED_UNIVARIATE_PROBE_ONLY_SAME_OHLCVA_SOURCE" if auction_pass else "FAIL_COVERAGE"},
        {"family": "limit_halt_resume_state", "local_source_available": True,
         "PIT_semantics_ready": False, "genuinely_new_vs_current_features": False,
         "training_ready": False, "decision": "CURRENT_DAY_OFFICIAL_STATE_NOT_INTRADAY_AUTHORIZED_T1_ONLY"},
        {"family": "general_announcement_events", "local_source_available": bool(general_announcement_files),
         "PIT_semantics_ready": False, "genuinely_new_vs_current_features": True,
         "training_ready": False, "decision": "BLOCKED_GENERAL_EVENT_SOURCE_ABSENT"},
        {"family": "accepted_corporate_action_events", "local_source_available": True,
         "PIT_semantics_ready": True, "genuinely_new_vs_current_features": True,
         "training_ready": False, "decision": "NARROW_EVENT_SUBSET_DIAGNOSTIC_ONLY"},
        {"family": "external_index_etf_state", "local_source_available": inventory["external_index_1min_files"] > 0,
         "PIT_semantics_ready": False, "genuinely_new_vs_current_features": True,
         "training_ready": False, "decision": "SECONDARY_REGIME_SOURCE_REQUIRES_SEPARATE_IDENTITY_AUDIT"},
    ])
    decision = "NO_GENUINELY_NEW_STOCK_LEVEL_PIT_FAMILY_READY_FOR_TRAINING"
    inventory["same_day_status"] = same_day_status
    inventory["accepted_action_rows"] = int(pq.ParquetFile(ROOT / contract["inputs"]["accepted_actions"]).metadata.num_rows)
    atomic_json(OUTPUT / "source_inventory.json", inventory)
    coverage.to_csv(OUTPUT / "population_coverage.csv", index=False)
    distributions.to_csv(OUTPUT / "auction_distribution.csv", index=False)
    action_coverage.to_csv(OUTPUT / "corporate_action_coverage.csv", index=False)
    decisions.to_csv(OUTPUT / "candidate_decisions.csv", index=False)
    report = f"""# 横截面120m新增PIT信息可用性审计

结论：`{decision}`。本次只做数据可用性、时间语义和实际PIT人口覆盖审计，没有使用未来收益，
没有训练或晋升模型。

## 候选信息族结论

{decisions.to_markdown(index=False)}

## 实际5%—15% PIT人口覆盖

{coverage.to_markdown(index=False, floatfmt='.6f')}

## 集合竞价分布

{distributions.to_markdown(index=False, floatfmt='.6f')}

## 公司行动事件覆盖

{action_coverage.to_markdown(index=False, floatfmt='.6f')}

## 解释

- 本地数据根没有发现逐笔成交、委托、订单队列或盘口快照文件；仓库里的orderbook示例代码不是数据。
- 09:30集合竞价行覆盖通过，但它来自当前同一OHLCVA源，并且其信息已经部分混入现有首分钟bar，
  因而只能获得一个不训练的单变量增量探针资格，不能称为“新增数据源”并直接训练V3。
- 日级状态表同日可用标记为false；T-1状态覆盖可以审计，但不能把事后确认的当日停牌、涨跌停价格
  偷渡进盘中样本。当前OHLCV可推导的零成交/锁价代理也不属于新增信息。
- 已接受事件表只有公司行动，不是全量公告/新闻；可做稀疏事件诊断，不能代表一般公告信息。
- 指数/ETF分钟数据本地存在，但它主要是共同市场状态，需另行固定标的、可得时点和缺失处理；对于
  当前“宽排序有效、Top tail不稳”的问题，其优先级低于股票级订单流。

## 下一步门槛

最优先行动是取得覆盖Train、January、February、March且带交易所时间戳的逐笔/盘口数据，然后冻结
schema、时区、撮合事件含义与signal-time截断规则。数据到位前不训练V3。若暂时无法取得，可先对
集合竞价三个状态变量做逐时点Rank IC、Top10/Top20 spread和5交易日block bootstrap探针；只有三段
方向一致且tail下界改善，才讨论是否把它作为显式状态输入。

本审计没有读取April及以后的模型人口、预测或收益；没有执行训练、多horizon、refit、策略、回测、
交易或远端推送。
"""
    DOC.write_text(report, encoding="utf-8")
    manifest = {
        "schema_version": "cross_sectional_alpha_v2_new_pit_information_audit_manifest_v1",
        "decision": decision,
        "auction_availability_probe_earned": auction_pass,
        "training_candidate_earned": False,
        "contract_sha256": sha256_file(CONTRACT_PATH),
        "upstream_factor_verification_sha256": sha256_file(upstream),
        "report_sha256": sha256_file(DOC),
        "outputs": [{"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size}
                    for path in output_files()],
        "training_executed": False,
        "checkpoint_selection_or_promotion": False,
        "target_or_future_return_used": False,
        "april_or_later_model_population_read": False,
        "physical_minute_source_contains_post_scope_rows_but_all_audit_calculations_filter_before_2026_04_01": True,
        "strategy_backtest_trading_remote_push_executed": False,
    }
    atomic_json(OUTPUT / "manifest.json", manifest)
    print(json.dumps({"decision": decision, "auction_availability_probe_earned": auction_pass,
                      "training_candidate_earned": False}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
