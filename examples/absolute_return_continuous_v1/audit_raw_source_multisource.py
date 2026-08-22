"""Bounded multi-source audit of the Courage minute-source snapshot.

The audit is deliberately read-only with respect to governed source data.  It
compares pre-April local one-minute bars, their daily aggregates, and the
normalized daily table against two independent public quote endpoints.  Raw
HTTP responses are retained with hashes so the comparison is reproducible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


START = pd.Timestamp("2025-07-01")
END_EXCLUSIVE = pd.Timestamp("2026-04-01")
SAMPLE_SYMBOLS = (
    # Six deterministic representatives of the 10%-15% PIT subset on
    # 2026-01-05: exchange x market-cap tercile.
    "600302.SH",
    "603618.SH",
    "603026.SH",
    "002667.SZ",
    "002829.SZ",
    "002364.SZ",
    # Six liquid anchors, including several corporate-action cases.
    "000001.SZ",
    "000333.SZ",
    "002594.SZ",
    "600000.SH",
    "600519.SH",
    "601318.SH",
)
UPSTREAM_MINUTE_ROOT = Path(
    "/data1/lxl/workspace/datasets/.tmp/dataset/xianyu/"
    "bounded_research_202406_202606_v1/stock_1min"
)


def _canonical_json(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode()


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _market_symbol(symbol: str) -> str:
    code, exchange = symbol.split(".")
    return ("sh" if exchange == "SH" else "sz") + code


def _fetch(url: str, *, attempts: int = 2) -> bytes:
    error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 ACOT bounded source audit",
                    "Accept": "application/json,text/plain,*/*",
                },
            )
            with urllib.request.urlopen(request, timeout=20) as response:
                return response.read()
        except Exception as exc:  # pragma: no cover - network dependent
            error = exc
            if attempt + 1 < attempts:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {error}")


def _tencent(symbol: str, raw: bytes | None = None) -> tuple[str, bytes, pd.DataFrame]:
    market_symbol = _market_symbol(symbol)
    param = f"{market_symbol},day,{START.date()},{(END_EXCLUSIVE - pd.Timedelta(days=1)).date()},400"
    url = "https://web.ifzq.gtimg.cn/appstock/app/kline/kline?" + urllib.parse.urlencode(
        {"param": param}
    )
    raw = _fetch(url) if raw is None else raw
    payload = json.loads(raw)
    rows = payload["data"][market_symbol]["day"]
    frame = pd.DataFrame(
        [row[:6] for row in rows],
        columns=["date", "open", "close", "high", "low", "volume_lots"],
    )
    frame["corporate_action_json"] = [
        json.dumps(row[6], ensure_ascii=False, sort_keys=True)
        if len(row) >= 7 and isinstance(row[6], dict)
        else None
        for row in rows
    ]
    frame["date"] = pd.to_datetime(frame["date"])
    for column in ("open", "close", "high", "low", "volume_lots"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["volume_shares"] = frame["volume_lots"] * 100.0
    return url, raw, frame


def _sina(symbol: str, raw: bytes | None = None) -> tuple[str, bytes, pd.DataFrame]:
    market_symbol = _market_symbol(symbol)
    url = (
        "https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20_data=/"
        "CN_MarketDataService.getKLineData?"
        + urllib.parse.urlencode(
            {"symbol": market_symbol, "scale": 240, "ma": "no", "datalen": 500}
        )
    )
    raw = _fetch(url) if raw is None else raw
    text = raw.decode("utf-8")
    match = re.search(r"var\s+_data=\((\[.*\])\)\s*;?\s*$", text, re.S)
    if match is None:
        raise RuntimeError(f"unexpected Sina response for {symbol}")
    frame = pd.DataFrame(json.loads(match.group(1)))
    frame = frame.rename(columns={"day": "date"})
    frame["date"] = pd.to_datetime(frame["date"])
    for column in ("open", "close", "high", "low", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame = frame.rename(columns={"volume": "volume_shares"})
    frame = frame.loc[(frame.date >= START) & (frame.date < END_EXCLUSIVE)].copy()
    return url, raw, frame


def _local_daily(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    bars = (
        pq.read_table(
            path,
            filters=[
                ("trade_date", ">=", START),
                ("trade_date", "<", END_EXCLUSIVE),
            ],
        )
        .to_pandas()
        .reset_index(drop=False)
    )
    bars["trade_date"] = pd.to_datetime(bars["trade_date"]).dt.normalize()
    bars["trade_time"] = pd.to_datetime(bars["trade_time"])
    bars["clock"] = bars["trade_time"].dt.strftime("%H:%M")
    counts = bars.groupby("trade_date", observed=True).size()
    expected_clocks = {
        "09:30",
        *pd.date_range("2000-01-01 09:31", "2000-01-01 11:30", freq="min").strftime(
            "%H:%M"
        ),
        *pd.date_range("2000-01-01 13:01", "2000-01-01 15:00", freq="min").strftime(
            "%H:%M"
        ),
    }
    clock_sets = bars.groupby("trade_date", observed=True)["clock"].agg(
        lambda value: set(value)
    )
    all_rows = []
    continuous_rows = []
    for date, group in bars.groupby("trade_date", sort=True, observed=True):
        group = group.sort_values("trade_time", kind="mergesort")
        continuous = group.loc[group.clock.ne("09:30")]
        for target, selected in ((all_rows, group), (continuous_rows, continuous)):
            target.append(
                {
                    "date": date,
                    "open": float(selected.open.iloc[0]),
                    "high": float(selected.high.max()),
                    "low": float(selected.low.min()),
                    "close": float(selected.close.iloc[-1]),
                    "volume_shares": float(selected.vol.sum()),
                    "amount_cny": float(selected.amount.sum()),
                }
            )
    full = pd.DataFrame(all_rows).set_index("date").sort_index()
    continuous = pd.DataFrame(continuous_rows).set_index("date").sort_index()
    auction_volume_share = (full.volume_shares - continuous.volume_shares) / full.volume_shares.replace(
        0, np.nan
    )
    auction_amount_share = (full.amount_cny - continuous.amount_cny) / full.amount_cny.replace(
        0, np.nan
    )
    summary = {
        "days": int(len(counts)),
        "row_count_distribution": {
            str(int(key)): int(value)
            for key, value in counts.value_counts().sort_index().items()
        },
        "all_days_exact_expected_241_clocks": bool(
            all(value == expected_clocks for value in clock_sets)
        ),
        "duplicate_trade_times": int(bars.trade_time.duplicated().sum()),
        "nan_ohlcva_cells": int(
            bars[["open", "high", "low", "close", "vol", "amount"]].isna().sum().sum()
        ),
        "negative_volume_rows": int(bars.vol.lt(0).sum()),
        "negative_amount_rows": int(bars.amount.lt(0).sum()),
        "ohlc_invariant_failures": int(
            (
                (bars.high < bars[["open", "close", "low"]].max(axis=1))
                | (bars.low > bars[["open", "close", "high"]].min(axis=1))
            ).sum()
        ),
        "auction_volume_share_mean": float(auction_volume_share.mean()),
        "auction_volume_share_p95": float(auction_volume_share.quantile(0.95)),
        "auction_amount_share_mean": float(auction_amount_share.mean()),
        "days_open_changes_when_auction_excluded": int(
            (~np.isclose(full.open, continuous.open, atol=5e-7)).sum()
        ),
        "days_high_changes_when_auction_excluded": int(
            (~np.isclose(full.high, continuous.high, atol=5e-7)).sum()
        ),
        "days_low_changes_when_auction_excluded": int(
            (~np.isclose(full.low, continuous.low, atol=5e-7)).sum()
        ),
        "days_close_changes_when_auction_excluded": int(
            (~np.isclose(full.close, continuous.close, atol=5e-7)).sum()
        ),
    }
    return full, summary


def _compare(symbol: str, local: pd.DataFrame, source: str, external: pd.DataFrame) -> pd.DataFrame:
    joined = local.reset_index().merge(
        external[["date", "open", "high", "low", "close", "volume_shares"]],
        on="date",
        how="outer",
        suffixes=("_local", "_external"),
        indicator=True,
    )
    joined.insert(0, "symbol", symbol)
    joined.insert(1, "source", source)
    overlap = joined._merge.eq("both")
    for column in ("open", "high", "low", "close"):
        joined[f"{column}_abs_diff"] = (
            joined[f"{column}_local"] - joined[f"{column}_external"]
        ).abs()
        joined[f"{column}_match"] = overlap & joined[f"{column}_abs_diff"].le(0.0051)
    joined["volume_abs_diff_shares"] = (
        joined.volume_shares_local - joined.volume_shares_external
    ).abs()
    volume_tolerance = 100.1 if source == "tencent" else 1.1
    joined["volume_match"] = overlap & joined.volume_abs_diff_shares.le(volume_tolerance)
    joined["ohlcv_match"] = joined[
        ["open_match", "high_match", "low_match", "close_match", "volume_match"]
    ].all(axis=1)
    return joined


def _internal_daily_closure(
    local_by_symbol: dict[str, pd.DataFrame], daily_path: Path
) -> pd.DataFrame:
    daily = pq.read_table(
        daily_path,
        filters=[
            ("instrument", "in", list(local_by_symbol)),
            ("session_date", ">=", START),
            ("session_date", "<", END_EXCLUSIVE),
        ],
    ).to_pandas()
    daily["session_date"] = pd.to_datetime(daily.session_date).dt.normalize()
    rows = []
    for symbol, local in local_by_symbol.items():
        left = local.reset_index().rename(columns={"date": "session_date"})
        right = daily.loc[daily.instrument.eq(symbol)].copy()
        joined = left.merge(right, on="session_date", how="outer", indicator=True)
        for row in joined.to_dict(orient="records"):
            record = {
                "instrument": symbol,
                "session_date": row["session_date"],
                "merge_status": row["_merge"],
                "close_abs_diff": abs(row["close"] - row["close_cny"])
                if pd.notna(row["close"]) and pd.notna(row["close_cny"])
                else np.nan,
                "volume_lots_abs_diff": abs(row["volume_shares"] / 100.0 - row["volume_lots"])
                if pd.notna(row["volume_shares"]) and pd.notna(row["volume_lots"])
                else np.nan,
                "turnover_rate_reconstruction_diff": abs(
                    row["volume_lots"] / row["float_share_10k_shares"] - row["turnover_rate_percent"]
                )
                if pd.notna(row["volume_lots"])
                and pd.notna(row["float_share_10k_shares"])
                and row["float_share_10k_shares"] > 0
                and pd.notna(row["turnover_rate_percent"])
                else np.nan,
                "turnover_rate_f_reconstruction_diff": abs(
                    row["volume_lots"] / row["free_share_10k_shares"] - row["turnover_rate_f_percent"]
                )
                if pd.notna(row["volume_lots"])
                and pd.notna(row["free_share_10k_shares"])
                and row["free_share_10k_shares"] > 0
                and pd.notna(row["turnover_rate_f_percent"])
                else np.nan,
                "total_mv_reconstruction_diff_10k_cny": abs(
                    row["close_cny"] * row["total_share_10k_shares"] - row["total_mv_10k_cny"]
                )
                if pd.notna(row["close_cny"])
                and pd.notna(row["total_share_10k_shares"])
                and pd.notna(row["total_mv_10k_cny"])
                else np.nan,
                "circ_mv_reconstruction_diff_10k_cny": abs(
                    row["close_cny"] * row["float_share_10k_shares"] - row["circ_mv_10k_cny"]
                )
                if pd.notna(row["close_cny"])
                and pd.notna(row["float_share_10k_shares"])
                and pd.notna(row["circ_mv_10k_cny"])
                else np.nan,
            }
            rows.append(record)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/absolute_return_continuous_v1/raw_source_multisource_audit_v1"),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    output = (root / args.output).resolve() if not args.output.is_absolute() else args.output
    output.mkdir(parents=True, exist_ok=True)
    raw_output = output / "external_raw"
    raw_output.mkdir(exist_ok=True)

    minute_root = root / "data/absolute_return_direct_v1/source/minute_snapshot/stock_1min"
    daily_path = root / "data/absolute_return_direct_v1/source/normalized_daily/normalized_daily.parquet"
    local_by_symbol: dict[str, pd.DataFrame] = {}
    upstream_comparison = []
    time_axis: dict[str, Any] = {}
    comparisons = []
    tencent_actions = []
    fetch_manifest = []
    failures = []

    for symbol in SAMPLE_SYMBOLS:
        local_path = minute_root / f"{symbol}.parquet"
        local, axis_summary = _local_daily(local_path)
        local_by_symbol[symbol] = local
        time_axis[symbol] = axis_summary
        exact_columns = [
            "ts_code",
            "open",
            "high",
            "low",
            "close",
            "vol",
            "amount",
            "trade_date",
            "trade_time",
        ]
        exact_filters = [
            ("trade_date", ">=", START),
            ("trade_date", "<", END_EXCLUSIVE),
        ]
        local_exact = (
            pq.read_table(local_path, columns=exact_columns, filters=exact_filters)
            .to_pandas()
            .reset_index(drop=False)[exact_columns]
        )
        upstream_exact = (
            pq.read_table(
                UPSTREAM_MINUTE_ROOT / f"{symbol}.parquet",
                columns=exact_columns,
                filters=exact_filters,
            )
            .to_pandas()
            .reset_index(drop=False)[exact_columns]
        )
        upstream_comparison.append(
            {
                "symbol": symbol,
                "local_rows": len(local_exact),
                "upstream_rows": len(upstream_exact),
                "exact_equal": local_exact.equals(upstream_exact),
            }
        )
        for source, fetcher in (("tencent", _tencent), ("sina", _sina)):
            try:
                raw_path = raw_output / f"{symbol}.{source}.raw"
                cached = raw_path.read_bytes() if raw_path.is_file() else None
                url, raw, external = fetcher(symbol, cached)
                raw_path.write_bytes(raw)
                fetch_manifest.append(
                    {
                        "symbol": symbol,
                        "source": source,
                        "url": url,
                        "bytes": len(raw),
                        "sha256": _sha256(raw),
                        "rows_in_bounded_period": int(len(external)),
                        "raw_path": str(raw_path.relative_to(root)),
                    }
                )
                comparisons.append(_compare(symbol, local, source, external))
                if source == "tencent":
                    action_rows = external.loc[
                        external.corporate_action_json.notna(),
                        ["date", "corporate_action_json"],
                    ].copy()
                    action_rows.insert(0, "symbol", symbol)
                    tencent_actions.append(action_rows)
            except Exception as exc:  # pragma: no cover - network dependent
                failures.append({"symbol": symbol, "source": source, "error": str(exc)})

    comparison = pd.concat(comparisons, ignore_index=True)
    comparison.to_csv(output / "external_ohlcv_comparison.csv", index=False)
    overlap = comparison.loc[comparison._merge.eq("both")].copy()
    symbol_summary = (
        overlap.groupby(["source", "symbol"], observed=True)
        .agg(
            overlap_days=("date", "size"),
            exact_ohlcv_days=("ohlcv_match", "sum"),
            max_open_abs_diff=("open_abs_diff", "max"),
            max_high_abs_diff=("high_abs_diff", "max"),
            max_low_abs_diff=("low_abs_diff", "max"),
            max_close_abs_diff=("close_abs_diff", "max"),
            max_volume_abs_diff_shares=("volume_abs_diff_shares", "max"),
        )
        .reset_index()
    )
    symbol_summary["ohlcv_match_rate"] = (
        symbol_summary.exact_ohlcv_days / symbol_summary.overlap_days
    )
    symbol_summary.to_csv(output / "external_symbol_summary.csv", index=False)
    upstream_frame = pd.DataFrame(upstream_comparison)
    upstream_frame.to_csv(output / "snapshot_upstream_exact_comparison.csv", index=False)

    internal = _internal_daily_closure(local_by_symbol, daily_path)
    internal.to_csv(output / "internal_daily_closure.csv", index=False)
    internal_both = internal.loc[internal.merge_status.eq("both")]
    external_actions = (
        pd.concat(tencent_actions, ignore_index=True)
        if tencent_actions
        else pd.DataFrame(columns=["symbol", "date", "corporate_action_json"])
    )
    local_actions = pd.read_parquet(
        root
        / "data/absolute_return_direct_v1/source/accepted_actions/accepted_effective_dated_corporate_actions.parquet"
    )
    local_actions["ex_date"] = pd.to_datetime(local_actions.ex_date).dt.normalize()
    local_actions = local_actions.loc[
        local_actions.instrument.isin(SAMPLE_SYMBOLS)
        & local_actions.ex_date.ge(START)
        & local_actions.ex_date.lt(END_EXCLUSIVE),
        [
            "instrument",
            "ex_date",
            "cash_dividend_per_10",
            "stock_dividend_per_10",
            "capitalization_per_10",
            "implementation_description",
            "source",
        ],
    ]
    action_comparison = local_actions.merge(
        external_actions,
        left_on=["instrument", "ex_date"],
        right_on=["symbol", "date"],
        how="outer",
        indicator=True,
    )
    action_comparison.to_csv(output / "corporate_action_comparison.csv", index=False)
    status = pd.read_parquet(
        root / "data/absolute_return_direct_v1/source/normalized_status/effective_dated_status.parquet"
    )
    status["session_date"] = pd.to_datetime(status.session_date).dt.normalize()
    status = status.loc[
        status.session_date.ge(START) & status.session_date.lt(END_EXCLUSIVE)
    ]
    status_summary = (
        status.groupby("source_suspend_type", dropna=False, observed=True)
        .agg(rows=("instrument", "size"), is_suspended_rows=("is_suspended", "sum"))
        .reset_index()
    )
    status_summary.to_csv(output / "status_suspend_type_summary.csv", index=False)
    resume_rows = int(status.source_suspend_type.eq("R").sum())
    summary = {
        "schema_version": "ACOT_RAW_SOURCE_MULTISOURCE_AUDIT_V1",
        "bounded_period": {
            "start_inclusive": str(START.date()),
            "end_exclusive": str(END_EXCLUSIVE.date()),
        },
        "sample_symbols": list(SAMPLE_SYMBOLS),
        "sample_design": "six deterministic 10%-15% PIT representatives plus six liquid/corporate-action anchors",
        "external_sources": sorted(overlap.source.unique().tolist()),
        "network_failures": failures,
        "external_overlap_rows": int(len(overlap)),
        "external_ohlcv_match_rows": int(overlap.ohlcv_match.sum()),
        "external_ohlcv_match_rate": float(overlap.ohlcv_match.mean()),
        "external_price_mismatch_rows": int(
            (~overlap[["open_match", "high_match", "low_match", "close_match"]].all(axis=1)).sum()
        ),
        "external_volume_mismatch_rows": int((~overlap.volume_match).sum()),
        "local_only_calendar_rows": int(comparison._merge.eq("left_only").sum()),
        "external_only_calendar_rows": int(comparison._merge.eq("right_only").sum()),
        "internal_daily_overlap_rows": int(len(internal_both)),
        "internal_close_max_abs_diff": float(internal_both.close_abs_diff.max()),
        "internal_volume_lots_max_abs_diff": float(
            internal_both.volume_lots_abs_diff.max()
        ),
        "internal_turnover_rate_max_abs_diff": float(
            internal_both.turnover_rate_reconstruction_diff.max()
        ),
        "internal_turnover_rate_f_max_abs_diff": float(
            internal_both.turnover_rate_f_reconstruction_diff.max()
        ),
        "internal_total_mv_max_abs_diff_10k_cny": float(
            internal_both.total_mv_reconstruction_diff_10k_cny.max()
        ),
        "internal_circ_mv_max_abs_diff_10k_cny": float(
            internal_both.circ_mv_reconstruction_diff_10k_cny.max()
        ),
        "corporate_action_local_rows": int(len(local_actions)),
        "corporate_action_tencent_rows": int(len(external_actions)),
        "corporate_action_date_match_rows": int(action_comparison._merge.eq("both").sum()),
        "corporate_action_local_only_rows": int(
            action_comparison._merge.eq("left_only").sum()
        ),
        "corporate_action_tencent_only_rows": int(
            action_comparison._merge.eq("right_only").sum()
        ),
        "snapshot_upstream_exact_symbols": int(upstream_frame.exact_equal.sum()),
        "snapshot_upstream_sample_symbols": int(len(upstream_frame)),
        "status_resume_R_rows_misclassified_as_suspended": resume_rows,
        "status_resume_R_unique_symbols": int(
            status.loc[status.source_suspend_type.eq("R"), "instrument"].nunique()
        ),
        "time_axis": time_axis,
        "fetch_manifest": fetch_manifest,
    }
    (output / "audit_summary.json").write_bytes(_canonical_json(summary))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
