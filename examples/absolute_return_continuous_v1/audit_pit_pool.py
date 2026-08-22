"""Audit the frozen 5%-15% turnover PIT pool without model training.

The audit is descriptive and uses only the accepted July 2025--March 2026
membership/provider plus frozen Origin-1 predictions through March 2026.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from qlib.contrib.data.absolute_return_direct_v1.dataset import _Provider

ROOT = Path(__file__).resolve().parents[2]
PROVIDER_ROOT = ROOT / "data/absolute_return_direct_v1/qlib_provider"
MEMBERSHIP_ROOT = ROOT / (
    "artifacts/absolute_return_direct_v1/stages/membership/"
    "authorization-160edba4da4838fc346a5e80"
)
CONTINUOUS_ROOT = ROOT / (
    "artifacts/absolute_return_continuous_v1/run_v1/origin_2026_01"
)
OUTPUT = ROOT / "artifacts/absolute_return_continuous_v1/pit_pool_audit_v1"
DOC = ROOT / "docs/absolute_return_continuous_v1/PIT_POOL_AUDIT_20260821.md"
HORIZONS = (5, 15, 30, 60, 120, 240, 480)
TURNOVER_LABELS = ("5_7p5", "7p5_10", "10_12p5", "12p5_15")


class PitPoolAuditError(RuntimeError):
    """Raised when the PIT pool audit identity or population drifts."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _summary(values: Iterable[float]) -> dict[str, float | int | None]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "max": None,
        }
    quantiles = np.quantile(array, [0.25, 0.5, 0.75])
    return {
        "count": len(array),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "min": float(array.min()),
        "p25": float(quantiles[0]),
        "median": float(quantiles[1]),
        "p75": float(quantiles[2]),
        "max": float(array.max()),
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else math.nan


def membership_stability(
    membership: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    dates = pd.DatetimeIndex(sorted(membership.signal_date.unique()))
    sets = {
        date: set(
            membership.loc[membership.signal_date.eq(date), "instrument"].astype(str)
        )
        for date in dates
    }
    turnover_by_date = {
        date: membership.loc[membership.signal_date.eq(date)].set_index("instrument")[
            "turnover_mean_60_percent"
        ]
        for date in dates
    }
    records: list[dict[str, Any]] = []
    for position, date in enumerate(dates):
        current = sets[date]
        item: dict[str, Any] = {"signal_date": date, "members": len(current)}
        for lag in (1, 5, 20):
            if position < lag:
                item[f"jaccard_{lag}"] = math.nan
                continue
            previous = sets[dates[position - lag]]
            item[f"jaccard_{lag}"] = _jaccard(current, previous)
        if position:
            previous = sets[dates[position - 1]]
            entrants = current - previous
            exits = previous - current
            union = current | previous
            item.update(
                {
                    "entrants": len(entrants),
                    "exits": len(exits),
                    "daily_churn_union": (len(entrants) + len(exits)) / len(union),
                    "entrant_near_boundary_0p5_share": float(
                        (
                            np.minimum(
                                turnover_by_date[date].reindex(entrants).to_numpy()
                                - 5.0,
                                15.0
                                - turnover_by_date[date].reindex(entrants).to_numpy(),
                            )
                            <= 0.5
                        ).mean()
                    )
                    if entrants
                    else math.nan,
                    "exit_prior_near_boundary_0p5_share": float(
                        (
                            np.minimum(
                                turnover_by_date[dates[position - 1]]
                                .reindex(exits)
                                .to_numpy()
                                - 5.0,
                                15.0
                                - turnover_by_date[dates[position - 1]]
                                .reindex(exits)
                                .to_numpy(),
                            )
                            <= 0.5
                        ).mean()
                    )
                    if exits
                    else math.nan,
                }
            )
        else:
            item.update(
                {
                    "entrants": math.nan,
                    "exits": math.nan,
                    "daily_churn_union": math.nan,
                    "entrant_near_boundary_0p5_share": math.nan,
                    "exit_prior_near_boundary_0p5_share": math.nan,
                }
            )
        records.append(item)
    daily = pd.DataFrame(records)

    date_to_position = {date: index for index, date in enumerate(dates)}
    episode_lengths: list[int] = []
    gap_lengths: list[int] = []
    for _, group in membership.groupby("instrument", sort=False):
        positions = np.asarray(
            sorted(date_to_position[pd.Timestamp(date)] for date in group.signal_date),
            dtype=np.int64,
        )
        if not len(positions):
            continue
        boundaries = np.flatnonzero(np.diff(positions) > 1)
        starts = np.r_[0, boundaries + 1]
        stops = np.r_[boundaries + 1, len(positions)]
        episode_lengths.extend((stops - starts).tolist())
        if len(starts) > 1:
            gap_lengths.extend(
                (positions[starts[1:]] - positions[stops[:-1] - 1] - 1).tolist()
            )
    summary = {
        "dates": len(dates),
        "union_instruments": int(membership.instrument.nunique()),
        "daily_member_count": _summary(daily.members),
        "daily_churn_union": _summary(daily.daily_churn_union),
        "jaccard_1": _summary(daily.jaccard_1),
        "jaccard_5": _summary(daily.jaccard_5),
        "jaccard_20": _summary(daily.jaccard_20),
        "episode_length_sessions": _summary(episode_lengths),
        "episode_one_session_share": float((np.asarray(episode_lengths) == 1).mean()),
        "reentry_gap_sessions": _summary(gap_lengths),
        "entrant_near_boundary_0p5_share": _summary(
            daily.entrant_near_boundary_0p5_share
        ),
        "exit_prior_near_boundary_0p5_share": _summary(
            daily.exit_prior_near_boundary_0p5_share
        ),
    }
    return daily, summary


def _masked_values(
    provider: _Provider, position: int, field: str, indices: np.ndarray
) -> np.ndarray:
    values = np.asarray(provider.array(position, field)[indices], dtype=np.float64)
    available_path = provider.path(position, f"{field}__available")
    missing_path = provider.path(position, f"{field}__data_missing")
    if available_path.is_file() and missing_path.is_file():
        available = provider.array(position, f"{field}__available")[indices] > 0.5
        missing = provider.array(position, f"{field}__data_missing")[indices] > 0.5
        values[~(available & ~missing & np.isfinite(values))] = np.nan
    else:
        values[~np.isfinite(values)] = np.nan
    return values


def enrich_daily_attributes(
    membership: pd.DataFrame,
    signal_grid: pd.DataFrame,
    provider: _Provider,
) -> pd.DataFrame:
    dates = pd.DatetimeIndex(sorted(membership.signal_date.unique()))
    if dates.min() < pd.Timestamp("2025-07-01") or dates.max() >= pd.Timestamp(
        "2026-04-01"
    ):
        raise PitPoolAuditError("membership date boundary drift")
    grouped_offsets = signal_grid.groupby("session_date", sort=True)[
        "global_minute_offset"
    ].apply(lambda value: np.asarray(value, dtype=np.int64))
    if not all(len(value) == 48 for value in grouped_offsets):
        raise PitPoolAuditError("signal grid is not 48 states per day")
    first_offset = {
        pd.Timestamp(date): int(value[0]) for date, value in grouped_offsets.items()
    }
    signal_offsets = {
        pd.Timestamp(date): np.asarray(value, dtype=np.int64)
        for date, value in grouped_offsets.items()
    }
    normalized = provider.calendar.normalize()
    day_positions = {
        date: np.flatnonzero(normalized == date).astype(np.int64) for date in dates
    }
    if any(len(value) != 240 for value in day_positions.values()):
        raise PitPoolAuditError("provider day is not 240 official minutes")
    symbol_to_position = {
        symbol: index for index, symbol in enumerate(provider.symbols)
    }
    output = membership.copy()
    output["symbol_position"] = output.instrument.map(symbol_to_position)
    if output.symbol_position.isna().any():
        raise PitPoolAuditError("membership instrument absent from provider")
    output["symbol_position"] = output.symbol_position.astype(np.int32)
    columns = {
        "market_cap_log": np.full(len(output), np.nan),
        "daily_vol_20": np.full(len(output), np.nan),
        "industry_id": np.full(len(output), np.nan),
        "industry_known": np.zeros(len(output), dtype=bool),
        "daily_amount_cny": np.full(len(output), np.nan),
        "daily_high_low_range": np.full(len(output), np.nan),
        "daily_open_close_return": np.full(len(output), np.nan),
        "signal_amount_ratio_20_median": np.full(len(output), np.nan),
        "signal_volume_ratio_20_median": np.full(len(output), np.nan),
        "signal_realized_vol_20_median": np.full(len(output), np.nan),
        "signal_high_low_range_20_median": np.full(len(output), np.nan),
    }
    for position, row_indices in output.groupby(
        "symbol_position", sort=False
    ).groups.items():
        rows = np.asarray(row_indices, dtype=np.int64)
        row_dates = pd.DatetimeIndex(output.loc[rows, "signal_date"])
        first = np.asarray([first_offset[date] for date in row_dates], dtype=np.int64)
        columns["market_cap_log"][rows] = _masked_values(
            provider, int(position), "market_cap_log", first
        )
        columns["daily_vol_20"][rows] = _masked_values(
            provider, int(position), "daily_vol_20", first
        )
        industry = np.asarray(
            provider.array(int(position), "industry_id")[first], dtype=np.float64
        )
        known = provider.array(int(position), "industry_known")[first] > 0.5
        columns["industry_id"][rows] = np.where(known, industry, 0.0)
        columns["industry_known"][rows] = known

        amount = provider.array(int(position), "amount")
        high = provider.array(int(position), "high")
        low = provider.array(int(position), "low")
        open_price = provider.array(int(position), "open")
        close = provider.array(int(position), "close")
        bar_available = provider.array(int(position), "bar_available") > 0.5
        for row, date in zip(rows, row_dates, strict=True):
            day = day_positions[date]
            usable = bar_available[day]
            day_amount = np.asarray(amount[day], dtype=np.float64)
            day_high = np.asarray(high[day], dtype=np.float64)
            day_low = np.asarray(low[day], dtype=np.float64)
            day_open = np.asarray(open_price[day], dtype=np.float64)
            day_close = np.asarray(close[day], dtype=np.float64)
            valid = usable & np.isfinite(day_amount) & (day_amount >= 0)
            if valid.any():
                columns["daily_amount_cny"][row] = float(day_amount[valid].sum())
            price_valid = (
                usable
                & np.isfinite(day_high)
                & np.isfinite(day_low)
                & np.isfinite(day_open)
                & np.isfinite(day_close)
                & (day_low > 0)
                & (day_open > 0)
                & (day_close > 0)
            )
            if price_valid.any():
                columns["daily_high_low_range"][row] = float(
                    day_high[price_valid].max() / day_low[price_valid].min() - 1.0
                )
                first_valid = int(np.flatnonzero(price_valid)[0])
                last_valid = int(np.flatnonzero(price_valid)[-1])
                columns["daily_open_close_return"][row] = float(
                    day_close[last_valid] / day_open[first_valid] - 1.0
                )
        for field, target in (
            ("stock_amount_ratio_20", "signal_amount_ratio_20_median"),
            ("stock_volume_ratio_20", "signal_volume_ratio_20_median"),
            ("stock_realized_vol_20", "signal_realized_vol_20_median"),
            ("stock_high_low_range_20", "signal_high_low_range_20_median"),
        ):
            value_array = provider.array(int(position), field)
            available_array = provider.array(int(position), f"{field}__available") > 0.5
            missing_array = (
                provider.array(int(position), f"{field}__data_missing") > 0.5
            )
            for row, date in zip(rows, row_dates, strict=True):
                offsets = signal_offsets[date]
                usable = available_array[offsets] & ~missing_array[offsets]
                values = np.asarray(value_array[offsets], dtype=np.float64)
                usable &= np.isfinite(values)
                if usable.any():
                    columns[target][row] = float(np.median(values[usable]))
    for name, values in columns.items():
        output[name] = values
    output["market_cap_100m_cny"] = np.exp(output.market_cap_log) / 1e4
    output["turnover_band"] = pd.cut(
        output.turnover_mean_60_percent,
        bins=[5.0, 7.5, 10.0, 12.5, 15.0],
        labels=TURNOVER_LABELS,
        include_lowest=True,
        right=True,
    ).astype("string")
    cap_rank = output.groupby("signal_date", sort=False).market_cap_log.rank(
        method="average", pct=True
    )
    output["cap_tercile"] = pd.cut(
        cap_rank,
        bins=[0.0, 1 / 3, 2 / 3, 1.0],
        labels=["small", "middle", "large"],
        include_lowest=True,
    ).astype("string")
    vocabulary = json.loads(
        (PROVIDER_ROOT / "industry_vocabulary.json").read_text(encoding="utf-8")
    )
    reverse = {int(value): key for key, value in vocabulary.items()}
    output["industry_code"] = output.industry_id.fillna(0).astype(int).map(reverse)
    return output


def distribution_audit(
    attributes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    fields = (
        "turnover_mean_60_percent",
        "market_cap_100m_cny",
        "daily_vol_20",
        "daily_amount_cny",
        "daily_high_low_range",
        "signal_amount_ratio_20_median",
        "signal_volume_ratio_20_median",
    )
    records: list[dict[str, Any]] = []
    for date, group in attributes.groupby("signal_date", sort=True):
        for field in fields:
            values = group[field].to_numpy(dtype=np.float64)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            q = np.quantile(values, [0.1, 0.25, 0.5, 0.75, 0.9])
            records.append(
                {
                    "signal_date": date,
                    "field": field,
                    "rows": len(values),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                    "p10": float(q[0]),
                    "p25": float(q[1]),
                    "median": float(q[2]),
                    "p75": float(q[3]),
                    "p90": float(q[4]),
                    "p90_p10_ratio": float(q[4] / q[0]) if q[0] > 0 else math.nan,
                    "iqr_over_median": float((q[3] - q[1]) / abs(q[2]))
                    if q[2]
                    else math.nan,
                }
            )
    daily = pd.DataFrame(records)
    monthly_source = attributes.copy()
    monthly_source["month"] = monthly_source.signal_date.dt.to_period("M").astype(str)
    monthly_records: list[dict[str, Any]] = []
    for (month, field), group in monthly_source.melt(
        id_vars=["month"], value_vars=list(fields), var_name="field", value_name="value"
    ).groupby(["month", "field"], sort=True):
        values = group.value.to_numpy(dtype=np.float64)
        values = values[np.isfinite(values)]
        q = np.quantile(values, [0.1, 0.25, 0.5, 0.75, 0.9])
        monthly_records.append(
            {
                "month": month,
                "field": field,
                "rows": len(values),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "p10": float(q[0]),
                "p25": float(q[1]),
                "median": float(q[2]),
                "p75": float(q[3]),
                "p90": float(q[4]),
            }
        )
    monthly = pd.DataFrame(monthly_records)
    summary: dict[str, Any] = {}
    for field in fields:
        selected = daily.loc[daily.field.eq(field)]
        summary[field] = {
            "daily_median": _summary(selected["median"]),
            "daily_p90_p10_ratio": _summary(selected["p90_p10_ratio"]),
            "daily_iqr_over_median": _summary(selected["iqr_over_median"]),
            "coverage": float(attributes[field].notna().mean()),
        }
    boundary_distance = np.minimum(
        attributes.turnover_mean_60_percent - 5.0,
        15.0 - attributes.turnover_mean_60_percent,
    )
    summary["turnover_boundary_share"] = {
        "within_0p25": float((boundary_distance <= 0.25).mean()),
        "within_0p5": float((boundary_distance <= 0.5).mean()),
        "within_1p0": float((boundary_distance <= 1.0).mean()),
    }
    correlations: dict[str, Any] = {}
    for field in (
        "market_cap_log",
        "daily_vol_20",
        "daily_amount_cny",
        "daily_high_low_range",
        "signal_amount_ratio_20_median",
    ):
        values = attributes.groupby("signal_date", sort=False).apply(
            lambda group, selected_field=field: group.turnover_mean_60_percent.corr(
                group[selected_field], method="spearman"
            ),
            include_groups=False,
        )
        correlations[f"turnover_vs_{field}_spearman"] = _summary(values)
    summary["daily_cross_sectional_correlations"] = correlations
    return daily, monthly, summary


def concentration_audit(
    attributes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    daily_records: list[dict[str, Any]] = []
    for date, group in attributes.groupby("signal_date", sort=True):
        cap = group.market_cap_100m_cny.to_numpy(dtype=np.float64)
        cap = cap[np.isfinite(cap) & (cap > 0)]
        weights = cap / cap.sum()
        sorted_weights = np.sort(weights)[::-1]
        counts = group.industry_code.fillna("UNKNOWN").value_counts()
        shares = counts / counts.sum()
        daily_records.append(
            {
                "signal_date": date,
                "members": len(group),
                "cap_hhi": float(np.square(weights).sum()),
                "cap_effective_names": float(1.0 / np.square(weights).sum()),
                "cap_top_10pct_share": float(
                    sorted_weights[: max(1, math.ceil(len(weights) * 0.1))].sum()
                ),
                "cap_top_20pct_share": float(
                    sorted_weights[: max(1, math.ceil(len(weights) * 0.2))].sum()
                ),
                "industry_hhi": float(np.square(shares).sum()),
                "industry_effective_count": float(1.0 / np.square(shares).sum()),
                "industry_top1_share": float(shares.iloc[0]),
                "industry_top5_share": float(shares.iloc[:5].sum()),
                "industry_count": len(counts),
                "unknown_industry_share": float(
                    (group.industry_code.eq("UNKNOWN")).mean()
                ),
            }
        )
    daily = pd.DataFrame(daily_records)
    overall_industry = (
        attributes.industry_code.fillna("UNKNOWN")
        .value_counts()
        .rename_axis("industry_code")
        .reset_index(name="member_days")
    )
    overall_industry["member_day_share"] = overall_industry.member_days / len(
        attributes
    )
    summary = {
        "cap_hhi": _summary(daily.cap_hhi),
        "cap_effective_names": _summary(daily.cap_effective_names),
        "cap_top_10pct_share": _summary(daily.cap_top_10pct_share),
        "cap_top_20pct_share": _summary(daily.cap_top_20pct_share),
        "industry_hhi": _summary(daily.industry_hhi),
        "industry_effective_count": _summary(daily.industry_effective_count),
        "industry_top1_share": _summary(daily.industry_top1_share),
        "industry_top5_share": _summary(daily.industry_top5_share),
        "industry_count": _summary(daily.industry_count),
        "unknown_industry_share": _summary(daily.unknown_industry_share),
        "top_industries_by_member_days": overall_industry.head(10).to_dict("records"),
    }
    return daily, overall_industry, summary


def _auc(truth: np.ndarray, score: np.ndarray) -> float:
    positive = int(truth.sum())
    negative = int(len(truth) - positive)
    if not positive or not negative:
        return math.nan
    ranks = pd.Series(score).rank(method="average").to_numpy(dtype=np.float64)
    return float(
        (ranks[truth].sum() - positive * (positive + 1) / 2) / (positive * negative)
    )


def _performance_metrics(frame: pd.DataFrame, horizon: int) -> dict[str, Any]:
    valid = frame[f"valid_{horizon}"].to_numpy(dtype=bool)
    target = frame.loc[valid, f"target_{horizon}"].to_numpy(dtype=np.float64)
    prediction = frame.loc[valid, f"prediction_{horizon}"].to_numpy(dtype=np.float64)
    calendar = frame.loc[valid, "calendar_index"].to_numpy(dtype=np.int64)
    finite = np.isfinite(target) & np.isfinite(prediction)
    target, prediction, calendar = target[finite], prediction[finite], calendar[finite]
    error = prediction - target
    zero_rmse = float(np.sqrt(np.square(target).mean()))
    active = target != 0
    truth = target[active] > 0
    pred_up = prediction[active] > 0
    pred_down = prediction[active] < 0
    tp = int((truth & pred_up).sum())
    fn = int((truth & ~pred_up).sum())
    tn = int((~truth & pred_down).sum())
    fp = int((~truth & ~pred_down).sum())
    recall_up = tp / (tp + fn) if tp + fn else math.nan
    recall_down = tn / (tn + fp) if tn + fp else math.nan
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    accuracy = (tp + tn) / len(truth)
    majority = max(float(truth.mean()), float((~truth).mean()))
    centered_target = target - target.mean()
    centered_prediction = prediction - prediction.mean()
    pearson_denominator = math.sqrt(
        float(np.square(centered_target).sum() * np.square(centered_prediction).sum())
    )
    cross = pd.DataFrame(
        {"calendar_index": calendar, "target": target, "prediction": prediction}
    )
    grouped = cross.groupby("calendar_index", sort=False)
    rank_ic = (
        grouped.apply(
            lambda group: group.prediction.corr(group.target, method="spearman"),
            include_groups=False,
        )
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    return {
        "rows": len(target),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "zero_rmse_skill": 1.0 - float(np.sqrt(np.square(error).mean())) / zero_rmse,
        "target_mean": float(target.mean()),
        "target_std": float(target.std(ddof=0)),
        "target_up_rate": float(truth.mean()),
        "accuracy": accuracy,
        "majority_accuracy": majority,
        "accuracy_excess_vs_majority": accuracy - majority,
        "balanced_accuracy": (recall_up + recall_down) / 2,
        "mcc": (tp * tn - fp * fn) / denominator if denominator else 0.0,
        "auc": _auc(truth, prediction[active]),
        "pearson": float(
            (centered_target * centered_prediction).sum() / pearson_denominator
        )
        if pearson_denominator
        else 0.0,
        "rank_ic": float(rank_ic.mean()),
        "rank_ic_timestamps": len(rank_ic),
    }


def subgroup_performance(
    attributes: pd.DataFrame, provider: _Provider
) -> tuple[pd.DataFrame, dict[str, Any]]:
    predictions = {
        "jan": CONTINUOUS_ROOT
        / "valid_evaluation/valid_predictions_and_targets.parquet",
        "feb": CONTINUOUS_ROOT
        / "frozen_temporal_transfer/origin_2026_02/predictions_and_targets.parquet",
        "mar": CONTINUOUS_ROOT
        / "frozen_temporal_transfer/origin_2026_03/predictions_and_targets.parquet",
    }
    attribute_columns = [
        "symbol_position",
        "signal_date",
        "turnover_band",
        "cap_tercile",
        "industry_code",
        "turnover_mean_60_percent",
        "market_cap_log",
    ]
    keys = attributes[attribute_columns].copy()
    records: list[dict[str, Any]] = []
    join_coverage: dict[str, float] = {}
    for period, path in predictions.items():
        frame = pd.read_parquet(path)
        if frame.calendar_index.max() >= provider.calendar.searchsorted(
            pd.Timestamp("2026-04-01"), side="left"
        ):
            raise PitPoolAuditError("prediction reads April or later")
        frame["signal_date"] = pd.to_datetime(
            provider.calendar[frame.calendar_index.to_numpy(dtype=np.int64)]
        ).normalize()
        frame = frame.merge(
            keys,
            on=["symbol_position", "signal_date"],
            how="left",
            validate="many_to_one",
            indicator=True,
        )
        join_coverage[period] = float(frame._merge.eq("both").mean())
        if join_coverage[period] != 1.0:
            raise PitPoolAuditError(f"prediction/attribute join drift: {period}")
        frame = frame.drop(columns="_merge")
        for grouping, names in (
            ("turnover_band", TURNOVER_LABELS),
            ("cap_tercile", ("small", "middle", "large")),
        ):
            for name in names:
                selected = frame.loc[frame[grouping].eq(name)]
                if selected.empty:
                    raise PitPoolAuditError(f"empty subgroup: {grouping}/{name}")
                for horizon in HORIZONS:
                    records.append(
                        {
                            "period": period,
                            "grouping": grouping,
                            "group": name,
                            "horizon": horizon,
                            **_performance_metrics(selected, horizon),
                        }
                    )
    result = pd.DataFrame(records)
    summary: dict[str, Any] = {"join_coverage": join_coverage}
    for horizon in (120, 240, 480):
        selected = result.loc[result.horizon.eq(horizon)]
        for metric in (
            "zero_rmse_skill",
            "accuracy_excess_vs_majority",
            "balanced_accuracy",
            "auc",
            "rank_ic",
        ):
            ranges = selected.groupby(["period", "grouping"])[metric].agg(
                lambda value: float(value.max() - value.min())
            )
            summary[f"h{horizon}_{metric}_subgroup_range"] = {
                f"{period}_{grouping}": float(value)
                for (period, grouping), value in ranges.items()
            }
    return result, summary


def _render(
    *,
    membership_summary: dict[str, Any],
    distribution_summary: dict[str, Any],
    concentration_summary: dict[str, Any],
    performance: pd.DataFrame,
    attributes: pd.DataFrame,
) -> str:
    count = membership_summary["daily_member_count"]
    churn = membership_summary["daily_churn_union"]
    episode = membership_summary["episode_length_sessions"]
    turnover = distribution_summary["turnover_mean_60_percent"]
    cap = distribution_summary["market_cap_100m_cny"]
    amount = distribution_summary["daily_amount_cny"]
    vol = distribution_summary["daily_vol_20"]
    correlations = distribution_summary["daily_cross_sectional_correlations"]
    turnover_performance = performance.loc[performance.grouping.eq("turnover_band")]
    turnover_means = turnover_performance.groupby("group", observed=False)[
        ["zero_rmse_skill", "balanced_accuracy", "auc", "rank_ic"]
    ].mean()
    turnover_wins = {
        metric: turnover_performance.loc[
            turnover_performance.groupby(["period", "horizon"])[metric].idxmax(),
            "group",
        ].value_counts()
        for metric in ("zero_rmse_skill", "balanced_accuracy", "auc", "rank_ic")
    }
    turnover_member_days = attributes.turnover_band.value_counts()
    lines = [
        "# 换手率 5%–15% PIT 股票池审计",
        "",
        "## 结论",
        "",
        "本审计确认：60日 T-1 均值和日更机制本身较稳定，但 `[5%,15%]` 只约束了活跃度，**没有形成完全同质的交易行为池，也尚未证明是最优区间**。池内市值、成交额和波动仍有显著横截面跨度。冻结模型在 `10%–12.5%` 档表现出跨月、跨 horizon 较一致的相对优势，可作为下一轮预注册候选；它不是新测试结论，也不能事后改写当前实验。",
        "",
        "## 1. 合同与范围",
        "",
        "- 沪深主板，严格 T-1 完成日；60个官方交易日换手率算术平均；至少50个有效观测；日更、双边包含 `[5%,15%]`。",
        f"- 审计 `{membership_summary['dates']}` 个交易日、`{len(attributes):,}` 个成员日、并集 `{membership_summary['union_instruments']:,}` 只股票。",
        "- 模型子组评测固定使用 Origin-1 step 2250 预测，覆盖一月、二月、三月；没有训练或重新选择 checkpoint。",
        "- 现有 OHLCV 只能审计成交额、量比/额比等资金参与代理，不能识别主动买卖、机构/游资身份或真实订单流。",
        "",
        "## 2. 成员稳定性",
        "",
        "| 指标 | 结果 |",
        "|:--|--:|",
        f"| 每日成员数均值 / 最小 / 最大 | {count['mean']:.1f} / {count['min']:.0f} / {count['max']:.0f} |",
        f"| 1日 Jaccard 均值 | {membership_summary['jaccard_1']['mean']:.3%} |",
        f"| 5日 Jaccard 均值 | {membership_summary['jaccard_5']['mean']:.3%} |",
        f"| 20日 Jaccard 均值 | {membership_summary['jaccard_20']['mean']:.3%} |",
        f"| 单日 churn 均值 | {churn['mean']:.3%} |",
        f"| 连续在池时长中位数 / P75 | {episode['median']:.0f} / {episode['p75']:.0f} 个交易日 |",
        f"| 仅持续1日的 episode 占比 | {membership_summary['episode_one_session_share']:.3%} |",
        f"| 成员日距边界≤0.5个百分点 | {distribution_summary['turnover_boundary_share']['within_0p5']:.3%} |",
        "",
        "## 3. 池内分布与同质性",
        "",
        "以下比率先按日计算，再报告其中位数。`P90/P10` 越大，池内跨度越大。",
        "",
        "| 变量 | 每日中位数的跨日范围 | 日内 P90/P10 中位数 | 有效覆盖 |",
        "|:--|--:|--:|--:|",
        f"| 60日均换手率(%) | {turnover['daily_median']['min']:.3f}–{turnover['daily_median']['max']:.3f} | {turnover['daily_p90_p10_ratio']['median']:.2f}× | {turnover['coverage']:.2%} |",
        f"| 总市值(亿元) | {cap['daily_median']['min']:.2f}–{cap['daily_median']['max']:.2f} | {cap['daily_p90_p10_ratio']['median']:.2f}× | {cap['coverage']:.2%} |",
        f"| T-1 20日波动 | {vol['daily_median']['min']:.5f}–{vol['daily_median']['max']:.5f} | {vol['daily_p90_p10_ratio']['median']:.2f}× | {vol['coverage']:.2%} |",
        f"| 当日成交额(元) | {amount['daily_median']['min']:.0f}–{amount['daily_median']['max']:.0f} | {amount['daily_p90_p10_ratio']['median']:.2f}× | {amount['coverage']:.2%} |",
        "",
        "每日横截面 Spearman 中位数：",
        "",
        f"- 换手率 vs log市值：`{correlations['turnover_vs_market_cap_log_spearman']['median']:+.4f}`；",
        f"- 换手率 vs 日成交额：`{correlations['turnover_vs_daily_amount_cny_spearman']['median']:+.4f}`；",
        f"- 换手率 vs T-1波动：`{correlations['turnover_vs_daily_vol_20_spearman']['median']:+.4f}`；",
        f"- 换手率 vs 当日振幅：`{correlations['turnover_vs_daily_high_low_range_spearman']['median']:+.4f}`。",
        "",
        "## 4. 市值与行业集中",
        "",
        "| 指标 | 日度中位数 |",
        "|:--|--:|",
        f"| 市值前10%占总市值 | {concentration_summary['cap_top_10pct_share']['median']:.2%} |",
        f"| 市值前20%占总市值 | {concentration_summary['cap_top_20pct_share']['median']:.2%} |",
        f"| 市值有效股票数 `1/HHI` | {concentration_summary['cap_effective_names']['median']:.1f} |",
        f"| 行业数量 | {concentration_summary['industry_count']['median']:.0f} |",
        f"| 行业有效数量 `1/HHI` | {concentration_summary['industry_effective_count']['median']:.1f} |",
        f"| 最大行业占比 | {concentration_summary['industry_top1_share']['median']:.2%} |",
        f"| 前五行业占比 | {concentration_summary['industry_top5_share']['median']:.2%} |",
        f"| 未知行业占比 | {concentration_summary['unknown_industry_share']['median']:.2%} |",
        "",
        "成员日最多的行业代码：",
        "",
    ]
    for item in concentration_summary["top_industries_by_member_days"][:10]:
        lines.append(
            f"- `{item['industry_code']}`：{int(item['member_days']):,} 成员日（{item['member_day_share']:.2%}）。"
        )
    lines += [
        "",
        "## 5. 冻结模型按子组表现",
        "",
        "下表展示最有代表性的 240m；完整 5/15/30/60/120/240/480m 在机器 CSV 中。",
        "",
        "| 月份 | 分组 | 子组 | Rows | RMSE skill | ACC excess | BAcc | AUC | Rank IC |",
        "|:--|:--|:--|--:|--:|--:|--:|--:|--:|",
    ]
    selected = performance.loc[performance.horizon.eq(240)].copy()
    for row in selected.itertuples(index=False):
        lines.append(
            f"| {row.period} | {row.grouping} | {row.group} | {row.rows:,} | "
            f"{row.zero_rmse_skill:+.3%} | {row.accuracy_excess_vs_majority:+.3%} | "
            f"{row.balanced_accuracy:.3%} | {row.auc:.3%} | {row.rank_ic:+.5f} |"
        )
    lines += [
        "",
        "跨全部 3 个月 × 7 horizons 的 21 个比较单元汇总：",
        "",
        "| 换手率档 | 成员日 | 平均 RMSE skill | 平均 BAcc | 平均 AUC | 平均 Rank IC | RMSE/BAcc/AUC/RankIC 最优次数 |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]
    for band in TURNOVER_LABELS:
        mean = turnover_means.loc[band]
        wins = "/".join(
            str(int(turnover_wins[metric].get(band, 0)))
            for metric in ("zero_rmse_skill", "balanced_accuracy", "auc", "rank_ic")
        )
        lines.append(
            f"| {band} | {int(turnover_member_days.get(band, 0)):,} | "
            f"{mean.zero_rmse_skill:+.3%} | {mean.balanced_accuracy:.3%} | "
            f"{mean.auc:.3%} | {mean.rank_ic:+.5f} | {wins} |"
        )
    lines += [
        "",
        "`10%–12.5%` 档在 AUC 上赢得 15/21 个单元、BAcc 和 Rank IC 各赢得 12/21，证据强于市值三分组；但它只有 30,907 个成员日（约占当前池 14.45%），且一月 240m RMSE skill 仍为负，因此只能升级为待验证假设。",
        "",
        "## 6. 参数判断与建议",
        "",
        "1. **60日窗口、至少50个观测、T-1 和日更机制可以保留。** 1日 Jaccard 为 97.67%、连续在池中位数49日，当前没有证据说明日更导致不可接受的抖动。",
        "2. **`[5%,15%]` 是合理的宽研究池，但不是已验证的最优训练池。** 低档 `5%–7.5%` 占成员日过半且冻结模型整体最弱；上界之外没有同口径对照，因此本审计不能判断15%上限是否最佳。",
        "3. **下一轮只预注册一个池参数候选：`[10%,12.5%]` 对当前 `[5%,15%]`。** 使用新的时间块验证，禁止继续搜索更多阈值；若担心样本/横截面过窄，可把 `[10%,15%]` 作为事先固定的容量备选，但二者不能同时事后择优。",
        "4. **市值不应立即拆成三个模型。** 市值分组的最优次数并不稳定；保留 log市值为条件输入，并继续报告市值、行业、成交额和波动暴露即可。",
        "5. **行业集中不是首要问题。** 日度最大行业约7.44%、行业有效数约50.6；相反，市值前10%占池内总市值约49.33%，训练和采样时要防止市值权重隐性支配。",
        "6. **资金结构尚未真正审计。** OHLCV 的成交额、量比/额比只是代理；若要判断机构/游资、主动买卖和订单流是否相近，需要逐笔或 Level-2 数据。",
        "7. **池优化不能替代信息问题。** 即使较优档的 AUC/Rank IC 有改善，绝对收益 RMSE skill 仍弱且跨月变化，不能据此恢复扩大模型或正式训练。",
        "",
        "## 7. 边界",
        "",
        "- 本审计没有全主板未入池股票的同口径日级属性，因此只能描述池内异质性，不能因果证明相对全主板降低了多少异质性。",
        "- 本次子组比较使用一至三月 Development 证据生成候选；不得再把这些月份当作候选区间的独立确认集。",
        "- 未读取2026-04-01及以后数据；未训练、调参、选择checkpoint、refit、策略、回测、交易或远端推送。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    if OUTPUT.exists():
        raise PitPoolAuditError(f"audit output already exists: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    membership_path = MEMBERSHIP_ROOT / "membership.parquet"
    signal_grid_path = MEMBERSHIP_ROOT / "signal_grid.parquet"
    manifest_path = MEMBERSHIP_ROOT / "_c3_membership_manifest.json"
    catalog_path = PROVIDER_ROOT / "_courage_strict_v1_qlib_catalog.json"
    membership_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        membership_manifest.get("decision") != "PASS_C3_A_MEMBERSHIP_AND_SIGNAL_GRID"
        or membership_manifest.get("membership_contract", {}).get("scope")
        != "SSE_SZSE_mainboard_only"
        or membership_manifest.get("membership_contract", {}).get(
            "arithmetic_mean_inclusive_band_percent"
        )
        != [5.0, 15.0]
    ):
        raise PitPoolAuditError("membership contract drift")
    membership = pd.read_parquet(membership_path)
    signal_grid = pd.read_parquet(signal_grid_path)
    if (
        len(membership) != 213_958
        or membership.signal_date.max() >= pd.Timestamp("2026-04-01")
        or not membership.strict_T_minus_1.all()
        or not membership.turnover_mean_60_percent.between(
            5.0, 15.0, inclusive="both"
        ).all()
    ):
        raise PitPoolAuditError("membership population drift")
    provider = _Provider(PROVIDER_ROOT)
    stability_daily, stability_summary = membership_stability(membership)
    attributes = enrich_daily_attributes(membership, signal_grid, provider)
    distribution_daily, distribution_monthly, distribution_summary = distribution_audit(
        attributes
    )
    concentration_daily, industries, concentration_summary = concentration_audit(
        attributes
    )
    performance, performance_summary = subgroup_performance(attributes, provider)

    stability_daily.to_csv(OUTPUT / "membership_stability_daily.csv", index=False)
    attributes.to_parquet(
        OUTPUT / "member_day_attributes.parquet", index=False, compression="zstd"
    )
    distribution_daily.to_csv(OUTPUT / "distribution_daily.csv", index=False)
    distribution_monthly.to_csv(OUTPUT / "distribution_monthly.csv", index=False)
    concentration_daily.to_csv(OUTPUT / "concentration_daily.csv", index=False)
    industries.to_csv(OUTPUT / "industry_member_day_summary.csv", index=False)
    performance.to_csv(OUTPUT / "frozen_model_subgroup_metrics.csv", index=False)
    summary = {
        "schema_version": "courage_strict_turnover_pit_pool_audit_v1",
        "decision": "COMPLETE_PIT_POOL_HETEROGENEITY_AUDIT_NO_POOL_CHANGE",
        "membership_contract": membership_manifest["membership_contract"],
        "audit_period": [str(membership.signal_date.min().date()), "2026-04-01"],
        "membership_summary": stability_summary,
        "distribution_summary": distribution_summary,
        "concentration_summary": concentration_summary,
        "performance_summary": performance_summary,
        "limitations": {
            "all_mainboard_nonmember_comparator_available": False,
            "true_fund_flow_or_participant_identity_available": False,
            "ohlcv_participation_proxies_only": True,
        },
        "source_sha256": {
            "membership": _sha256(membership_path),
            "signal_grid": _sha256(signal_grid_path),
            "membership_manifest": _sha256(manifest_path),
            "provider_catalog": _sha256(catalog_path),
            "jan_predictions": _sha256(
                CONTINUOUS_ROOT
                / "valid_evaluation/valid_predictions_and_targets.parquet"
            ),
            "feb_predictions": _sha256(
                CONTINUOUS_ROOT
                / "frozen_temporal_transfer/origin_2026_02/predictions_and_targets.parquet"
            ),
            "mar_predictions": _sha256(
                CONTINUOUS_ROOT
                / "frozen_temporal_transfer/origin_2026_03/predictions_and_targets.parquet"
            ),
        },
        "boundaries": {
            "april_or_later_read": False,
            "training_executed": False,
            "checkpoint_selection_executed": False,
            "refit_executed": False,
            "strategy_or_backtest_executed": False,
            "trading_executed": False,
            "remote_push_executed": False,
        },
    }
    _atomic_json(OUTPUT / "audit_summary.json", summary)
    report = _render(
        membership_summary=stability_summary,
        distribution_summary=distribution_summary,
        concentration_summary=concentration_summary,
        performance=performance,
        attributes=attributes,
    )
    (OUTPUT / "PIT_POOL_AUDIT_REPORT.md").write_text(report, encoding="utf-8")
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(report, encoding="utf-8")
    files = []
    for path in sorted(OUTPUT.iterdir()):
        if path.name == "_manifest.json" or not path.is_file():
            continue
        files.append(
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    manifest = {
        "schema_version": "courage_strict_turnover_pit_pool_audit_manifest_v1",
        "decision": summary["decision"],
        "files": files,
        "report_copy": str(DOC.relative_to(ROOT)),
        "report_copy_sha256": _sha256(DOC),
        "script_sha256": _sha256(Path(__file__)),
        "boundaries": summary["boundaries"],
    }
    _atomic_json(OUTPUT / "_manifest.json", manifest)


if __name__ == "__main__":
    main()
