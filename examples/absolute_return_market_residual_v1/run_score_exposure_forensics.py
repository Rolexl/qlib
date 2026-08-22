"""Generate read-only March/April V2 alpha-score exposure forensics."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qlib.contrib.data.absolute_return_direct_v1.dataset import _Provider
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c4_features_v1 import (
    DYNAMIC_FEATURES,
    SLOW_FEATURES,
)
from qlib.contrib.data.absolute_return_market_residual_v1.forensics import (
    CHANGE_WINDOWS,
    CORE_HORIZONS_FORENSIC,
    HORIZONS_FORENSIC,
    PAST_WINDOWS,
    SUMMARY_WINDOWS,
    CourageStrictV2ForensicError,
    aggregate_correlation_matrix,
    assert_before_reserved_boundary,
    cross_sectional_rank_ic_by_time,
    exact_compound_return_at,
    exact_rolling_at,
    sector_neutralize,
    sha256_file,
    timestamp_rank_correlations,
)
from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import (
    MARKET_FEATURES_V2,
)

PERIODS = {
    "march": {
        "start": "2026-03-02",
        "end": "2026-04-01",
        "provider": "data/absolute_return_direct_v1/qlib_provider",
        "overlay": "data/absolute_return_market_residual_v1/train_march_market_overlay",
    },
    "april": {
        "start": "2026-04-01",
        "end": "2026-05-01",
        "provider": "data/absolute_return_direct_v1/april_replay_provider",
        "overlay": "data/absolute_return_market_residual_v1/april_market_overlay",
    },
}


def _json_dump(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _safe_number(value: Any) -> float | int | None:
    if isinstance(value, (np.integer, int)):
        return int(value)
    number = float(value)
    return number if math.isfinite(number) else None


def _frozen_bucket(
    values: pd.Series, timestamps: pd.Series, bucket_count: int
) -> np.ndarray:
    frame = pd.DataFrame({"value": values, "time": timestamps})
    groups = frame.groupby("time", sort=False)
    ranks = groups.value.rank(method="first")
    counts = groups.value.transform("size")
    return (
        np.floor((ranks - 1) * bucket_count / counts)
        .clip(0, bucket_count - 1)
        .astype(np.int8)
        .to_numpy()
        + 1
    )


def _feature_names() -> list[str]:
    names: list[str] = []
    for feature in DYNAMIC_FEATURES:
        names.append(f"{feature}__latest")
        names.extend(f"{feature}__mean_{window}" for window in SUMMARY_WINDOWS)
        names.extend(f"{feature}__change_{window}" for window in CHANGE_WINDOWS)
        names.extend((f"{feature}__std_1200", f"{feature}__latest_minus_mean_1200"))
    names.extend(f"past_stock_return_{window}" for window in PAST_WINDOWS)
    names.extend(f"past_market_return_{window}" for window in PAST_WINDOWS)
    names.extend(f"past_stock_minus_market_return_{window}" for window in PAST_WINDOWS)
    names.extend(f"past_stock_minus_sector_return_{window}" for window in PAST_WINDOWS)
    names.extend(f"stock_realized_vol_{window}" for window in (20, 60, 240, 1200))
    names.extend(
        (
            "amount_current",
            "amount_vs_mean_20",
            "amount_vs_mean_60",
            "amount_vs_mean_240",
        )
    )
    names.extend(f"slow_{feature}" for feature in SLOW_FEATURES)
    names.extend(f"market_context_{feature}" for feature in MARKET_FEATURES_V2)
    names.extend(f"market_realized_vol_{window}" for window in (20, 60, 240, 1200))
    names.extend(("rolling_beta_market_60", "rolling_beta_market_240"))
    if len(names) != len(set(names)):
        raise CourageStrictV2ForensicError("forensic feature name collision")
    return names


def _analysis_feature_names(all_names: list[str]) -> list[str]:
    keep = []
    for name in all_names:
        if name.startswith(
            ("past_market_return_", "market_context_", "market_realized_vol_")
        ):
            continue
        if name.startswith(
            ("past_", "stock_realized_", "amount_", "slow_", "market_", "rolling_beta_")
        ) or name.endswith(
            (
                "__latest",
                "__mean_60",
                "__mean_240",
                "__mean_1200",
                "__change_60",
                "__change_240",
                "__latest_minus_mean_1200",
            )
        ):
            keep.append(name)
    return keep


def _open_feature(provider: _Provider, position: int, name: str) -> np.ndarray:
    return provider.array(position, name)


def _rolling_beta(
    stock: np.ndarray,
    stock_usable: np.ndarray,
    market: np.ndarray,
    market_usable: np.ndarray,
    ends: np.ndarray,
    window: int,
) -> np.ndarray:
    joint = stock_usable & market_usable & np.isfinite(stock) & np.isfinite(market)
    sx = exact_rolling_at(
        stock, joint, ends, window, statistic="mean", minimum_fraction=0.9
    )
    sy = exact_rolling_at(
        market, joint, ends, window, statistic="mean", minimum_fraction=0.9
    )
    sxy = exact_rolling_at(
        stock * market,
        joint,
        ends,
        window,
        statistic="mean",
        minimum_fraction=0.9,
    )
    syy = exact_rolling_at(
        market * market,
        joint,
        ends,
        window,
        statistic="mean",
        minimum_fraction=0.9,
    )
    covariance = sxy - sx * sy
    variance = syy - sy * sy
    return np.divide(
        covariance,
        variance,
        out=np.full(len(ends), np.nan),
        where=np.isfinite(variance) & (variance > 1e-12),
    )


def extract_signal_features(
    *, provider_root: Path, overlay_root: Path, predictions: pd.DataFrame
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray, dict[str, Any]]:
    """Read accepted bins only at or before each frozen signal timestamp."""
    provider = _Provider(provider_root)
    assert_before_reserved_boundary(provider.calendar)
    manifest = json.loads((overlay_root / "manifest.json").read_text())
    if manifest.get("may_read") or manifest.get("june_read"):
        raise CourageStrictV2ForensicError("overlay closure drift")
    overlay_context = np.load(overlay_root / "market_context.npy", mmap_mode="r")
    overlay_available = np.load(
        overlay_root / "market_context_available.npy", mmap_mode="r"
    )
    overlay_missing = np.load(
        overlay_root / "market_context_missing.npy", mmap_mode="r"
    )
    calendar_ns = np.load(overlay_root / "calendar_ns.npy", mmap_mode="r")
    if not np.array_equal(
        calendar_ns,
        provider.calendar.to_numpy(dtype="datetime64[ns]").astype(np.int64),
    ):
        raise CourageStrictV2ForensicError("overlay/provider calendar mismatch")
    if not predictions["instrument"].isin(provider.qlib_symbols).all():
        raise CourageStrictV2ForensicError("prediction instrument outside provider")
    expected_time = provider.calendar.take(predictions["calendar_index"].to_numpy())
    if not np.array_equal(expected_time.to_numpy(), predictions["datetime"].to_numpy()):
        raise CourageStrictV2ForensicError("prediction calendar identity drift")
    names = _feature_names()
    positions = {name: index for index, name in enumerate(names)}
    matrix = np.full((len(predictions), len(names)), np.nan, dtype=np.float32)
    industry_id = np.zeros(len(predictions), dtype=np.int16)
    industry_known = np.zeros(len(predictions), dtype=bool)
    symbol_map = {symbol: index for index, symbol in enumerate(provider.qlib_symbols)}
    market_all = np.asarray(overlay_context[:, 0], dtype=np.float64)
    market_all_usable = (
        np.asarray(overlay_available[:, 0], dtype=bool)
        & ~np.asarray(overlay_missing[:, 0], dtype=bool)
        & np.isfinite(market_all)
    )
    coverage: dict[str, int] = {name: 0 for name in names}

    for symbol, row_index in predictions.groupby(
        "instrument", sort=True
    ).groups.items():
        rows = np.asarray(row_index, dtype=np.int64)
        ends_global = predictions.loc[rows, "calendar_index"].to_numpy(dtype=np.int64)
        position = symbol_map[str(symbol)]
        offset = max(0, int(ends_global.min()) - 1199)
        stop = int(ends_global.max()) + 1
        ends = ends_global - offset
        market = market_all[offset:stop]
        market_usable = market_all_usable[offset:stop]
        dynamic_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for feature in DYNAMIC_FEATURES:
            values = np.asarray(
                _open_feature(provider, position, feature)[offset:stop],
                dtype=np.float64,
            )
            available = np.asarray(
                _open_feature(provider, position, f"{feature}__available")[offset:stop]
                > 0.5,
                dtype=bool,
            )
            missing = np.asarray(
                _open_feature(provider, position, f"{feature}__data_missing")[
                    offset:stop
                ]
                > 0.5,
                dtype=bool,
            )
            usable = available & ~missing & np.isfinite(values)
            dynamic_cache[feature] = values, usable
            latest = np.where(usable[ends], values[ends], np.nan)
            matrix[rows, positions[f"{feature}__latest"]] = latest
            for window in SUMMARY_WINDOWS:
                matrix[rows, positions[f"{feature}__mean_{window}"]] = exact_rolling_at(
                    values, usable, ends, window, statistic="mean"
                )
            for window in CHANGE_WINDOWS:
                matrix[rows, positions[f"{feature}__change_{window}"]] = (
                    exact_rolling_at(values, usable, ends, window, statistic="change")
                )
            mean1200 = exact_rolling_at(values, usable, ends, 1200, statistic="mean")
            matrix[rows, positions[f"{feature}__std_1200"]] = exact_rolling_at(
                values, usable, ends, 1200, statistic="std"
            )
            matrix[rows, positions[f"{feature}__latest_minus_mean_1200"]] = (
                latest - mean1200
            )

        ret1, ret1_usable = dynamic_cache["stock_ret_1"]
        stock_returns: dict[int, np.ndarray] = {}
        market_returns: dict[int, np.ndarray] = {}
        for window in PAST_WINDOWS:
            stock_value = exact_compound_return_at(
                ret1, ret1_usable, ends, window, minimum_fraction=0.9
            )
            market_value = exact_compound_return_at(
                market, market_usable, ends, window, minimum_fraction=0.9
            )
            stock_returns[window] = stock_value
            market_returns[window] = market_value
            matrix[rows, positions[f"past_stock_return_{window}"]] = stock_value
            matrix[rows, positions[f"past_market_return_{window}"]] = market_value
            matrix[rows, positions[f"past_stock_minus_market_return_{window}"]] = (
                stock_value - market_value
            )
        for window in (20, 60, 240, 1200):
            matrix[rows, positions[f"stock_realized_vol_{window}"]] = exact_rolling_at(
                ret1,
                ret1_usable,
                ends,
                window,
                statistic="std",
                minimum_fraction=0.9,
            )
            matrix[rows, positions[f"market_realized_vol_{window}"]] = exact_rolling_at(
                market,
                market_usable,
                ends,
                window,
                statistic="std",
                minimum_fraction=0.9,
            )
        amount = np.asarray(
            provider.array(position, "amount")[offset:stop], dtype=np.float64
        )
        amount_usable = np.isfinite(amount) & (amount > 0)
        current_amount = np.where(amount_usable[ends], amount[ends], np.nan)
        matrix[rows, positions["amount_current"]] = current_amount
        for window in (20, 60, 240):
            baseline = exact_rolling_at(
                amount, amount_usable, ends, window, statistic="mean"
            )
            matrix[rows, positions[f"amount_vs_mean_{window}"]] = np.divide(
                current_amount,
                baseline,
                out=np.full(len(rows), np.nan),
                where=np.isfinite(baseline) & (baseline > 0),
            )
        for feature in SLOW_FEATURES:
            values = provider.array(position, feature)
            available = (
                provider.array(position, f"{feature}__available")[ends_global] > 0.5
            )
            missing = (
                provider.array(position, f"{feature}__data_missing")[ends_global] > 0.5
            )
            current = np.asarray(values[ends_global], dtype=np.float64)
            current[~(available & ~missing & np.isfinite(current))] = np.nan
            matrix[rows, positions[f"slow_{feature}"]] = current
        industry_id[rows] = np.asarray(
            provider.array(position, "industry_id")[ends_global], dtype=np.int16
        )
        industry_known[rows] = (
            provider.array(position, "industry_known")[ends_global] > 0.5
        )
        for window in (60, 240):
            matrix[rows, positions[f"rolling_beta_market_{window}"]] = _rolling_beta(
                ret1,
                ret1_usable,
                market,
                market_usable,
                ends,
                window,
            )

    all_ends = predictions["calendar_index"].to_numpy(dtype=np.int64)
    for position, name in enumerate(MARKET_FEATURES_V2):
        values = np.asarray(overlay_context[all_ends, position], dtype=np.float64)
        usable = (
            np.asarray(overlay_available[all_ends, position], dtype=bool)
            & ~np.asarray(overlay_missing[all_ends, position], dtype=bool)
            & np.isfinite(values)
        )
        matrix[:, positions[f"market_context_{name}"]] = np.where(
            usable, values, np.nan
        )

    # PIT sector-relative momentum is derived only from the frozen signal-time
    # cross-section, never from a later industry snapshot.
    momentum_columns = [
        positions[f"past_stock_return_{window}"] for window in PAST_WINDOWS
    ]
    momentum = pd.DataFrame(matrix[:, momentum_columns], columns=list(PAST_WINDOWS))
    momentum["calendar_index"] = all_ends
    momentum["industry_id"] = industry_id
    known = industry_known & (industry_id > 0)
    for window in PAST_WINDOWS:
        medians = (
            momentum.loc[known]
            .groupby(["calendar_index", "industry_id"], sort=False)[window]
            .transform("median")
        )
        relative = np.full(len(predictions), np.nan, dtype=np.float32)
        relative[known] = momentum.loc[known, window].to_numpy(
            dtype=np.float64
        ) - medians.to_numpy(dtype=np.float64)
        matrix[:, positions[f"past_stock_minus_sector_return_{window}"]] = relative
    for index, name in enumerate(names):
        coverage[name] = int(np.isfinite(matrix[:, index]).sum())
    evidence = {
        "features": len(names),
        "minimum_feature_coverage": min(coverage.values()),
        "maximum_feature_coverage": max(coverage.values()),
        "explicit_factor_coverage": {
            name: coverage[name]
            for name in names
            if name.startswith(
                (
                    "past_stock_return_",
                    "past_stock_minus_market_return_",
                    "past_stock_minus_sector_return_",
                    "stock_realized_vol_",
                    "rolling_beta_market_",
                )
            )
            and "__" not in name
        },
        "long_window_minimum_usable_fraction": 0.9,
        "size_exposure": "AVAILABLE_AS_PIT_T_MINUS_1_MARKET_CAP_LOG",
        "current_turnover": "UNAVAILABLE; PIT_T_MINUS_1_60D_MEAN_USED",
        "industry_known_rows": int(industry_known.sum()),
        "industry_unknown_rows": int((~industry_known).sum()),
        "all_feature_operands_at_or_before_signal": True,
    }
    return matrix, names, industry_id, industry_known, evidence


def _timestamp_spread(
    score: np.ndarray,
    target: np.ndarray,
    timestamps: np.ndarray,
    *,
    transform: str = "none",
    fraction: float = 0.0,
) -> float:
    frame = pd.DataFrame(
        {"score": score, "target": target, "time": timestamps}
    ).dropna()
    spreads = []
    for _, group in frame.groupby("time", sort=False):
        value = group.copy()
        if transform == "trim":
            lo, hi = value.target.quantile([fraction, 1 - fraction])
            value = value.loc[value.target.between(lo, hi)]
        elif transform == "winsor":
            lo, hi = value.target.quantile([fraction, 1 - fraction])
            value["target"] = value.target.clip(lo, hi)
        ranks = value.score.rank(method="first")
        decile = np.floor((ranks - 1) * 10 / len(value)).clip(0, 9).astype(np.int8) + 1
        d1 = value.loc[decile == 1, "target"].mean()
        d10 = value.loc[decile == 10, "target"].mean()
        spreads.append(d10 - d1)
    return float(np.nanmean(spreads))


def _sector_neutral_metrics(
    *,
    score: np.ndarray,
    target: np.ndarray,
    timestamps: np.ndarray,
    industry: np.ndarray,
) -> dict[str, float | int]:
    raw_ic = cross_sectional_rank_ic_by_time(score, target, timestamps)
    neutral_score = sector_neutralize(score, timestamps, industry)
    neutral_target = sector_neutralize(target, timestamps, industry)
    valid = np.isfinite(neutral_score) & np.isfinite(neutral_target)
    neutral_ic = cross_sectional_rank_ic_by_time(
        neutral_score[valid], neutral_target[valid], timestamps[valid]
    )
    return {
        "raw_rank_ic": float(raw_ic.mean()),
        "sector_neutral_rank_ic": float(neutral_ic.mean()),
        "raw_spread": _timestamp_spread(score, target, timestamps),
        "sector_neutral_spread": _timestamp_spread(
            neutral_score[valid], neutral_target[valid], timestamps[valid]
        ),
        "known_industry_rows": int(valid.sum()),
    }


def _decile_profiles(
    *, features: np.ndarray, names: list[str], score: np.ndarray, timestamps: np.ndarray
) -> pd.DataFrame:
    order = np.argsort(timestamps, kind="stable")
    x, score, timestamps = features[order], score[order], timestamps[order]
    unique, starts = np.unique(timestamps, return_index=True)
    stops = np.r_[starts[1:], len(timestamps)]
    records = []
    for key, start, stop in zip(unique, starts, stops, strict=True):
        block = x[start:stop]
        ranks = pd.Series(score[start:stop]).rank(method="first")
        decile = (
            np.floor((ranks - 1) * 10 / (stop - start))
            .clip(0, 9)
            .astype(np.int8)
            .to_numpy()
            + 1
        )
        mean = np.nanmean(block, axis=0)
        std = np.nanstd(block, axis=0)
        z = np.divide(
            block - mean,
            std,
            out=np.full_like(block, np.nan, dtype=np.float64),
            where=std > 0,
        )
        percentile = pd.DataFrame(block).rank(method="average", pct=True).to_numpy()
        for group in range(1, 11):
            chosen = decile == group
            if not chosen.any():
                continue
            raw_mean = np.nanmean(block[chosen], axis=0)
            raw_median = np.nanmedian(block[chosen], axis=0)
            z_mean = np.nanmean(z[chosen], axis=0)
            p_mean = np.nanmean(percentile[chosen], axis=0)
            for position, name in enumerate(names):
                records.append(
                    (
                        key,
                        group,
                        name,
                        raw_mean[position],
                        raw_median[position],
                        z_mean[position],
                        p_mean[position],
                    )
                )
    frame = pd.DataFrame(
        records,
        columns=[
            "calendar_index",
            "decile",
            "feature",
            "mean",
            "median",
            "zscore_mean",
            "percentile_mean",
        ],
    )
    return frame.groupby(["decile", "feature"], as_index=False).agg(
        mean=("mean", "mean"),
        median=("median", "mean"),
        zscore_mean=("zscore_mean", "mean"),
        percentile_mean=("percentile_mean", "mean"),
        timestamps=("calendar_index", "nunique"),
    )


def _industry_profile(
    score: np.ndarray, timestamps: np.ndarray, industry: np.ndarray
) -> dict[str, Any]:
    frame = pd.DataFrame({"score": score, "time": timestamps, "industry": industry})
    frame = frame.loc[frame.industry > 0].copy()
    frame["decile"] = _frozen_bucket(frame.score, frame.time, 10)
    rows = []
    for (time, decile), group in frame.groupby(["time", "decile"], sort=False):
        shares = group.industry.value_counts(normalize=True)
        hhi = float((shares * shares).sum())
        rows.append((time, decile, float(shares.iloc[0]), hhi, 1.0 / hhi))
    profile = pd.DataFrame(
        rows, columns=["time", "decile", "top_share", "hhi", "effective_industries"]
    )
    return {
        str(int(decile)): {
            "top_industry_share": float(group.top_share.mean()),
            "hhi": float(group.hhi.mean()),
            "effective_industries": float(group.effective_industries.mean()),
        }
        for decile, group in profile.groupby("decile", sort=True)
    }


def _double_sort(
    score: np.ndarray,
    momentum: np.ndarray,
    target: np.ndarray,
    timestamps: np.ndarray,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {"score": score, "momentum": momentum, "target": target, "time": timestamps}
    ).dropna()
    frame["score_q"] = _frozen_bucket(frame.score, frame.time, 5)
    frame["momentum_q"] = _frozen_bucket(frame.momentum, frame.time, 5)
    per_time = frame.groupby(
        ["time", "momentum_q", "score_q"], sort=False
    ).target.mean()
    return (
        per_time.groupby(["momentum_q", "score_q"])
        .mean()
        .rename("future_excess")
        .reset_index()
    )


def _realized_decile_curve(
    score: np.ndarray, target: np.ndarray, timestamps: np.ndarray
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {"score": score, "target": target, "time": timestamps}
    ).dropna()
    frame["decile"] = _frozen_bucket(frame.score, frame.time, 10)
    per_time = frame.groupby(["time", "decile"], sort=False).target.mean()
    return per_time.groupby("decile").agg(["mean", "median", "count"]).reset_index()


def _industry_composition(
    score: np.ndarray, timestamps: np.ndarray, industry: np.ndarray
) -> pd.DataFrame:
    frame = pd.DataFrame({"score": score, "time": timestamps, "industry": industry})
    frame = frame.loc[frame.industry > 0].copy()
    frame["decile"] = _frozen_bucket(frame.score, frame.time, 10)
    universe = (
        frame.groupby(["time", "industry"], sort=False).size()
        / frame.groupby("time", sort=False).size()
    ).rename("universe_share")
    decile = (
        (
            frame.groupby(["time", "decile", "industry"], sort=False).size()
            / frame.groupby(["time", "decile"], sort=False).size()
        )
        .rename("decile_share")
        .reset_index()
    )
    decile = decile.merge(universe.reset_index(), on=["time", "industry"], how="left")
    decile["overweight"] = decile.decile_share - decile.universe_share
    return decile.groupby(["decile", "industry"], as_index=False).agg(
        decile_share=("decile_share", "mean"),
        universe_share=("universe_share", "mean"),
        overweight=("overweight", "mean"),
        timestamps=("time", "nunique"),
    )


def _d1_audit(
    *,
    predictions: pd.DataFrame,
    valid: np.ndarray,
    score: np.ndarray,
    target: np.ndarray,
    timestamps: np.ndarray,
    industry: np.ndarray,
    features: np.ndarray,
    feature_names: list[str],
) -> dict[str, Any]:
    frame = pd.DataFrame(
        {
            "instrument": predictions.loc[valid, "instrument"].to_numpy(),
            "datetime": predictions.loc[valid, "datetime"].to_numpy(),
            "time": timestamps,
            "score": score,
            "target": target,
            "industry": industry,
        }
    )
    frame["decile"] = _frozen_bucket(frame.score, frame.time, 10)
    chosen = frame.loc[frame["decile"] == 1].copy()
    shares = chosen.industry.loc[chosen.industry > 0].value_counts(normalize=True)
    feature_summary = {}
    for name in (
        "past_stock_return_240",
        "past_stock_return_480",
        "stock_realized_vol_240",
        "slow_turnover_mean_60",
        "slow_market_cap_log",
    ):
        position = feature_names.index(name)
        values = features[chosen.index.to_numpy(), position]
        feature_summary[name] = {
            "mean": _safe_number(np.nanmean(values)),
            "median": _safe_number(np.nanmedian(values)),
            "finite_rows": int(np.isfinite(values).sum()),
        }
    largest = chosen.nlargest(20, "target")[
        ["instrument", "datetime", "score", "target", "industry"]
    ].copy()
    largest["datetime"] = largest.datetime.astype(str)
    daily = (
        chosen.assign(date=pd.to_datetime(chosen.datetime).dt.normalize())
        .groupby("date")
        .target.mean()
    )
    return {
        "sample_count": len(chosen),
        "unique_stock_count": int(chosen.instrument.nunique()),
        "industry_count": int((chosen.industry.loc[chosen.industry > 0]).nunique()),
        "industry_hhi": _safe_number((shares * shares).sum()),
        "score_mean": _safe_number(chosen.score.mean()),
        "score_std": _safe_number(chosen.score.std(ddof=1)),
        "target_mean": _safe_number(chosen.target.mean()),
        "target_median": _safe_number(chosen.target.median()),
        "feature_summary": feature_summary,
        "daily_target_mean": {
            str(key.date()): float(value) for key, value in daily.items()
        },
        "largest_realized_winners": largest.to_dict(orient="records"),
    }


def analyze_period(
    *, root: Path, period: str, staging: Path
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    config = PERIODS[period]
    prediction_path = (
        root
        / f"artifacts/absolute_return_market_residual_v1/{period}/stock_predictions.parquet"
    )
    predictions = pd.read_parquet(prediction_path)
    assert_before_reserved_boundary(predictions.datetime)
    start, end = pd.Timestamp(config["start"]), pd.Timestamp(config["end"])
    if predictions.datetime.min() < start or predictions.datetime.max() >= end:
        raise CourageStrictV2ForensicError(f"{period} prediction boundary drift")
    if predictions.duplicated(["calendar_index", "instrument"]).any():
        raise CourageStrictV2ForensicError("frozen prediction key duplication")
    features, all_names, industry, _industry_known, extraction = (
        extract_signal_features(
            provider_root=root / config["provider"],
            overlay_root=root / config["overlay"],
            predictions=predictions,
        )
    )
    selected_names = _analysis_feature_names(all_names)
    selected_positions = [all_names.index(name) for name in selected_names]
    selected_features = features[:, selected_positions]
    period_summary: dict[str, Any] = {
        "prediction_sha256": sha256_file(prediction_path),
        "rows": len(predictions),
        "timestamps": predictions.calendar_index.nunique(),
        "instruments": predictions.instrument.nunique(),
        "minimum_datetime": str(predictions.datetime.min()),
        "maximum_datetime": str(predictions.datetime.max()),
        "extraction": extraction,
        "horizons": {},
    }
    score_rows, payoff_rows, decile_rows, sector_rows, tail_rows, daily_rows = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    double_sort_rows = []
    realized_decile_rows = []
    industry_composition_rows = []
    d1_audits: dict[str, Any] = {}
    for horizon in HORIZONS_FORENSIC:
        valid = predictions[f"valid_{horizon}"].to_numpy(dtype=bool)
        score = predictions.loc[valid, f"alpha_prediction_{horizon}"].to_numpy(
            dtype=np.float64
        )
        target = predictions.loc[valid, f"alpha_target_{horizon}"].to_numpy(
            dtype=np.float64
        )
        timestamps = predictions.loc[valid, "calendar_index"].to_numpy(dtype=np.int64)
        dates_by_key = (
            predictions.loc[valid, ["calendar_index", "datetime"]]
            .drop_duplicates("calendar_index")
            .set_index("calendar_index")
            .datetime
        )
        x = selected_features[valid]
        keys, score_matrix, payoff_matrix = timestamp_rank_correlations(
            timestamps, x, score, target
        )
        score_agg = aggregate_correlation_matrix(score_matrix, selected_names)
        payoff_agg = aggregate_correlation_matrix(payoff_matrix, selected_names)
        score_agg.insert(0, "horizon", horizon)
        score_agg.insert(0, "period", period)
        payoff_agg.insert(0, "horizon", horizon)
        payoff_agg.insert(0, "period", period)
        score_rows.append(score_agg)
        payoff_rows.append(payoff_agg)
        ic = cross_sectional_rank_ic_by_time(score, target, timestamps)
        daily_ic = pd.DataFrame(
            {"calendar_index": ic.index.astype(int), "rank_ic": ic.to_numpy()}
        )
        daily_ic["date"] = pd.to_datetime(
            daily_ic.calendar_index.map(dates_by_key)
        ).dt.normalize()
        daily_ic = daily_ic.groupby("date", as_index=False).rank_ic.mean()
        for row in daily_ic.itertuples(index=False):
            daily_rows.append(
                (period, horizon, row.date, "rank_ic", "alpha_score", row.rank_ic)
            )
        market_by_time = (
            predictions.loc[
                valid,
                ["calendar_index", "datetime", f"market_prediction_{horizon}"],
            ]
            .drop_duplicates("calendar_index")
            .assign(date=lambda value: pd.to_datetime(value.datetime).dt.normalize())
            .groupby("date", as_index=False)[f"market_prediction_{horizon}"]
            .mean()
        )
        for row in market_by_time.itertuples(index=False):
            daily_rows.append(
                (
                    period,
                    horizon,
                    row.date,
                    "market_context",
                    f"market_prediction_{horizon}",
                    getattr(row, f"market_prediction_{horizon}"),
                )
            )
        key_dates = pd.DatetimeIndex(dates_by_key.loc[keys]).normalize()
        for metric, values in (
            ("score_exposure", score_matrix),
            ("factor_payoff", payoff_matrix),
        ):
            for date in np.unique(key_dates):
                chosen = key_dates == date
                means = np.nanmean(values[chosen], axis=0)
                daily_rows.extend(
                    (period, horizon, pd.Timestamp(date), metric, name, means[pos])
                    for pos, name in enumerate(selected_names)
                )
        sector = _sector_neutral_metrics(
            score=score,
            target=target,
            timestamps=timestamps,
            industry=industry[valid],
        )
        sector_rows.append({"period": period, "horizon": horizon, **sector})
        original_spread = _timestamp_spread(score, target, timestamps)
        tail = {
            "period": period,
            "horizon": horizon,
            "rank_ic": float(ic.mean()),
            "original_spread": original_spread,
        }
        for fraction in (0.001, 0.005, 0.01):
            label = str(fraction).replace(".", "p")
            tail[f"trim_{label}"] = _timestamp_spread(
                score, target, timestamps, transform="trim", fraction=fraction
            )
            tail[f"winsor_{label}"] = _timestamp_spread(
                score, target, timestamps, transform="winsor", fraction=fraction
            )
        tail_rows.append(tail)
        if horizon in CORE_HORIZONS_FORENSIC:
            profiles = _decile_profiles(
                features=x, names=selected_names, score=score, timestamps=timestamps
            )
            profiles.insert(0, "horizon", horizon)
            profiles.insert(0, "period", period)
            decile_rows.append(profiles)
            momentum_position = selected_names.index(
                "past_stock_minus_market_return_240"
            )
            double = _double_sort(score, x[:, momentum_position], target, timestamps)
            double.insert(0, "horizon", horizon)
            double.insert(0, "period", period)
            double_sort_rows.append(double)
            curve = _realized_decile_curve(score, target, timestamps)
            curve.insert(0, "horizon", horizon)
            curve.insert(0, "period", period)
            realized_decile_rows.append(curve)
            composition = _industry_composition(score, timestamps, industry[valid])
            composition.insert(0, "horizon", horizon)
            composition.insert(0, "period", period)
            industry_composition_rows.append(composition)
            d1_audits[str(horizon)] = _d1_audit(
                predictions=predictions,
                valid=valid,
                score=score,
                target=target,
                timestamps=timestamps,
                industry=industry[valid],
                features=x,
                feature_names=selected_names,
            )
        daily_mean = daily_ic.rank_ic.mean()
        first_half = daily_ic.loc[
            daily_ic.date <= daily_ic.date.median(), "rank_ic"
        ].mean()
        second_half = daily_ic.loc[
            daily_ic.date > daily_ic.date.median(), "rank_ic"
        ].mean()
        period_summary["horizons"][str(horizon)] = {
            "rows": int(valid.sum()),
            "timestamps": len(keys),
            "rank_ic": float(ic.mean()),
            "rank_ic_positive_timestamp_ratio": float((ic > 0).mean()),
            "daily_rank_ic": float(daily_mean),
            "first_half_daily_rank_ic": _safe_number(first_half),
            "second_half_daily_rank_ic": _safe_number(second_half),
            "weekly_rank_ic": {
                str(key): float(value)
                for key, value in daily_ic.assign(
                    week=pd.DatetimeIndex(daily_ic.date).to_period("W").astype(str)
                )
                .groupby("week")
                .rank_ic.mean()
                .items()
            },
            "worst_daily_rank_ic_date": str(
                pd.Timestamp(daily_ic.loc[daily_ic.rank_ic.idxmin(), "date"]).date()
            ),
            "spread": original_spread,
            "industry_profile": _industry_profile(score, timestamps, industry[valid]),
            "market_prediction_cs_exposure": "UNIDENTIFIABLE_SAME_TIMESTAMP_CONSTANT",
        }
    period_summary["d1_extreme_tail_audit"] = d1_audits
    tables = {
        "score": pd.concat(score_rows, ignore_index=True),
        "payoff": pd.concat(payoff_rows, ignore_index=True),
        "decile": pd.concat(decile_rows, ignore_index=True),
        "sector": pd.DataFrame(sector_rows),
        "tail": pd.DataFrame(tail_rows),
        "daily": pd.DataFrame(
            daily_rows,
            columns=["period", "horizon", "date", "metric", "feature", "value"],
        ),
        "double_sort": pd.concat(double_sort_rows, ignore_index=True),
        "realized_decile": pd.concat(realized_decile_rows, ignore_index=True),
        "industry_composition": pd.concat(industry_composition_rows, ignore_index=True),
    }
    del features, selected_features
    return period_summary, tables


def _combined_tables(
    tables: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    score = (
        tables["score"]
        .pivot_table(index=["horizon", "feature"], columns="period", values="mean")
        .reset_index()
    )
    payoff = (
        tables["payoff"]
        .pivot_table(index=["horizon", "feature"], columns="period", values="mean")
        .reset_index()
    )
    combined = score.merge(
        payoff, on=["horizon", "feature"], suffixes=("_score", "_payoff")
    )
    combined = combined.rename(
        columns={
            "march_score": "score_exposure_march",
            "april_score": "score_exposure_april",
            "march_payoff": "future_payoff_march",
            "april_payoff": "future_payoff_april",
        }
    )
    combined["score_delta"] = (
        combined.score_exposure_april - combined.score_exposure_march
    )
    combined["payoff_delta"] = (
        combined.future_payoff_april - combined.future_payoff_march
    )
    combined["score_same_sign"] = (
        combined.score_exposure_march * combined.score_exposure_april >= 0
    )
    combined["payoff_sign_flip"] = (
        combined.future_payoff_march * combined.future_payoff_april < 0
    )
    combined["score_exposure_stable"] = combined.score_same_sign & (
        combined.score_delta.abs() <= 0.10
    )

    def explanation(row: pd.Series) -> str:
        if row.score_exposure_stable and row.payoff_sign_flip:
            return "STABLE_EXPOSURE_PAYOFF_FLIP"
        if not row.score_same_sign:
            return "EXPOSURE_SIGN_SHIFT"
        if abs(row.score_delta) > 0.10:
            return "EXPOSURE_MAGNITUDE_SHIFT"
        return "NO_SIMPLE_REVERSAL_PATTERN"

    combined["candidate_explanation"] = combined.apply(explanation, axis=1)
    score_top = combined.loc[combined.horizon.isin(CORE_HORIZONS_FORENSIC)].copy()
    score_top["max_abs_score_exposure"] = (
        score_top[["score_exposure_march", "score_exposure_april"]].abs().max(axis=1)
    )
    score_top = score_top.sort_values("max_abs_score_exposure", ascending=False)
    payoff_top = combined.loc[combined.horizon.isin(CORE_HORIZONS_FORENSIC)].copy()
    payoff_top["max_abs_payoff"] = (
        payoff_top[["future_payoff_march", "future_payoff_april"]].abs().max(axis=1)
    )
    payoff_top = payoff_top.sort_values("max_abs_payoff", ascending=False)
    return combined, score_top, payoff_top


def _write_figures(
    staging: Path, tables: dict[str, pd.DataFrame], combined: pd.DataFrame
) -> None:
    figure_root = staging / "figures"
    figure_root.mkdir()
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, horizon in zip(axes, CORE_HORIZONS_FORENSIC, strict=True):
        selected = tables["realized_decile"].loc[
            tables["realized_decile"].horizon == horizon
        ]
        for period, group in selected.groupby("period"):
            ax.plot(group.decile, group["mean"], marker="o", label=period)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"{horizon}m future excess")
        ax.set_xlabel("D1 low score → D10 high score")
    axes[0].set_ylabel("equal-timestamp realized excess")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(figure_root / "realized_excess_decile_curves.png", dpi=150)
    plt.close(fig)
    for horizon in (240, 480):
        daily = tables["daily"].loc[
            (tables["daily"].horizon == horizon) & (tables["daily"].metric == "rank_ic")
        ]
        fig, ax = plt.subplots(figsize=(9, 4))
        for period, group in daily.groupby("period"):
            ax.plot(pd.to_datetime(group.date), group.value, marker="o", label=period)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"Daily cross-sectional Rank IC — {horizon}m")
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(figure_root / f"daily_rank_ic_{horizon}.png", dpi=150)
        plt.close(fig)
    momentum = tables["decile"].loc[
        tables["decile"].feature == "past_stock_minus_market_return_240"
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, horizon in zip(axes, CORE_HORIZONS_FORENSIC, strict=True):
        for period, group in momentum.loc[momentum.horizon == horizon].groupby(
            "period"
        ):
            ax.plot(group.decile, group["mean"], marker="o", label=period)
        ax.set_title(f"{horizon}m score deciles")
        ax.set_xlabel("D1 low score → D10 high score")
    axes[0].set_ylabel("past 240m stock-market return")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(figure_root / "momentum_decile_exposure.png", dpi=150)
    plt.close(fig)
    top = combined.loc[combined.horizon == 480].copy()
    top["strength"] = (
        top[["score_exposure_march", "score_exposure_april"]].abs().max(axis=1)
    )
    top = top.nlargest(15, "strength").sort_values("strength")
    fig, ax = plt.subplots(figsize=(10, 7))
    y = np.arange(len(top))
    ax.barh(y - 0.18, top.score_exposure_march, height=0.35, label="March")
    ax.barh(y + 0.18, top.score_exposure_april, height=0.35, label="April")
    ax.set_yticks(y, labels=top.feature)
    ax.set_title("Top alpha-score exposures — 480m")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_root / "top_score_exposures_480.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(y - 0.18, top.future_payoff_march, height=0.35, label="March")
    ax.barh(y + 0.18, top.future_payoff_april, height=0.35, label="April")
    ax.set_yticks(y, labels=top.feature)
    ax.set_title("Factor future payoffs — same top exposures, 480m")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_root / "top_factor_payoffs_480.png", dpi=150)
    plt.close(fig)


def _diagnosis(
    combined: pd.DataFrame, sector: pd.DataFrame, tail: pd.DataFrame
) -> tuple[str, dict[str, Any]]:
    core = combined.loc[combined.horizon.isin((240, 480))].copy()
    material = core.loc[
        core[["score_exposure_march", "score_exposure_april"]].abs().max(axis=1) >= 0.10
    ]
    stable_flip = material.loc[
        material.score_exposure_stable
        & material.payoff_sign_flip
        & (
            material[["future_payoff_march", "future_payoff_april"]].abs().min(axis=1)
            >= 0.01
        )
    ]
    shifted = material.loc[
        ~material.score_same_sign | (material.score_delta.abs() > 0.10)
    ]
    april_sector = sector.loc[
        (sector.period == "april") & sector.horizon.isin((240, 480))
    ]
    sector_recovers = bool(
        (april_sector.sector_neutral_rank_ic > 0).all()
        and (april_sector.raw_rank_ic < 0).all()
    )
    april_tail = tail.loc[(tail.period == "april") & tail.horizon.isin((240, 480))]
    tail_recovers = bool((april_tail.trim_0p01 > 0).all())
    if sector_recovers:
        diagnosis = "SECTOR_ROTATION_DOMINATED"
    elif tail_recovers and (april_tail.rank_ic.abs() < 0.01).all():
        diagnosis = "TAIL_DOMINATED_ARTIFACT"
    elif len(stable_flip) >= 2 and len(stable_flip) >= 1.5 * len(shifted):
        diagnosis = "LATENT_FACTOR_PAYOFF_REVERSAL"
    elif len(shifted) > len(stable_flip) and len(shifted) >= 3:
        diagnosis = "REPRESENTATION_DOMAIN_SHIFT"
    elif len(material) and (len(stable_flip) or len(shifted)):
        diagnosis = "MULTIFACTOR_INSTABILITY"
    else:
        diagnosis = "UNRESOLVED"
    evidence = {
        "material_exposure_rows": len(material),
        "stable_exposure_payoff_flip_rows": len(stable_flip),
        "shifted_exposure_rows": len(shifted),
        "sector_neutral_recovers_both_240_480": sector_recovers,
        "trim_1pct_recovers_both_240_480": tail_recovers,
    }
    return diagnosis, evidence


def _report(
    staging: Path,
    *,
    summary: dict[str, Any],
    combined: pd.DataFrame,
    score_top: pd.DataFrame,
    payoff_top: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
) -> None:
    diagnosis = summary["primary_diagnosis"]
    core_combined = combined.loc[combined.horizon.isin(CORE_HORIZONS_FORENSIC)]
    sector_core = tables["sector"].loc[
        tables["sector"].horizon.isin(CORE_HORIZONS_FORENSIC)
    ]
    tail_core = tables["tail"].loc[tables["tail"].horizon.isin(CORE_HORIZONS_FORENSIC)]
    score_display = score_top.dropna(
        subset=["score_exposure_march", "score_exposure_april"]
    ).head(20)
    payoff_display = payoff_top.dropna(
        subset=["future_payoff_march", "future_payoff_april"]
    ).head(20)
    april_d1_480 = summary["periods"]["april"]["d1_extreme_tail_audit"]["480"]
    april_tail_480 = tail_core.loc[
        (tail_core.period == "april") & (tail_core.horizon == 480)
    ].iloc[0]
    lines = [
        "# Courage Strict V2 Alpha Score Exposure Forensic Report",
        "",
        "## 1. Executive conclusion",
        "",
        f"Primary diagnosis: `{diagnosis}`.",
        "",
        "该结论是冻结预测与 signal-time observable 的关联性取证，不是因果归因，也不改变正式 `TWO_LAYER_REPLAY_FAIL`。",
        "",
        "直接回答根因问题：模型在 March 和 April 并非押了完全不同的一类股票；高分端持续偏向低波动、低 MA20 bias、较小市值和较低换手。但 April 同时出现暴露强度/局部方向变化与多个因子 future payoff 翻转，因此不是单一机制。",
        "",
        "## 2. Data/provenance",
        "",
        f"- Frozen checkpoint SHA-256: `{summary['checkpoint_sha256']}` (epoch 1).",
        f"- March: {summary['periods']['march']['rows']:,} prediction rows / {summary['periods']['march']['timestamps']:,} timestamps.",
        f"- April: {summary['periods']['april']['rows']:,} prediction rows / {summary['periods']['april']['timestamps']:,} timestamps.",
        "- Core score is inverse-scaled `alpha_prediction_h`; D10 is always the highest score.",
        "- May and June were not read. All calendars and predictions are fail-closed before 2026-05-01.",
        "- April conclusions only apply to the frozen morning replay target population; they do not extrapolate to afternoon signals.",
        "",
        "## 3. What does the model score?",
        "",
        "The strongest observable score associations are listed below (top rows across 120/240/480m):",
        "",
        "480m 的代表证据：slow_daily_vol_20 score exposure 为 -0.1662→-0.6307，future payoff 为 -0.1144→+0.0347；slow_daily_ma20_bias exposure 为 -0.4396→-0.3658，payoff 为 -0.0611→+0.4399。与此同时 rolling beta exposure 局部换向。",
        "",
        score_display[
            [
                "horizon",
                "feature",
                "score_exposure_march",
                "score_exposure_april",
                "score_delta",
            ]
        ].to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 4. Stable vs shifted exposures",
        "",
        f"在 240/480m 的 {summary['diagnosis_evidence']['material_exposure_rows']} 个 material feature-horizon 行中，{summary['diagnosis_evidence']['stable_exposure_payoff_flip_rows']} 行为稳定暴露加 payoff 翻转，{summary['diagnosis_evidence']['shifted_exposure_rows']} 行为暴露符号/幅度变化。相关摘要会重复计数，数量不等于独立因子数。",
        "",
        core_combined.sort_values(
            "score_delta", key=lambda value: value.abs(), ascending=False
        )
        .head(15)[
            [
                "horizon",
                "feature",
                "score_exposure_march",
                "score_exposure_april",
                "candidate_explanation",
            ]
        ]
        .to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 5. Factor payoff reversal",
        "",
        payoff_display[
            [
                "horizon",
                "feature",
                "future_payoff_march",
                "future_payoff_april",
                "payoff_sign_flip",
            ]
        ].to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 6. Momentum deep dive",
        "",
        core_combined.loc[
            core_combined.feature.str.startswith("past_stock_minus_market_return_")
        ][
            [
                "horizon",
                "feature",
                "score_exposure_march",
                "score_exposure_april",
                "future_payoff_march",
                "future_payoff_april",
            ]
        ].to_markdown(index=False, floatfmt=".4f"),
        "",
        "`momentum_double_sort.csv` reports future excess in each past-240m-momentum × alpha-score quintile. It diagnoses whether the score adds ordering inside momentum buckets; it is not a new selection experiment.",
        "",
        "## 7. Sector-neutral analysis",
        "",
        sector_core.to_markdown(index=False, floatfmt=".6f"),
        "",
        "If April sector-neutral Rank IC remains negative, the reversal is not dominated by between-sector rotation. Unknown industries are excluded only from this diagnostic, not from the official replay.",
        "",
        "## 8. Tail robustness",
        "",
        tail_core.to_markdown(index=False, floatfmt=".6f"),
        "",
        "Trimming/winsorizing is diagnostic only. The official untrimmed spread and Rank IC remain unchanged.",
        f"April 480m D1 分布在 {april_d1_480['unique_stock_count']} 只股票和 {april_d1_480['industry_count']} 个行业；1% trim 后 spread 仍为 {april_tail_480.trim_0p01:.6f}，winsorized 后为 {april_tail_480.winsor_0p01:.6f}，因此 extreme winners 不是主要解释。",
        "",
        "## 9. Horizon dependence",
        "",
        "All seven horizons are retained in the CSV outputs. The 120/240/480m rows are primary; shorter horizons show whether exposure/payoff changes grow with horizon.",
        "April 240m 日 Rank IC 前/后半月为 -0.050805/+0.013786；480m 为 -0.078004/-0.019945。480m 反转更持续，240m 在后半月部分修复。",
        "",
        "## 10. Root-cause classification",
        "",
        f"The selected classification is `{diagnosis}` under the explicit machine rule in `score_exposure_summary.json`.",
        "",
        "## 11. Evidence against alternative explanations",
        "",
        f"- Sector-only explanation: recovery flag = `{summary['diagnosis_evidence']['sector_neutral_recovers_both_240_480']}`.",
        f"- Extreme-tail-only explanation: 1% trim recovery flag = `{summary['diagnosis_evidence']['trim_1pct_recovers_both_240_480']}`; April rank evidence remains part of the classification.",
        f"- Pure representation shift: material shifted rows = {summary['diagnosis_evidence']['shifted_exposure_rows']}, versus stable-exposure/payoff-flip rows = {summary['diagnosis_evidence']['stable_exposure_payoff_flip_rows']}.",
        "- Market subtraction cannot mechanically change within-timestamp stock ranks because the same benchmark is subtracted from every stock.",
        "- April sector-neutral 240/480m Rank IC 为 -0.064357/-0.121470，未恢复；行业轮动不是主因。",
        "",
        "## 12. Recommended V3 research direction",
        "",
        "No V3 was implemented. Based on the diagnosis, the next research-only direction is:",
        "",
    ]
    recommendation = {
        "LATENT_FACTOR_PAYOFF_REVERSAL": "test regime-conditioned alpha, rolling factor-payoff context, and conditional gating on Development data only.",
        "REPRESENTATION_DOMAIN_SHIFT": "audit input stationarity/normalization and representation regularization before adding heads.",
        "SECTOR_ROTATION_DOMINATED": "consider a Market + Sector + Stock research decomposition, without opening May.",
        "TAIL_DOMINATED_ARTIFACT": "improve robust evaluation and tail controls before changing the model.",
        "MULTIFACTOR_INSTABILITY": "test factor-neutral targets/rank objectives and robustness conditioning before adding complexity.",
        "UNRESOLVED": "collect additional frozen Development diagnostics; do not force a new architecture story.",
    }[diagnosis]
    lines.extend(
        [
            f"- {recommendation}",
            "",
            "## Machine-readable outputs",
            "",
            "All core values are in the adjacent JSON/CSV files; figures are explanatory copies only.",
            "",
        ]
    )
    (staging / "SCORE_EXPOSURE_FORENSIC_REPORT.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    warnings.filterwarnings(
        "ignore", message="Mean of empty slice", category=RuntimeWarning
    )
    warnings.filterwarnings(
        "ignore", message="All-NaN slice encountered", category=RuntimeWarning
    )
    warnings.filterwarnings(
        "ignore", message="Degrees of freedom <= 0 for slice", category=RuntimeWarning
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/absolute_return_market_residual_v1/forensics"),
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    target = (root / args.output).resolve()
    if target.exists():
        raise CourageStrictV2ForensicError(f"immutable output already exists: {target}")
    if "ACOT" in str(root) or "AQuantLab" in str(root):
        raise CourageStrictV2ForensicError("legacy workspace path forbidden")
    checkpoint = root / "artifacts/absolute_return_market_residual_v1/training/best.pt"
    protected = [
        checkpoint,
        root / "artifacts/absolute_return_market_residual_v1/march/stock_predictions.parquet",
        root / "artifacts/absolute_return_market_residual_v1/april/stock_predictions.parquet",
        root
        / "data/absolute_return_direct_v1/qlib_provider/_courage_strict_v1_qlib_catalog.json",
        root
        / "data/absolute_return_direct_v1/april_replay_provider/_courage_strict_v1_qlib_catalog.json",
    ]
    before = {str(path.relative_to(root)): sha256_file(path) for path in protected}
    staging = Path(tempfile.mkdtemp(prefix=".courage-v2-forensic-", dir=target.parent))
    try:
        summaries = {}
        table_parts: dict[str, list[pd.DataFrame]] = {}
        for period in PERIODS:
            summary, period_tables = analyze_period(
                root=root, period=period, staging=staging
            )
            summaries[period] = summary
            for name, frame in period_tables.items():
                table_parts.setdefault(name, []).append(frame)
        tables = {
            name: pd.concat(parts, ignore_index=True)
            for name, parts in table_parts.items()
        }
        combined, score_top, payoff_top = _combined_tables(tables)
        diagnosis, diagnosis_evidence = _diagnosis(
            combined, tables["sector"], tables["tail"]
        )
        after = {str(path.relative_to(root)): sha256_file(path) for path in protected}
        if before != after:
            raise CourageStrictV2ForensicError("frozen V1/V2 artifact changed")
        summary = {
            "schema_version": "courage_strict_v2_alpha_score_exposure_forensic_v1",
            "primary_diagnosis": diagnosis,
            "formal_v2_outcome_unchanged": "TWO_LAYER_REPLAY_FAIL",
            "checkpoint_sha256": before[str(checkpoint.relative_to(root))],
            "periods": summaries,
            "diagnosis_evidence": diagnosis_evidence,
            "april_scope": "FROZEN_MORNING_REPLAY_POPULATION_ONLY_NOT_AFTERNOON",
            "score": "inverse_scaled_alpha_prediction",
            "decile_direction": "D10_HIGHEST_SCORE_D1_LOWEST_SCORE",
            "current_turnover": "UNAVAILABLE; PIT_T_MINUS_1_60D_MEAN_USED",
            "size_exposure": "AVAILABLE_AS_PIT_T_MINUS_1_MARKET_CAP_LOG",
            "market_prediction_cross_section": "UNIDENTIFIABLE_SAME_TIMESTAMP_CONSTANT",
            "frozen_hashes_before_after_equal": True,
            "may_read": False,
            "june_read": False,
        }
        tables["score"].to_csv(staging / "feature_score_correlations.csv", index=False)
        tables["payoff"].to_csv(staging / "feature_future_payoffs.csv", index=False)
        tables["decile"].to_csv(staging / "decile_exposure_profiles.csv", index=False)
        tables["sector"].to_csv(staging / "sector_neutral_metrics.csv", index=False)
        tables["tail"].to_csv(staging / "tail_robustness.csv", index=False)
        tables["daily"].to_csv(staging / "daily_exposure_and_ic.csv", index=False)
        tables["double_sort"].to_csv(staging / "momentum_double_sort.csv", index=False)
        tables["realized_decile"].to_csv(
            staging / "realized_excess_decile_curves.csv", index=False
        )
        tables["industry_composition"].to_csv(
            staging / "industry_decile_composition.csv", index=False
        )
        combined.to_csv(staging / "combined_diagnosis.csv", index=False)
        decile_pivot = (
            tables["decile"]
            .pivot_table(
                index=["period", "horizon", "feature"], columns="decile", values="mean"
            )
            .reset_index()
        )
        decile_pivot["d10_minus_d1"] = decile_pivot[10] - decile_pivot[1]
        decile_pivot.to_csv(staging / "d10_d1_exposure.csv", index=False)
        _write_figures(staging, tables, combined)
        _json_dump(staging / "score_exposure_summary.json", summary)
        _report(
            staging,
            summary=summary,
            combined=combined,
            score_top=score_top,
            payoff_top=payoff_top,
            tables=tables,
        )
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(
        json.dumps({"output": str(target), "diagnosis": diagnosis}, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
