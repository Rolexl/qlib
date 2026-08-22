"""Evaluation contracts for V2 market, excess and reconstructed raw outputs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from qlib.contrib.data.absolute_return_direct_v1.evaluate import _direction
from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import HORIZONS_V2


def _correlation(left: np.ndarray, right: np.ndarray, *, rank: bool) -> float:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return math.nan
    if rank:
        left = pd.Series(left).rank(method="average").to_numpy()
        right = pd.Series(right).rank(method="average").to_numpy()
    return float(np.corrcoef(left, right)[0, 1])


def evaluate_market(frame: pd.DataFrame) -> dict[str, Any]:
    output = {}
    for horizon in HORIZONS_V2:
        valid = frame[f"valid_{horizon}"].to_numpy(dtype=bool)
        target = frame.loc[valid, f"target_{horizon}"].to_numpy(dtype=np.float64)
        prediction = frame.loc[valid, f"prediction_{horizon}"].to_numpy(
            dtype=np.float64
        )
        error = prediction - target
        dates = pd.DatetimeIndex(frame.index[valid]).normalize()
        daily = pd.DataFrame({"target": target, "prediction": prediction}, index=dates)
        daily_corr = daily.groupby(level=0).apply(
            lambda value: _correlation(
                value["target"].to_numpy(),
                value["prediction"].to_numpy(),
                rank=False,
            ),
            include_groups=False,
        )
        weeks = pd.DatetimeIndex(frame.index[valid]).to_period("W").astype(str)
        weekly = pd.DataFrame(
            {"target": target, "prediction": prediction, "week": weeks}
        )
        weekly_corr = weekly.groupby("week").apply(
            lambda value: _correlation(
                value["target"].to_numpy(),
                value["prediction"].to_numpy(),
                rank=False,
            ),
            include_groups=False,
        )
        output[str(horizon)] = {
            "rows": len(target),
            "rmse": float(np.sqrt(np.mean(error * error))),
            "mae": float(np.mean(np.abs(error))),
            "bias": float(np.mean(error)),
            "pearson": _correlation(target, prediction, rank=False),
            "spearman": _correlation(target, prediction, rank=True),
            "direction": _direction(target, prediction),
            "daily_pearson_mean": float(daily_corr.mean()),
            "daily_pearson_positive_ratio": float((daily_corr > 0).mean()),
            "weekly_pearson_mean": float(weekly_corr.mean()),
            "weekly_pearson_positive_ratio": float((weekly_corr > 0).mean()),
            "target_mean": float(target.mean()),
            "target_median": float(np.median(target)),
            "target_std": float(target.std()),
            "prediction_mean": float(prediction.mean()),
            "prediction_median": float(np.median(prediction)),
            "prediction_std": float(prediction.std()),
        }
    return output


def _cross_sectional_metrics(frame: pd.DataFrame, horizon: int) -> dict[str, Any]:
    valid = frame[f"valid_{horizon}"].to_numpy(dtype=bool)
    selected = frame.loc[
        valid,
        [
            "calendar_index",
            "datetime",
            f"alpha_prediction_{horizon}",
            f"alpha_target_{horizon}",
            f"raw_target_{horizon}",
        ],
    ].copy()
    groups = selected.groupby("calendar_index", sort=True)
    ic = groups.apply(
        lambda value: _correlation(
            value[f"alpha_prediction_{horizon}"].to_numpy(),
            value[f"alpha_target_{horizon}"].to_numpy(),
            rank=False,
        ),
        include_groups=False,
    ).dropna()
    rank_ic = groups.apply(
        lambda value: _correlation(
            value[f"alpha_prediction_{horizon}"].to_numpy(),
            value[f"alpha_target_{horizon}"].to_numpy(),
            rank=True,
        ),
        include_groups=False,
    ).dropna()
    counts = groups.size()
    selected["prediction_rank"] = groups[f"alpha_prediction_{horizon}"].rank(
        method="first"
    )
    selected["group_count"] = selected["calendar_index"].map(counts)
    selected["decile"] = np.minimum(
        10,
        np.floor(
            (selected["prediction_rank"] - 1)
            * 10
            / selected["group_count"].clip(lower=1)
        ).astype(int)
        + 1,
    )
    per_time_decile = selected.groupby(["calendar_index", "decile"], sort=True)[
        [f"alpha_target_{horizon}", f"raw_target_{horizon}"]
    ].mean()
    decile = per_time_decile.groupby("decile").mean()
    alpha_deciles = {
        str(index): float(decile.loc[index, f"alpha_target_{horizon}"])
        for index in range(1, 11)
    }
    raw_deciles = {
        str(index): float(decile.loc[index, f"raw_target_{horizon}"])
        for index in range(1, 11)
    }
    spread_by_time = per_time_decile[f"alpha_target_{horizon}"].unstack()
    spread_by_time = spread_by_time[10] - spread_by_time[1]
    timestamp_dates = (
        selected[["calendar_index", "datetime"]]
        .drop_duplicates("calendar_index")
        .set_index("calendar_index")["datetime"]
    )
    rank_daily = (
        pd.Series(
            rank_ic.to_numpy(),
            index=pd.DatetimeIndex(timestamp_dates.loc[rank_ic.index]).normalize(),
        )
        .groupby(level=0)
        .mean()
    )
    decile_values = np.array(list(alpha_deciles.values()), dtype=np.float64)
    rank_ic_std = float(rank_ic.std(ddof=1))
    rank_ic_ir = (
        float(rank_ic.mean() / rank_ic_std)
        if np.isfinite(rank_ic_std) and rank_ic_std > 0
        else math.nan
    )
    return {
        "rows": len(selected),
        "timestamps": len(rank_ic),
        "valid_stock_count": {
            "min": int(counts.min()),
            "median": float(counts.median()),
            "p95": float(counts.quantile(0.95)),
        },
        "pearson_ic_mean": float(ic.mean()),
        "pearson_ic_median": float(ic.median()),
        "rank_ic_mean": float(rank_ic.mean()),
        "rank_ic_median": float(rank_ic.median()),
        "rank_ic_std_ddof1": rank_ic_std,
        "rank_ic_ir": rank_ic_ir,
        "rank_ic_positive_ratio": float((rank_ic > 0).mean()),
        "rank_ic_p25": float(rank_ic.quantile(0.25)),
        "rank_ic_p75": float(rank_ic.quantile(0.75)),
        "daily_rank_ic_mean": float(rank_daily.mean()),
        "daily_rank_ic_median": float(rank_daily.median()),
        "positive_ic_day_ratio": float((rank_daily > 0).mean()),
        "daily_sessions": len(rank_daily),
        "alpha_deciles": alpha_deciles,
        "raw_deciles_by_alpha_score": raw_deciles,
        "alpha_d10_minus_d1": float(alpha_deciles["10"] - alpha_deciles["1"]),
        "alpha_d10_minus_d1_timestamp_mean": float(spread_by_time.mean()),
        "decile_monotonicity": _correlation(
            np.arange(1, 11, dtype=np.float64), decile_values, rank=True
        ),
        "raw_rank_ic_equals_alpha_rank_ic_by_construction": True,
        "raw_d10_minus_d1_equals_alpha_d10_minus_d1_by_construction": True,
    }


def evaluate_stock(frame: pd.DataFrame) -> dict[str, Any]:
    output = {}
    for horizon in HORIZONS_V2:
        valid = frame[f"valid_{horizon}"].to_numpy(dtype=bool)
        raw_target = frame.loc[valid, f"raw_target_{horizon}"].to_numpy(
            dtype=np.float64
        )
        raw_prediction = frame.loc[valid, f"raw_prediction_{horizon}"].to_numpy(
            dtype=np.float64
        )
        alpha_target = frame.loc[valid, f"alpha_target_{horizon}"].to_numpy(
            dtype=np.float64
        )
        alpha_prediction = frame.loc[valid, f"alpha_prediction_{horizon}"].to_numpy(
            dtype=np.float64
        )
        raw_error = raw_prediction - raw_target
        alpha_error = alpha_prediction - alpha_target
        output[str(horizon)] = {
            "alpha_rmse": float(np.sqrt(np.mean(alpha_error * alpha_error))),
            "alpha_mae": float(np.mean(np.abs(alpha_error))),
            "alpha_bias": float(np.mean(alpha_error)),
            "alpha_pooled_pearson": _correlation(
                alpha_target, alpha_prediction, rank=False
            ),
            "raw_rmse": float(np.sqrt(np.mean(raw_error * raw_error))),
            "raw_mae": float(np.mean(np.abs(raw_error))),
            "raw_bias": float(np.mean(raw_error)),
            "raw_pooled_pearson": _correlation(raw_target, raw_prediction, rank=False),
            "raw_direction": _direction(raw_target, raw_prediction),
            "cross_sectional": _cross_sectional_metrics(frame, horizon),
        }
    return output


__all__ = ["evaluate_market", "evaluate_stock"]
