"""Finite cross-sectional metrics shared by baseline and model evaluation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


class CrossSectionalMetricError(RuntimeError):
    pass


def _finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _auc(truth: np.ndarray, score: np.ndarray) -> float:
    truth = np.asarray(truth, dtype=bool)
    score = np.asarray(score, dtype=np.float64)
    positive = int(truth.sum())
    negative = len(truth) - positive
    if not positive or not negative:
        return math.nan
    ranks = pd.Series(score).rank(method="average").to_numpy(dtype=np.float64)
    return float((ranks[truth].sum() - positive * (positive + 1) / 2) / (positive * negative))


def point_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if not len(target) or not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise CrossSectionalMetricError("point metric population is invalid")
    error = prediction - target
    truth = target > 0
    predicted = prediction > 0
    tp = int((truth & predicted).sum())
    fn = int((truth & ~predicted).sum())
    tn = int((~truth & ~predicted).sum())
    fp = int((~truth & predicted).sum())
    recall_up = tp / (tp + fn) if tp + fn else math.nan
    recall_down = tn / (tn + fp) if tn + fp else math.nan
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    centered_target = target - target.mean()
    centered_prediction = prediction - prediction.mean()
    pearson_denominator = math.sqrt(float(np.square(centered_target).sum() * np.square(centered_prediction).sum()))
    quantiles = np.quantile(prediction, [0.01, 0.25, 0.5, 0.75, 0.99])
    return {
        "rows": len(target),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "mae": float(np.abs(error).mean()),
        "bias": float(error.mean()),
        "pearson": float((centered_target * centered_prediction).sum() / pearson_denominator)
        if pearson_denominator
        else 0.0,
        "accuracy": float((truth == predicted).mean()),
        "balanced_accuracy": _finite((recall_up + recall_down) / 2),
        "mcc": float((tp * tn - fp * fn) / denominator) if denominator else 0.0,
        "auc": _finite(_auc(truth, prediction)),
        "target_mean": float(target.mean()),
        "target_std": float(target.std(ddof=0)),
        "target_up_rate": float(truth.mean()),
        "prediction_mean": float(prediction.mean()),
        "prediction_std": float(prediction.std(ddof=0)),
        "prediction_up_rate": float(predicted.mean()),
        "prediction_p01": float(quantiles[0]),
        "prediction_p25": float(quantiles[1]),
        "prediction_median": float(quantiles[2]),
        "prediction_p75": float(quantiles[3]),
        "prediction_p99": float(quantiles[4]),
    }


def _group_correlation(frame: pd.DataFrame, left: str, right: str) -> pd.Series:
    grouped = frame.groupby("calendar_index", sort=False)
    left_rank = grouped[left].rank(method="average", pct=True)
    right_rank = grouped[right].rank(method="average", pct=True)
    work = pd.DataFrame(
        {
            "calendar_index": frame["calendar_index"].to_numpy(),
            "left": left_rank.to_numpy(dtype=np.float64),
            "right": right_rank.to_numpy(dtype=np.float64),
        }
    )
    means = work.groupby("calendar_index", sort=False)[["left", "right"]].transform("mean")
    work["dl"] = work["left"] - means["left"]
    work["dr"] = work["right"] - means["right"]
    product = work["dl"].to_numpy() * work["dr"].to_numpy()
    left_square = np.square(work["dl"].to_numpy())
    right_square = np.square(work["dr"].to_numpy())
    temporary = (
        pd.DataFrame(
            {
                "calendar_index": work["calendar_index"].to_numpy(),
                "product": product,
                "left_square": left_square,
                "right_square": right_square,
            }
        )
        .groupby("calendar_index", sort=False)
        .sum()
    )
    denominator = np.sqrt(temporary["left_square"] * temporary["right_square"])
    result = temporary["product"] / denominator.replace(0, np.nan)
    result.name = "rank_ic"
    return result


def moving_block_lower_bound(
    daily: np.ndarray,
    *,
    block_length: int,
    replicates: int,
    seed: int,
    quantile: float = 0.05,
) -> float | None:
    values = np.asarray(daily, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    rng = np.random.default_rng(seed)
    blocks = max(1, math.ceil(len(values) / block_length))
    starts = rng.integers(0, len(values), size=(replicates, blocks))
    offsets = np.arange(block_length)[None, None, :]
    indices = (starts[:, :, None] + offsets) % len(values)
    sampled = values[indices].reshape(replicates, -1)[:, : len(values)].mean(axis=1)
    return float(np.quantile(sampled, quantile))


def cross_sectional_metrics(
    frame: pd.DataFrame,
    *,
    block_length: int,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    required = {"calendar_index", "date", "prediction", "target", "raw_target"}
    if not required.issubset(frame.columns) or frame.empty:
        raise CrossSectionalMetricError("cross-sectional frame schema drift")
    work = frame.loc[:, list(required)].copy()
    if work[list(required - {"date"})].isna().any().any():
        raise CrossSectionalMetricError("cross-sectional frame contains missing values")
    work["score_pct"] = work.groupby("calendar_index", sort=False)["prediction"].rank(method="average", pct=True)
    work["target_pct"] = work.groupby("calendar_index", sort=False)["target"].rank(method="average", pct=True)
    rank_ic = _group_correlation(work, "prediction", "target")
    work["top10"] = work["score_pct"] > 0.9
    work["top20"] = work["score_pct"] > 0.8
    work["middle"] = work["score_pct"].between(0.4, 0.6, inclusive="both")
    work["bottom10"] = work["score_pct"] <= 0.1
    work["actual_top10"] = work["target_pct"] > 0.9
    signal_rows: list[dict[str, Any]] = []
    for calendar_index, group in work.groupby("calendar_index", sort=False):
        top10 = group.loc[group["top10"]]
        top20 = group.loc[group["top20"]]
        middle = group.loc[group["middle"]]
        bottom = group.loc[group["bottom10"]]
        signal_rows.append(
            {
                "calendar_index": int(calendar_index),
                "date": str(group["date"].iloc[0]),
                "rows": len(group),
                "rank_ic": float(rank_ic.get(calendar_index, np.nan)),
                "top10_target": float(top10["target"].mean()),
                "top20_target": float(top20["target"].mean()),
                "middle_target": float(middle["target"].mean()),
                "bottom10_target": float(bottom["target"].mean()),
                "top10_absolute": float(top10["raw_target"].mean()),
                "top10_precision": float(top10["actual_top10"].mean()),
                "score_std": float(group["prediction"].std(ddof=0)),
            }
        )
    signal = pd.DataFrame(signal_rows)
    signal["top10_minus_middle"] = signal["top10_target"] - signal["middle_target"]
    signal["top20_minus_middle"] = signal["top20_target"] - signal["middle_target"]
    daily = signal.groupby("date", sort=True).mean(numeric_only=True).reset_index()
    rank_values = daily["rank_ic"].to_numpy(dtype=np.float64)
    rank_finite = rank_values[np.isfinite(rank_values)]
    headline = {
        "signal_timestamps": len(signal),
        "official_sessions": len(daily),
        "daily_rank_ic": float(rank_finite.mean()) if len(rank_finite) else None,
        "daily_rank_ic_std": float(rank_finite.std(ddof=1)) if len(rank_finite) > 1 else None,
        "daily_icir": float(rank_finite.mean() / rank_finite.std(ddof=1))
        if len(rank_finite) > 1 and rank_finite.std(ddof=1) > 0
        else None,
        "daily_rank_ic_block_lower_95": moving_block_lower_bound(
            rank_values,
            block_length=block_length,
            replicates=bootstrap_replicates,
            seed=bootstrap_seed,
        ),
        "top10_minus_middle": _finite(daily["top10_minus_middle"].mean()),
        "top20_minus_middle": _finite(daily["top20_minus_middle"].mean()),
        "top10_actual_absolute_return": _finite(daily["top10_absolute"].mean()),
        "top10_precision": _finite(daily["top10_precision"].mean()),
        "top10_lift": _finite(daily["top10_precision"].mean() / 0.1),
        "top10_target": _finite(daily["top10_target"].mean()),
        "middle_target": _finite(daily["middle_target"].mean()),
        "bottom10_target": _finite(daily["bottom10_target"].mean()),
        "score_std": _finite(daily["score_std"].mean()),
    }
    return headline, signal, daily


__all__ = [
    "CrossSectionalMetricError",
    "cross_sectional_metrics",
    "moving_block_lower_bound",
    "point_metrics",
]
