"""Read-only March/April score-exposure forensics for Courage Strict V2.

This module deliberately contains no model, optimizer, scaler, or training entry
point.  It only derives signal-time features from accepted Qlib bins and
aggregates already frozen predictions.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HORIZONS_FORENSIC: Final[tuple[int, ...]] = (5, 15, 30, 60, 120, 240, 480)
CORE_HORIZONS_FORENSIC: Final[tuple[int, ...]] = (120, 240, 480)
PAST_WINDOWS: Final[tuple[int, ...]] = (5, 15, 30, 60, 120, 240, 480, 1200)
SUMMARY_WINDOWS: Final[tuple[int, ...]] = (5, 15, 30, 60, 120, 240, 1200)
CHANGE_WINDOWS: Final[tuple[int, ...]] = (5, 60, 240, 1200)
RESERVED_BOUNDARY: Final[pd.Timestamp] = pd.Timestamp("2026-05-01")


class CourageStrictV2ForensicError(RuntimeError):
    """Raised when the read-only forensic boundary or population drifts."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_before_reserved_boundary(datetimes: pd.Series | pd.DatetimeIndex) -> None:
    values = pd.DatetimeIndex(pd.to_datetime(datetimes))
    if len(values) == 0 or values.max() >= RESERVED_BOUNDARY:
        raise CourageStrictV2ForensicError("forensic input reaches May/June")


def exact_rolling_at(
    values: np.ndarray,
    usable: np.ndarray,
    ends: np.ndarray,
    window: int,
    *,
    statistic: str,
    minimum_fraction: float = 1.0,
) -> np.ndarray:
    """Return exact trailing statistics whose latest operand is ``ends``.

    By default a result is finite only if every operand in
    ``[end-window+1, end]`` is usable.  Explicit diagnostics may preregister a
    lower coverage threshold while preserving the same trailing time bound.
    """
    source = np.asarray(values, dtype=np.float64)
    good = np.asarray(usable, dtype=bool) & np.isfinite(source)
    positions = np.asarray(ends, dtype=np.int64)
    starts = positions - int(window) + 1
    output = np.full(len(positions), np.nan, dtype=np.float64)
    valid_position = (starts >= 0) & (positions < len(source))
    if not valid_position.any():
        return output
    safe = np.where(good, source, 0.0)
    count_prefix = np.concatenate(([0], np.cumsum(good, dtype=np.int64)))
    sum_prefix = np.concatenate(([0.0], np.cumsum(safe, dtype=np.float64)))
    selected = np.flatnonzero(valid_position)
    lo, hi = starts[selected], positions[selected] + 1
    if not 0 < minimum_fraction <= 1:
        raise CourageStrictV2ForensicError("invalid rolling coverage threshold")
    complete = (count_prefix[hi] - count_prefix[lo]) >= math.ceil(
        window * minimum_fraction
    )
    selected = selected[complete]
    lo, hi = starts[selected], positions[selected] + 1
    if statistic == "mean":
        counts = count_prefix[hi] - count_prefix[lo]
        output[selected] = (sum_prefix[hi] - sum_prefix[lo]) / counts
    elif statistic == "std":
        square_prefix = np.concatenate(
            ([0.0], np.cumsum(safe * safe, dtype=np.float64))
        )
        counts = count_prefix[hi] - count_prefix[lo]
        mean = (sum_prefix[hi] - sum_prefix[lo]) / counts
        variance = (square_prefix[hi] - square_prefix[lo]) / counts - mean * mean
        output[selected] = np.sqrt(np.maximum(variance, 0.0))
    elif statistic == "sum":
        output[selected] = sum_prefix[hi] - sum_prefix[lo]
    elif statistic == "change":
        output[selected] = source[positions[selected]] - source[lo]
    else:
        raise CourageStrictV2ForensicError(f"unsupported statistic: {statistic}")
    return output


def exact_compound_return_at(
    returns: np.ndarray,
    usable: np.ndarray,
    ends: np.ndarray,
    window: int,
    *,
    minimum_fraction: float = 1.0,
) -> np.ndarray:
    values = np.asarray(returns, dtype=np.float64)
    safe_domain = np.isfinite(values) & (values > -1.0)
    log_values = np.zeros_like(values)
    log_values[safe_domain] = np.log1p(values[safe_domain])
    summed = exact_rolling_at(
        log_values,
        np.asarray(usable, dtype=bool) & safe_domain,
        ends,
        window,
        statistic="sum",
        minimum_fraction=minimum_fraction,
    )
    return np.expm1(summed)


def assign_score_groups(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Assign D1/D10 with D10 always holding the largest frozen alpha score."""
    score = f"alpha_prediction_{horizon}"
    valid = frame[f"valid_{horizon}"].astype(bool)
    selected = frame.loc[valid].copy()
    groups = selected.groupby("calendar_index", sort=False)
    ranks = groups[score].rank(method="first")
    counts = groups[score].transform("size")
    selected["score_percentile"] = ranks / counts
    selected["score_decile"] = (
        np.floor((ranks - 1) * 10 / counts).clip(0, 9).astype(np.int8) + 1
    )
    selected["score_quintile"] = (
        np.floor((ranks - 1) * 5 / counts).clip(0, 4).astype(np.int8) + 1
    )
    selected["score_top5"] = ranks > counts * 0.95
    selected["score_bottom5"] = ranks <= counts * 0.05
    check = selected.groupby("calendar_index", sort=False).agg(
        d1=(
            score,
            lambda value: value[selected.loc[value.index, "score_decile"] == 1].max(),
        ),
        d10=(
            score,
            lambda value: value[selected.loc[value.index, "score_decile"] == 10].min(),
        ),
    )
    if not (check["d10"] >= check["d1"]).all():
        raise CourageStrictV2ForensicError("decile direction reversed")
    return selected


def _rank_corr_columns(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Column-wise Spearman correlation with pairwise finite observations."""
    x = np.asarray(matrix, dtype=np.float64)
    y = np.asarray(vector, dtype=np.float64)
    if x.ndim != 2 or y.shape != (len(x),):
        raise CourageStrictV2ForensicError("correlation geometry mismatch")
    rx = rankdata(x, axis=0, method="average", nan_policy="omit")
    ry = rankdata(y, method="average", nan_policy="omit")[:, None]
    mask = np.isfinite(rx) & np.isfinite(ry)
    count = mask.sum(axis=0)
    safe_count = np.maximum(count, 1)
    mx = np.nansum(np.where(mask, rx, 0.0), axis=0) / safe_count
    my = np.nansum(np.where(mask, ry, 0.0), axis=0) / safe_count
    dx = np.where(mask, rx - mx, 0.0)
    dy = np.where(mask, ry - my, 0.0)
    denominator = np.sqrt((dx * dx).sum(axis=0) * (dy * dy).sum(axis=0))
    result = np.divide(
        (dx * dy).sum(axis=0),
        denominator,
        out=np.full(x.shape[1], np.nan),
        where=(count >= 3) & (denominator > 0),
    )
    return result


def timestamp_rank_correlations(
    calendar_index: np.ndarray,
    features: np.ndarray,
    score: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return timestamp ids and score-exposure/factor-payoff matrices."""
    keys = np.asarray(calendar_index)
    order = np.argsort(keys, kind="stable")
    keys, x = keys[order], np.asarray(features)[order]
    score, target = np.asarray(score)[order], np.asarray(target)[order]
    unique, starts = np.unique(keys, return_index=True)
    stops = np.r_[starts[1:], len(keys)]
    exposure = np.full((len(unique), x.shape[1]), np.nan, dtype=np.float32)
    payoff = np.full_like(exposure, np.nan)
    for position, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        exposure[position] = _rank_corr_columns(x[start:stop], score[start:stop])
        payoff[position] = _rank_corr_columns(x[start:stop], target[start:stop])
    return unique, exposure, payoff


def aggregate_correlation_matrix(
    values: np.ndarray, feature_names: list[str]
) -> pd.DataFrame:
    matrix = np.asarray(values, dtype=np.float64)
    return pd.DataFrame(
        {
            "feature": feature_names,
            "mean": np.nanmean(matrix, axis=0),
            "median": np.nanmedian(matrix, axis=0),
            "std": np.nanstd(matrix, axis=0, ddof=1),
            "positive_ratio": np.nanmean(matrix > 0, axis=0),
            "timestamps": np.isfinite(matrix).sum(axis=0),
        }
    )


def rank_ic(score: np.ndarray, target: np.ndarray) -> float:
    result = _rank_corr_columns(np.asarray(score)[:, None], np.asarray(target))
    return float(result[0])


def equal_timestamp_mean(values: pd.Series, timestamps: pd.Series) -> float:
    frame = pd.DataFrame({"value": values, "timestamp": timestamps}).dropna()
    return float(frame.groupby("timestamp", sort=False)["value"].mean().mean())


def sector_neutralize(
    values: np.ndarray, calendar_index: np.ndarray, industry_id: np.ndarray
) -> np.ndarray:
    frame = pd.DataFrame(
        {
            "value": values,
            "calendar_index": calendar_index,
            "industry_id": industry_id,
        }
    )
    valid_sector = frame["industry_id"] > 0
    means = (
        frame.loc[valid_sector]
        .groupby(["calendar_index", "industry_id"], sort=False)["value"]
        .transform("mean")
    )
    result = np.full(len(frame), np.nan, dtype=np.float64)
    result[valid_sector] = (
        frame.loc[valid_sector, "value"].to_numpy() - means.to_numpy()
    )
    return result


def cross_sectional_rank_ic_by_time(
    score: np.ndarray, target: np.ndarray, calendar_index: np.ndarray
) -> pd.Series:
    frame = pd.DataFrame(
        {"score": score, "target": target, "calendar_index": calendar_index}
    ).dropna()
    values: dict[int, float] = {}
    for key, group in frame.groupby("calendar_index", sort=True):
        values[int(key)] = rank_ic(
            group["score"].to_numpy(), group["target"].to_numpy()
        )
    return pd.Series(values, dtype=np.float64)


__all__ = [
    "CHANGE_WINDOWS",
    "CORE_HORIZONS_FORENSIC",
    "HORIZONS_FORENSIC",
    "PAST_WINDOWS",
    "SUMMARY_WINDOWS",
    "CourageStrictV2ForensicError",
    "aggregate_correlation_matrix",
    "assert_before_reserved_boundary",
    "assign_score_groups",
    "cross_sectional_rank_ic_by_time",
    "exact_compound_return_at",
    "exact_rolling_at",
    "sector_neutralize",
    "sha256_file",
    "timestamp_rank_correlations",
]
