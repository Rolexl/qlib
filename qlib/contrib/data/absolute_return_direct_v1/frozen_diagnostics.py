"""Frozen cross-sectional diagnostics for Courage Strict V1.

The functions in this module only evaluate already produced predictions.  They
never fit a scaler, construct an optimizer, or select a checkpoint.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from qlib.contrib.data.absolute_return_direct_v1.dataset import CourageStrictV1TorchDataset
from qlib.contrib.data.absolute_return_direct_v1.evaluate import load_targets
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import HORIZONS_V1


class CourageStrictFrozenDiagnosticError(RuntimeError):
    """Raised when frozen predictions cannot be matched to their population."""


def expected_prediction_index(raw: CourageStrictV1TorchDataset) -> pd.MultiIndex:
    """Return the only permitted prediction order for a raw Dataset segment."""
    return pd.MultiIndex.from_arrays(
        [
            raw.provider.calendar[raw.ends],
            np.asarray(raw.provider.qlib_symbols)[raw.symbol_positions],
        ],
        names=["datetime", "instrument"],
    )


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def _pearson(frame: pd.DataFrame) -> float:
    return float(frame["prediction"].corr(frame["target"], method="pearson"))


def _spearman(frame: pd.DataFrame) -> float:
    return float(frame["prediction"].corr(frame["target"], method="spearman"))


def _timestamp_deciles(frame: pd.DataFrame) -> pd.DataFrame:
    """Assign deterministic low-to-high prediction deciles inside a timestamp."""
    copy = frame.copy()
    # ``first`` makes deciles complete even if a degenerate prediction vector
    # contains ties.  Input order is frozen by the exact MultiIndex check.
    ordinal = copy["prediction"].rank(method="first")
    copy["decile"] = np.ceil(ordinal * 10 / len(copy)).astype(np.int8)
    return copy


def _add_deciles(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic deciles independently to every signal timestamp."""
    copy = frame.copy()
    ordinal = copy.groupby("timestamp", sort=False)["prediction"].rank(method="first")
    count = copy.groupby("timestamp", sort=False)["prediction"].transform("size")
    copy["decile"] = np.ceil(ordinal * 10 / count).astype(np.int8)
    return copy


def _block_metrics(frame: pd.DataFrame, key: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for block, group in frame.groupby(key, sort=True):
        deciled = _add_deciles(group)
        bucket = deciled.groupby(["timestamp", "decile"], sort=False)["target"].mean()
        pivot = bucket.unstack("decile")
        spread = pivot[10] - pivot[1]
        records.append(
            {
                "block": str(block),
                "rows": len(group),
                "timestamps": int(group["timestamp"].nunique()),
                "pearson_ic": _finite(_pearson(group)),
                "rank_ic": _finite(_spearman(group)),
                "top_bottom_spread": _finite(float(spread.mean())),
            }
        )
    return records


def _summary(values: pd.Series) -> dict[str, float | int | None]:
    observed = pd.to_numeric(values, errors="coerce").dropna()
    if observed.empty:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std_ddof1": None,
            "icir": None,
            "positive_ratio": None,
            "p25": None,
            "p75": None,
            "min": None,
            "max": None,
        }
    std = float(observed.std(ddof=1)) if len(observed) > 1 else math.nan
    mean = float(observed.mean())
    return {
        "count": len(observed),
        "mean": mean,
        "median": float(observed.median()),
        "std_ddof1": _finite(std),
        "icir": _finite(mean / std) if std else None,
        "positive_ratio": float((observed > 0).mean()),
        "p25": float(observed.quantile(0.25)),
        "p75": float(observed.quantile(0.75)),
        "min": float(observed.min()),
        "max": float(observed.max()),
    }


def frozen_cross_sectional_diagnostics(
    *, raw: CourageStrictV1TorchDataset, predictions: pd.DataFrame, role: str
) -> dict[str, Any]:
    """Compute date/block/decile diagnostics for an immutable prediction file."""
    expected_columns = [f"prediction_{horizon}" for horizon in HORIZONS_V1]
    if list(predictions.columns) != expected_columns:
        raise CourageStrictFrozenDiagnosticError("prediction head order drift")
    if not predictions.index.equals(expected_prediction_index(raw)):
        raise CourageStrictFrozenDiagnosticError("prediction MultiIndex drift")
    targets, masks, calendar_indices = load_targets(raw)
    timestamps = pd.DatetimeIndex(raw.provider.calendar[calendar_indices])
    result: dict[str, Any] = {
        "schema_version": "courage_strict_v1_frozen_diagnostics_v1",
        "role": role,
        "rows": len(raw),
        "date_range": [str(timestamps.min()), str(timestamps.max())],
        "bias_definition": "mean(prediction - target)",
        "horizons": {},
    }
    prediction_values = predictions.to_numpy(dtype=np.float64)
    for head, horizon in enumerate(HORIZONS_V1):
        valid = masks[:, head]
        frame = pd.DataFrame(
            {
                "timestamp": timestamps[valid],
                "target": targets[valid, head].astype(np.float64),
                "prediction": prediction_values[valid, head],
            }
        )
        if (
            frame.empty
            or not np.isfinite(frame[["target", "prediction"]].to_numpy()).all()
        ):
            raise CourageStrictFrozenDiagnosticError(
                f"invalid horizon values: {horizon}"
            )
        frame["date"] = frame["timestamp"].dt.normalize()
        frame["half"] = np.where(
            frame["date"].dt.day <= 15, "first_half", "second_half"
        )
        frame["week"] = frame["date"].dt.to_period("W-FRI").astype(str)
        deciled = _add_deciles(frame)
        decile_mean = deciled.groupby("decile", sort=True)["target"].mean()
        decile_median = deciled.groupby("decile", sort=True)["target"].median()
        decile_index = np.arange(1, 11, dtype=np.float64)
        monotonicity = pd.Series(decile_index).corr(
            pd.Series(decile_mean.reindex(range(1, 11)).to_numpy()), method="spearman"
        )
        daily = _block_metrics(frame, "date")
        weekly = _block_metrics(frame, "week")
        halves = _block_metrics(frame, "half")
        daily_frame = pd.DataFrame(daily)
        top_bottom = daily_frame["top_bottom_spread"]
        result["horizons"][str(horizon)] = {
            "rows": len(frame),
            "prediction_distribution": {
                "mean": float(frame.prediction.mean()),
                "std": float(frame.prediction.std(ddof=0)),
                **{
                    f"p{int(q * 100):02d}": float(frame.prediction.quantile(q))
                    for q in (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
                },
            },
            "target_distribution": {
                "mean": float(frame.target.mean()),
                "std": float(frame.target.std(ddof=0)),
                **{
                    f"p{int(q * 100):02d}": float(frame.target.quantile(q))
                    for q in (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
                },
            },
            "bias_prediction_minus_target": float(
                (frame.prediction - frame.target).mean()
            ),
            "daily_pearson": _summary(daily_frame["pearson_ic"]),
            "daily_rank_ic": _summary(daily_frame["rank_ic"]),
            "daily_top_bottom": _summary(top_bottom),
            "deciles": {
                "mean_return": {
                    f"D{index}": float(decile_mean.loc[index]) for index in range(1, 11)
                },
                "median_return": {
                    f"D{index}": float(decile_median.loc[index])
                    for index in range(1, 11)
                },
                "D10_minus_D1": float(decile_mean.loc[10] - decile_mean.loc[1]),
                "monotonicity_spearman": _finite(float(monotonicity)),
            },
            "daily": daily,
            "weekly": weekly,
            "halves": halves,
        }
    return result


__all__ = [
    "CourageStrictFrozenDiagnosticError",
    "expected_prediction_index",
    "frozen_cross_sectional_diagnostics",
]
