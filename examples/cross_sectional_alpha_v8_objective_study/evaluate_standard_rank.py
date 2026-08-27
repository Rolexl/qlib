#!/usr/bin/env python3
"""Post-terminal V8A--V8D evaluation under the repository Rank standard.

This program never trains a model or selects a checkpoint.  It only reads the
already frozen January/February/March prediction populations, verifies exact
identity alignment, and derives date-weighted ranking, tail, direction, point,
exposure and same-population Ridge-comparison metrics.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from qlib.contrib.data.cross_sectional_alpha_v7_pit20_5_10_mid80_120m.provider import (
    V7HybridProvider,
)


ROOT = Path(__file__).resolve().parents[2]
OUT = (
    ROOT
    / "artifacts/cross_sectional_alpha_v8_objective_study/standard_rank_evaluation_v1"
)
DOC = ROOT / "docs/cross_sectional_alpha_v8_objective_study"
STANDARD = ROOT / "docs/CROSS_SECTIONAL_RANK_EVALUATION_STANDARD.md"
CONTRACT = (
    ROOT
    / "examples/cross_sectional_evaluation_standard/rank_evaluation_contract_v1.json"
)
MATERIALIZATION_CONFIG = (
    ROOT
    / "examples/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/materialization_config.json"
)
REFERENCE_PATH = (
    ROOT
    / "data/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/materialization_v1/references_120m.parquet"
)
RANK_RIDGE = (
    ROOT
    / "artifacts/cross_sectional_alpha_v8a_rank_target_120m/run_v1/comparators/rank_ridge"
)
RETURN_RIDGE = (
    ROOT
    / "artifacts/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/run_v1/comparators/ridge"
)
SCALERS = (
    ROOT
    / "artifacts/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/run_v1/preparation/train_scalers.json"
)

MODELS = {
    "V8A": {
        "experiment_id": "cross_sectional_alpha_v8a_rank_target_120m",
        "objective": "percentile Huber + 0.1 return Huber",
        "root": ROOT
        / "artifacts/cross_sectional_alpha_v8a_rank_target_120m/run_v1/training_120m",
    },
    "V8B": {
        "experiment_id": "cross_sectional_alpha_v8b_listwise_120m",
        "objective": "Listwise CE + 0.1 return Huber",
        "root": ROOT
        / "artifacts/cross_sectional_alpha_v8b_listwise_120m/run_v1/training_120m",
    },
    "V8C": {
        "experiment_id": "cross_sectional_alpha_v8c_softrank_120m",
        "objective": "Soft-Spearman + 0.1 return Huber",
        "root": ROOT
        / "artifacts/cross_sectional_alpha_v8c_softrank_120m/run_v1/training_120m",
    },
    "V8D": {
        "experiment_id": "cross_sectional_alpha_v8d_lambdarank_120m",
        "objective": "LambdaRank NDCG@20% + 0.1 return Huber",
        "root": ROOT
        / "artifacts/cross_sectional_alpha_v8d_lambdarank_120m/run_v1/training_120m",
    },
}
SEGMENTS = ("select_valid", "february", "march")
SEGMENT_LABELS = {
    "select_valid": "January Select-valid",
    "february": "February Development",
    "march": "March Development",
}
BOOTSTRAP = {
    "method": "circular_moving_block",
    "block_length": 5,
    "replicates": 5000,
    "seed": 20260827,
}
ENDPOINT_FEATURES = (
    "stock_ret_5",
    "stock_realized_vol_20",
    "daily_vol_20",
    "daily_ma20_bias",
)
IDENTITY = ("calendar_index", "symbol_position")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite(value: Any) -> float | None:
    result = float(value)
    return result if np.isfinite(result) else None


def circular_block_bootstrap(
    values: Iterable[float], *, seed: int, block_length: int = 5, replicates: int = 5000
) -> dict[str, float | int | str | None]:
    array = np.asarray(tuple(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return {
            "method": "circular_moving_block",
            "dates": 0,
            "mean": None,
            "one_sided_lower_95": None,
            "two_sided_lower_95": None,
            "two_sided_upper_95": None,
            "probability_positive": None,
        }
    effective = min(int(block_length), len(array))
    blocks = math.ceil(len(array) / effective)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(array), size=(replicates, blocks))
    offsets = np.arange(effective, dtype=np.int64)[None, None, :]
    indices = (starts[:, :, None] + offsets) % len(array)
    draws = array[indices.reshape(replicates, -1)[:, : len(array)]].mean(axis=1)
    return {
        "method": "circular_moving_block",
        "dates": int(len(array)),
        "mean": float(array.mean()),
        "one_sided_lower_95": float(np.quantile(draws, 0.05)),
        "two_sided_lower_95": float(np.quantile(draws, 0.025)),
        "two_sided_upper_95": float(np.quantile(draws, 0.975)),
        "probability_positive": float((draws > 0).mean()),
    }


def safe_corr(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    finite_mask = np.isfinite(left) & np.isfinite(right)
    left = left[finite_mask]
    right = right[finite_mask]
    if len(left) < 2 or np.std(left) <= 0 or np.std(right) <= 0:
        return math.nan
    return float(np.corrcoef(left, right)[0, 1])


def binary_metrics(truth: np.ndarray, score: np.ndarray) -> dict[str, float]:
    truth = np.asarray(truth, dtype=bool)
    score = np.asarray(score, dtype=np.float64)
    predicted = score > 0.5
    if not len(truth):
        return {name: math.nan for name in ("acc", "bacc", "auc", "mcc", "precision_up", "recall_up", "precision_down", "recall_down", "predicted_up_rate")}
    auc = float(roc_auc_score(truth, score)) if np.unique(truth).size == 2 else math.nan
    return {
        "acc": float(accuracy_score(truth, predicted)),
        "bacc": float(balanced_accuracy_score(truth, predicted)),
        "auc": auc,
        "mcc": float(matthews_corrcoef(truth, predicted)),
        "precision_up": float(precision_score(truth, predicted, zero_division=0)),
        "recall_up": float(recall_score(truth, predicted, zero_division=0)),
        "precision_down": float(
            precision_score(~truth, ~predicted, zero_division=0)
        ),
        "recall_down": float(recall_score(~truth, ~predicted, zero_division=0)),
        "predicted_up_rate": float(predicted.mean()),
    }


def point_metrics(
    target: np.ndarray, prediction: np.ndarray, *, huber_delta: float
) -> dict[str, Any]:
    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if target.shape != prediction.shape or not len(target):
        raise RuntimeError("point metric shape mismatch")
    if not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise RuntimeError("point metric contains non-finite values")
    error = prediction - target
    absolute = np.abs(error)
    huber = np.where(
        absolute <= huber_delta,
        0.5 * np.square(error),
        huber_delta * (absolute - 0.5 * huber_delta),
    )
    truth = target > 0
    predicted_direction = prediction > 0
    direction = {
        "acc": float(accuracy_score(truth, predicted_direction)),
        "bacc": float(balanced_accuracy_score(truth, predicted_direction)),
        "auc": float(roc_auc_score(truth, prediction))
        if np.unique(truth).size == 2
        else math.nan,
        "mcc": float(matthews_corrcoef(truth, predicted_direction)),
        "precision_up": float(
            precision_score(truth, predicted_direction, zero_division=0)
        ),
        "recall_up": float(recall_score(truth, predicted_direction, zero_division=0)),
        "precision_down": float(
            precision_score(~truth, ~predicted_direction, zero_division=0)
        ),
        "recall_down": float(
            recall_score(~truth, ~predicted_direction, zero_division=0)
        ),
        "predicted_up_rate": float(predicted_direction.mean()),
    }
    quantiles = (0.01, 0.10, 0.50, 0.90, 0.99)
    result: dict[str, Any] = {
        "rows": int(len(target)),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "mae": float(absolute.mean()),
        "huber": float(huber.mean()),
        "huber_delta": float(huber_delta),
        "bias": float(error.mean()),
        "pearson": safe_corr(prediction, target),
        "spearman": float(spearmanr(prediction, target).statistic)
        if np.ptp(prediction) > 0
        else math.nan,
        "target_mean": float(target.mean()),
        "target_std": float(target.std(ddof=0)),
        "target_up_rate": float((target > 0).mean()),
        "prediction_mean": float(prediction.mean()),
        "prediction_std": float(prediction.std(ddof=0)),
        "prediction_up_rate": float((prediction > 0).mean()),
    }
    for quantile, label in zip(quantiles, ("p01", "p10", "p50", "p90", "p99"), strict=True):
        result[f"target_{label}"] = float(np.quantile(target, quantile))
        result[f"prediction_{label}"] = float(np.quantile(prediction, quantile))
    result.update({f"direction_{key}": value for key, value in direction.items()})
    return result


def validate_prediction_population(frame: pd.DataFrame, *, model: str, segment: str) -> None:
    required = {
        *IDENTITY,
        "date",
        "prediction",
        "target",
        "raw_target",
        "signal_population_member",
        "price_outcome_observed",
        "execution_state",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"{model}/{segment} prediction schema missing {missing}")
    if frame.empty or frame.duplicated(list(IDENTITY)).any():
        raise RuntimeError(f"{model}/{segment} population empty or duplicate")
    if frame["signal_population_member"].ne(True).any():
        raise RuntimeError(f"{model}/{segment} contains non-PIT member")
    if not np.isfinite(frame["prediction"].to_numpy(dtype=np.float64)).all():
        raise RuntimeError(f"{model}/{segment} non-finite score")
    observed = frame["price_outcome_observed"].to_numpy(dtype=bool)
    if not observed.any() or not np.isfinite(
        frame.loc[observed, "target"].to_numpy(dtype=np.float64)
    ).all():
        raise RuntimeError(f"{model}/{segment} observed target invalid")
    if pd.to_datetime(frame["date"]).max() >= pd.Timestamp("2026-04-01"):
        raise RuntimeError(f"{model}/{segment} crossed April boundary")


def assert_same_identity(left: pd.DataFrame, right: pd.DataFrame, *, context: str) -> None:
    if len(left) != len(right):
        raise RuntimeError(f"{context}: population length mismatch")
    for name in IDENTITY:
        if not np.array_equal(left[name].to_numpy(), right[name].to_numpy()):
            raise RuntimeError(f"{context}: identity mismatch in {name}")
    for name in ("target", "price_outcome_observed"):
        if name == "target":
            left_values = left[name].to_numpy(dtype=np.float64)
            right_values = right[name].to_numpy(dtype=np.float64)
            if not np.allclose(left_values, right_values, equal_nan=True, atol=0, rtol=0):
                raise RuntimeError(f"{context}: target mismatch")
        elif not np.array_equal(left[name].to_numpy(), right[name].to_numpy()):
            raise RuntimeError(f"{context}: outcome mask mismatch")


def signal_rank_evaluation(
    frame: pd.DataFrame, *, model: str, segment: str, seed: int
) -> tuple[
    dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    validate_prediction_population(frame, model=model, segment=segment)
    work = frame.copy()
    work["score_pct"] = work.groupby("calendar_index", sort=False)["prediction"].rank(
        method="average", pct=True
    )
    observed = work.loc[work["price_outcome_observed"].astype(bool)].copy()
    observed["target_pct"] = observed.groupby("calendar_index", sort=False)["target"].rank(
        method="average", pct=True
    )
    observed["score_decile"] = (
        np.ceil(observed["score_pct"] * 10).clip(1, 10).astype(np.int8)
    )

    signal_rows: list[dict[str, Any]] = []
    decile_signal_rows: list[dict[str, Any]] = []
    for calendar_index, full_value in work.groupby("calendar_index", sort=False):
        value = observed.loc[observed["calendar_index"].eq(calendar_index)]
        date = str(full_value["date"].iloc[0])
        score_pct = value["score_pct"].to_numpy(dtype=np.float64)
        target_pct = value["target_pct"].to_numpy(dtype=np.float64)
        direction = binary_metrics(target_pct > 0.5, score_pct)
        row: dict[str, Any] = {
            "model": model,
            "segment": segment,
            "calendar_index": int(calendar_index),
            "date": date,
            "population_rows": int(len(full_value)),
            "observed_rows": int(len(value)),
            "outcome_coverage": float(len(value) / len(full_value)),
            "rank_ic": safe_corr(score_pct, target_pct),
            "pearson_ic": safe_corr(
                value["prediction"].to_numpy(dtype=np.float64),
                value["target"].to_numpy(dtype=np.float64),
            ),
            "score_std": float(full_value["prediction"].std(ddof=0)),
            **{f"rank_{key}": metric for key, metric in direction.items()},
        }
        for bucket, membership in {
            "top10": full_value["score_pct"] > 0.9,
            "top20": full_value["score_pct"] > 0.8,
            "middle": full_value["score_pct"].between(0.4, 0.6, inclusive="both"),
            "bottom10": full_value["score_pct"] <= 0.1,
        }.items():
            full_ids = full_value.loc[membership, list(IDENTITY)]
            selected = value.merge(full_ids, on=list(IDENTITY), how="inner")
            row[f"{bucket}_population_rows"] = int(len(full_ids))
            row[f"{bucket}_observed_rows"] = int(len(selected))
            row[f"{bucket}_coverage"] = (
                float(len(selected) / len(full_ids)) if len(full_ids) else math.nan
            )
            row[f"{bucket}_target"] = (
                float(selected["target"].mean()) if len(selected) else math.nan
            )
            if bucket in ("top10", "top20"):
                proportion = 0.1 if bucket == "top10" else 0.2
                winner = selected["target_pct"] > 1.0 - proportion
                loser = selected["target_pct"] <= proportion
                row[f"{bucket}_winner_lift"] = (
                    float(winner.mean() / proportion) if len(selected) else math.nan
                )
                row[f"{bucket}_loser_lift"] = (
                    float(loser.mean() / proportion) if len(selected) else math.nan
                )
                row[f"{bucket}_net_direction_lift"] = (
                    row[f"{bucket}_winner_lift"] - row[f"{bucket}_loser_lift"]
                )
        row["top10_minus_middle"] = row["top10_target"] - row["middle_target"]
        row["top20_minus_middle"] = row["top20_target"] - row["middle_target"]
        decile_means: list[float] = []
        for decile in range(1, 11):
            decile_full = full_value.loc[
                np.ceil(full_value["score_pct"] * 10).clip(1, 10).eq(decile),
                list(IDENTITY),
            ]
            decile_value = value.merge(decile_full, on=list(IDENTITY), how="inner")
            target_mean = (
                float(decile_value["target"].mean()) if len(decile_value) else math.nan
            )
            decile_means.append(target_mean)
            decile_signal_rows.append(
                {
                    "model": model,
                    "segment": segment,
                    "calendar_index": int(calendar_index),
                    "date": date,
                    "decile": decile,
                    "population_rows": int(len(decile_full)),
                    "observed_rows": int(len(decile_value)),
                    "coverage": float(len(decile_value) / len(decile_full))
                    if len(decile_full)
                    else math.nan,
                    "target": target_mean,
                }
            )
        row["d10_minus_d1"] = decile_means[-1] - decile_means[0]
        row["decile_monotonicity"] = safe_corr(
            np.arange(1, 11, dtype=np.float64), np.asarray(decile_means)
        )
        signal_rows.append(row)

    signal = pd.DataFrame(signal_rows)
    daily = signal.groupby(["model", "segment", "date"], sort=True).mean(
        numeric_only=True
    ).reset_index()
    decile_signal = pd.DataFrame(decile_signal_rows)
    decile_daily = decile_signal.groupby(
        ["model", "segment", "date", "decile"], sort=True
    ).mean(numeric_only=True).reset_index()

    rank_values = daily["rank_ic"].dropna().to_numpy(dtype=np.float64)
    dates = sorted(daily["date"].unique())
    block_rows: list[dict[str, Any]] = []
    block_ics: list[float] = []
    for number, block_dates in enumerate(np.array_split(np.asarray(dates), 4), start=1):
        block = daily.loc[daily["date"].isin(block_dates)]
        rank_ic = float(block["rank_ic"].mean()) if len(block) else math.nan
        block_ics.append(rank_ic)
        block_rows.append(
            {
                "model": model,
                "segment": segment,
                "block": number,
                "start_date": str(block_dates[0]) if len(block_dates) else None,
                "end_date": str(block_dates[-1]) if len(block_dates) else None,
                "dates": int(len(block_dates)),
                "rank_ic": rank_ic,
                "top10_minus_middle": finite(block["top10_minus_middle"].mean()),
                "top20_minus_middle": finite(block["top20_minus_middle"].mean()),
            }
        )
    block_array = np.asarray(block_ics, dtype=np.float64)
    block_median = float(np.nanmedian(block_array))
    block_mad = float(np.nanmedian(np.abs(block_array - block_median)))
    rank_bootstrap = circular_block_bootstrap(rank_values, seed=seed)
    summary = {
        "model": model,
        "segment": segment,
        "sessions": int(len(daily)),
        "signal_timestamps": int(len(signal)),
        "full_pit_rows": int(signal["population_rows"].sum()),
        "population_size_mean": float(signal["population_rows"].mean()),
        "population_size_p10": float(signal["population_rows"].quantile(0.10)),
        "population_size_p50": float(signal["population_rows"].quantile(0.50)),
        "population_size_p90": float(signal["population_rows"].quantile(0.90)),
        "population_size_min": int(signal["population_rows"].min()),
        "population_size_max": int(signal["population_rows"].max()),
        "outcome_coverage": float(signal["outcome_coverage"].mean()),
        "daily_rank_ic_mean": float(rank_values.mean()),
        "daily_rank_ic_median": float(np.median(rank_values)),
        "daily_rank_ic_std": float(rank_values.std(ddof=1)),
        "daily_icir_unannualized": float(rank_values.mean() / rank_values.std(ddof=1)),
        "positive_rank_ic_days": int((rank_values > 0).sum()),
        "positive_rank_ic_day_rate": float((rank_values > 0).mean()),
        "rank_ic_block_lower_95": rank_bootstrap["one_sided_lower_95"],
        "rank_ic_block_two_sided_lower_95": rank_bootstrap["two_sided_lower_95"],
        "rank_ic_block_two_sided_upper_95": rank_bootstrap["two_sided_upper_95"],
        "positive_contiguous_rank_blocks": int((block_array > 0).sum()),
        "robust_rank_score_median_minus_0p5_mad": block_median - 0.5 * block_mad,
        "pearson_ic": finite(daily["pearson_ic"].mean()),
        "score_std": finite(daily["score_std"].mean()),
    }
    for name in (
        "top10_target",
        "top20_target",
        "middle_target",
        "bottom10_target",
        "top10_minus_middle",
        "top20_minus_middle",
        "d10_minus_d1",
        "decile_monotonicity",
        "top10_winner_lift",
        "top10_loser_lift",
        "top10_net_direction_lift",
        "top20_winner_lift",
        "top20_loser_lift",
        "top20_net_direction_lift",
        "top10_coverage",
        "top20_coverage",
        "middle_coverage",
        "bottom10_coverage",
    ):
        summary[name] = finite(daily[name].mean())
    summary["top10_empty_signal_rate"] = float(
        (signal["top10_observed_rows"] == 0).mean()
    )
    summary["top20_empty_signal_rate"] = float(
        (signal["top20_observed_rows"] == 0).mean()
    )
    summary["top10_low_coverage_signal_rate_lt_0p8"] = float(
        (signal["top10_coverage"] < 0.8).mean()
    )
    summary["top20_low_coverage_signal_rate_lt_0p8"] = float(
        (signal["top20_coverage"] < 0.8).mean()
    )
    for name in ("top10_minus_middle", "top20_minus_middle", "d10_minus_d1"):
        bootstrap = circular_block_bootstrap(
            daily[name].to_numpy(dtype=np.float64), seed=seed + len(name)
        )
        summary[f"{name}_block_lower_95"] = bootstrap["one_sided_lower_95"]
        summary[f"{name}_block_two_sided_lower_95"] = bootstrap[
            "two_sided_lower_95"
        ]
        summary[f"{name}_block_two_sided_upper_95"] = bootstrap[
            "two_sided_upper_95"
        ]
    direction_columns = [name for name in daily if name.startswith("rank_")]
    direction_summary = {
        "model": model,
        "segment": segment,
        **{name: finite(daily[name].mean()) for name in direction_columns},
    }
    decile_summary_rows: list[dict[str, Any]] = []
    for decile, value in decile_daily.groupby("decile", sort=True):
        bootstrap = circular_block_bootstrap(
            value["target"].to_numpy(dtype=np.float64), seed=seed + int(decile)
        )
        decile_summary_rows.append(
            {
                "model": model,
                "segment": segment,
                "decile": int(decile),
                "target": float(value["target"].mean()),
                "target_bp": float(value["target"].mean() * 10000),
                "coverage": float(value["coverage"].mean()),
                "block_lower_95": bootstrap["one_sided_lower_95"],
                "block_two_sided_lower_95": bootstrap["two_sided_lower_95"],
                "block_two_sided_upper_95": bootstrap["two_sided_upper_95"],
            }
        )
    return (
        summary,
        signal,
        daily,
        pd.DataFrame(block_rows),
        pd.DataFrame(decile_summary_rows),
        pd.DataFrame([direction_summary]),
    )


def build_provider() -> V7HybridProvider:
    config = json.loads(MATERIALIZATION_CONFIG.read_text(encoding="utf-8"))
    membership = pd.read_parquet(
        ROOT / config["roots"]["audit"] / "provider_membership_daily.parquet",
        columns=["instrument"],
    )
    symbols = sorted(membership["instrument"].astype(str).unique())
    return V7HybridProvider(
        root=ROOT,
        symbols=symbols,
        base_catalog_sha256=config["provider"]["base_catalog_sha256"],
        supplement_root=ROOT / config["roots"]["supplement"],
    )


def endpoint_features(
    population: pd.DataFrame, provider: V7HybridProvider
) -> pd.DataFrame:
    result = population.loc[:, list(IDENTITY)].copy()
    positions = result["symbol_position"].to_numpy(dtype=np.int64)
    offsets = result["calendar_index"].to_numpy(dtype=np.int64)
    for feature in ENDPOINT_FEATURES:
        values = np.full(len(result), np.nan, dtype=np.float32)
        usable = np.zeros(len(result), dtype=bool)
        for position in np.unique(positions):
            indices = np.flatnonzero(positions == position)
            feature_values = np.asarray(provider.array(int(position), feature)[offsets[indices]], dtype=np.float32)
            available = np.asarray(
                provider.array(int(position), f"{feature}__available")[offsets[indices]] > 0.5,
                dtype=bool,
            )
            missing = np.asarray(
                provider.array(int(position), f"{feature}__data_missing")[offsets[indices]] > 0.5,
                dtype=bool,
            )
            valid = available & ~missing & np.isfinite(feature_values)
            values[indices] = np.where(valid, feature_values, np.nan)
            usable[indices] = valid
        result[feature] = values
        result[f"{feature}__usable"] = usable
    return result


def score_exposures(
    frame: pd.DataFrame, features: pd.DataFrame, *, model: str, segment: str, seed: int
) -> pd.DataFrame:
    work = frame.loc[:, [*IDENTITY, "date", "prediction", "turnover_t1", "market_cap_log"]].merge(
        features, on=list(IDENTITY), how="left", validate="one_to_one"
    )
    rows: list[dict[str, Any]] = []
    for feature in (
        "turnover_t1",
        "market_cap_log",
        "stock_realized_vol_20",
        "daily_vol_20",
        "daily_ma20_bias",
    ):
        signal_rows: list[dict[str, Any]] = []
        for calendar_index, value in work.groupby("calendar_index", sort=False):
            finite_mask = np.isfinite(value[feature].to_numpy(dtype=np.float64))
            correlation = (
                float(
                    spearmanr(
                        value.loc[finite_mask, "prediction"],
                        value.loc[finite_mask, feature],
                    ).statistic
                )
                if finite_mask.sum() >= 3
                else math.nan
            )
            signal_rows.append(
                {
                    "date": str(value["date"].iloc[0]),
                    "correlation": correlation,
                    "usable_rate": float(finite_mask.mean()),
                }
            )
        daily = pd.DataFrame(signal_rows).groupby("date", sort=True).mean().reset_index()
        bootstrap = circular_block_bootstrap(
            daily["correlation"].to_numpy(dtype=np.float64), seed=seed + len(feature)
        )
        rows.append(
            {
                "model": model,
                "segment": segment,
                "feature": feature,
                "score_spearman_exposure": float(daily["correlation"].mean()),
                "exposure_std_across_dates": float(daily["correlation"].std(ddof=1)),
                "block_lower_95": bootstrap["one_sided_lower_95"],
                "block_two_sided_lower_95": bootstrap["two_sided_lower_95"],
                "block_two_sided_upper_95": bootstrap["two_sided_upper_95"],
                "usable_rate": float(daily["usable_rate"].mean()),
            }
        )
    return pd.DataFrame(rows)


def grouped_diagnostics(
    frame: pd.DataFrame, features: pd.DataFrame, *, model: str, segment: str
) -> pd.DataFrame:
    work = frame.merge(features, on=list(IDENTITY), how="left", validate="one_to_one")
    work["score_pct"] = work.groupby("calendar_index", sort=False)["prediction"].rank(pct=True)
    work = work.loc[work["price_outcome_observed"].astype(bool)].copy()
    work["target_pct"] = work.groupby("calendar_index", sort=False)["target"].rank(pct=True)
    for source, target in (
        ("turnover_t1", "turnover_quintile"),
        ("market_cap_log", "market_cap_quintile"),
        ("daily_vol_20", "daily_vol_quintile"),
    ):
        percentile = work.groupby("calendar_index", sort=False)[source].rank(
            pct=True, na_option="keep"
        )
        work[target] = np.ceil(percentile * 5).clip(1, 5).astype("Int64")
    group_specs = {
        "minute_slot": "minute_slot",
        "industry_id": "industry_id",
        "turnover_quintile": "turnover_quintile",
        "market_cap_quintile": "market_cap_quintile",
        "daily_vol_quintile": "daily_vol_quintile",
    }
    rows: list[dict[str, Any]] = []
    for group_type, column in group_specs.items():
        for group_value, value in work.dropna(subset=[column]).groupby(column, sort=True):
            direction = binary_metrics(
                value["target_pct"].to_numpy(dtype=np.float64) > 0.5,
                value["score_pct"].to_numpy(dtype=np.float64),
            )
            rows.append(
                {
                    "model": model,
                    "segment": segment,
                    "group_type": group_type,
                    "group_value": str(group_value),
                    "aggregation": "pooled_observed_rows_diagnostic_not_primary_verdict",
                    "rows": int(len(value)),
                    "sessions": int(value["date"].nunique()),
                    "rank_ic": safe_corr(
                        value["score_pct"].to_numpy(dtype=np.float64),
                        value["target_pct"].to_numpy(dtype=np.float64),
                    ),
                    "target_mean": float(value["target"].mean()),
                    **direction,
                }
            )
    return pd.DataFrame(rows)


def rank_ridge_comparison(
    candidate: pd.DataFrame,
    ridge: pd.DataFrame,
    candidate_daily: pd.DataFrame,
    ridge_daily: pd.DataFrame,
    *,
    model: str,
    segment: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    assert_same_identity(candidate, ridge, context=f"{model}/{segment}/Rank-Ridge")
    paired_rows: list[dict[str, Any]] = []
    merged_daily = candidate_daily.merge(
        ridge_daily,
        on=["segment", "date"],
        suffixes=("_candidate", "_ridge"),
        validate="one_to_one",
    )
    for metric in ("rank_ic", "top10_minus_middle", "top20_minus_middle"):
        delta = (
            merged_daily[f"{metric}_candidate"] - merged_daily[f"{metric}_ridge"]
        ).to_numpy(dtype=np.float64)
        bootstrap = circular_block_bootstrap(delta, seed=seed + len(metric))
        paired_rows.append(
            {
                "model": model,
                "segment": segment,
                "comparator": "same_population_train_only_rank_ridge",
                "metric": metric,
                "mean_delta": float(np.mean(delta)),
                "candidate_win_day_rate": float((delta > 0).mean()),
                **bootstrap,
            }
        )

    candidate_score = candidate.groupby("calendar_index", sort=False)["prediction"].rank(pct=True)
    ridge_score = ridge.groupby("calendar_index", sort=False)["prediction"].rank(pct=True)
    relationship_rows: list[dict[str, Any]] = []
    work = pd.DataFrame(
        {
            "calendar_index": candidate["calendar_index"].to_numpy(),
            "date": candidate["date"].astype(str).to_numpy(),
            "candidate": candidate_score.to_numpy(dtype=np.float64),
            "ridge": ridge_score.to_numpy(dtype=np.float64),
        }
    )
    for calendar_index, value in work.groupby("calendar_index", sort=False):
        row = {
            "date": str(value["date"].iloc[0]),
            "score_rank_correlation": safe_corr(value["candidate"], value["ridge"]),
        }
        for label, threshold in (("top10", 0.9), ("top20", 0.8)):
            left = value["candidate"] > threshold
            right = value["ridge"] > threshold
            intersection = int((left & right).sum())
            union = int((left | right).sum())
            row[f"{label}_overlap_fraction_candidate"] = float(intersection / left.sum())
            row[f"{label}_jaccard"] = float(intersection / union)
        relationship_rows.append(row)
    relationship = pd.DataFrame(relationship_rows).groupby("date", sort=True).mean().reset_index()
    relationship_summary = {
        "model": model,
        "segment": segment,
        "comparator": "same_population_train_only_rank_ridge",
        **{
            name: float(relationship[name].mean())
            for name in relationship
            if name != "date"
        },
    }
    return pd.DataFrame(paired_rows), pd.DataFrame([relationship_summary])


def return_head_evaluation(
    candidate: pd.DataFrame,
    return_ridge: pd.DataFrame,
    features: pd.DataFrame,
    *,
    model: str,
    segment: str,
    train_mean: float,
    train_median: float,
    train_up_rate: float,
    huber_delta: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assert_same_identity(candidate, return_ridge, context=f"{model}/{segment}/Return-Ridge")
    feature = candidate.loc[:, list(IDENTITY)].merge(
        features, on=list(IDENTITY), how="left", validate="one_to_one"
    )
    observed = candidate["price_outcome_observed"].to_numpy(dtype=bool)
    target = candidate.loc[observed, "target"].to_numpy(dtype=np.float64)
    stock_ret_5 = feature.loc[observed, "stock_ret_5"].to_numpy(dtype=np.float64)
    stock_ret_5_missing = ~np.isfinite(stock_ret_5)
    stock_ret_5 = np.where(stock_ret_5_missing, 0.0, stock_ret_5)
    predictions = {
        "model_return_head": candidate.loc[observed, "return_prediction"].to_numpy(dtype=np.float64),
        "zero": np.zeros(len(target), dtype=np.float64),
        "train_mean": np.full(len(target), train_mean, dtype=np.float64),
        "train_median": np.full(len(target), train_median, dtype=np.float64),
        "stock_ret_5_momentum": stock_ret_5,
        "stock_ret_5_reversal": -stock_ret_5,
        "train_only_return_ridge": return_ridge.loc[observed, "prediction"].to_numpy(dtype=np.float64),
    }
    baseline_rows: list[dict[str, Any]] = []
    metrics_by_name: dict[str, dict[str, Any]] = {}
    for name, prediction in predictions.items():
        metrics = point_metrics(target, prediction, huber_delta=huber_delta)
        metrics_by_name[name] = metrics
        baseline_rows.append(
            {
                "model": model,
                "segment": segment,
                "predictor": name,
                **metrics,
                "stock_ret_5_missing_imputed_zero_rate": float(stock_ret_5_missing.mean())
                if "stock_ret_5" in name
                else 0.0,
            }
        )
    baselines = {name: value for name, value in metrics_by_name.items() if name != "model_return_head"}
    best_name, best_metrics = min(baselines.items(), key=lambda item: item[1]["rmse"])
    model_metrics = dict(metrics_by_name["model_return_head"])
    model_metrics.update(
        {
            "model": model,
            "segment": segment,
            "best_preregistered_baseline": best_name,
            "best_baseline_rmse": best_metrics["rmse"],
            "rmse_skill_vs_best_baseline": 1.0
            - model_metrics["rmse"] / best_metrics["rmse"],
            "prediction_std_over_target_std": model_metrics["prediction_std"]
            / model_metrics["target_std"],
            "train_majority_direction": "up" if train_up_rate > 0.5 else "down",
            "train_majority_direction_accuracy": float(
                ((target > 0) if train_up_rate > 0.5 else (target <= 0)).mean()
            ),
        }
    )
    model_metrics["direction_accuracy_excess_vs_train_majority"] = (
        model_metrics["direction_acc"]
        - model_metrics["train_majority_direction_accuracy"]
    )

    daily_rows: list[dict[str, Any]] = []
    observed_frame = candidate.loc[observed, ["date", "target", "return_prediction"]]
    for date, value in observed_frame.groupby("date", sort=True):
        metrics = point_metrics(
            value["target"].to_numpy(dtype=np.float64),
            value["return_prediction"].to_numpy(dtype=np.float64),
            huber_delta=huber_delta,
        )
        daily_rows.append({"model": model, "segment": segment, "date": str(date), **metrics})
    return (
        pd.DataFrame([model_metrics]),
        pd.DataFrame(baseline_rows),
        pd.DataFrame(daily_rows),
    )


def model_relationships(frames: dict[str, pd.DataFrame], *, segment: str) -> pd.DataFrame:
    base = frames["V8A"].loc[:, [*IDENTITY, "date"]].copy()
    for model, frame in frames.items():
        assert_same_identity(frames["V8A"], frame, context=f"{segment}/V8 population")
        base[model] = frame.groupby("calendar_index", sort=False)["prediction"].rank(
            pct=True
        ).to_numpy(dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for left, right in combinations(frames, 2):
        signal_rows: list[dict[str, Any]] = []
        for _, value in base.groupby("calendar_index", sort=False):
            row = {
                "date": str(value["date"].iloc[0]),
                "score_rank_correlation": safe_corr(value[left], value[right]),
            }
            for label, threshold in (("top10", 0.9), ("top20", 0.8)):
                left_top = value[left] > threshold
                right_top = value[right] > threshold
                intersection = int((left_top & right_top).sum())
                union = int((left_top | right_top).sum())
                row[f"{label}_overlap_fraction_left"] = float(
                    intersection / left_top.sum()
                )
                row[f"{label}_jaccard"] = float(intersection / union)
            signal_rows.append(row)
        daily = pd.DataFrame(signal_rows).groupby("date", sort=True).mean().reset_index()
        rows.append(
            {
                "segment": segment,
                "left_model": left,
                "right_model": right,
                **{name: float(daily[name].mean()) for name in daily if name != "date"},
            }
        )
    return pd.DataFrame(rows)


def training_artifact_audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    artifact_rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    for model, spec in MODELS.items():
        root = Path(spec["root"])
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        doc_root = ROOT / "docs" / str(spec["experiment_id"])
        required = (
            "loss_curve.json",
            "TRAIN_VALID_LOSS_CURVE.png",
            "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
            "best.pt",
            "latest.pt",
        )
        for name in required:
            path = root / name
            doc_path = doc_root / name if name.endswith(".png") else None
            artifact_rows.append(
                {
                    "model": model,
                    "artifact": name,
                    "exists": path.is_file(),
                    "sha256": sha256_file(path) if path.is_file() else None,
                    "documentation_copy_exists": doc_path.is_file()
                    if doc_path is not None
                    else None,
                    "documentation_copy_byte_identical": (
                        sha256_file(path) == sha256_file(doc_path)
                        if doc_path is not None and path.is_file() and doc_path.is_file()
                        else None
                    ),
                }
            )
        checkpoint_rows.append(
            {
                "model": model,
                "objective": spec["objective"],
                "historical_best_step": int(manifest["best_step"]),
                "historical_selector": "Top20_primary_positive_RankIC_constraint_Top10_tiebreak",
                "standard_stable_selector_replay": "NOT_RETROACTIVE_NOT_REPLAYABLE_ALL_STEP_DAILY_PREDICTIONS_AND_WEIGHTS_NOT_RETAINED",
                "formal_frozen_decision": manifest["decision"],
            }
        )
    return pd.DataFrame(artifact_rows), pd.DataFrame(checkpoint_rows)


def verdicts(summary: pd.DataFrame, paired: pd.DataFrame, point: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model in MODELS:
        value = summary.loc[summary["model"].eq(model)].set_index("segment")
        point_value = point.loc[point["model"].eq(model)].set_index("segment")
        rank_all_positive = bool((value["daily_rank_ic_mean"] > 0).all())
        rank_all_supported = bool((value["rank_ic_block_lower_95"] > 0).all())
        top_all_positive = bool((value["top20_minus_middle"] > 0).all())
        top_all_supported = bool((value["top20_minus_middle_block_lower_95"] > 0).all())
        paired_value = paired.loc[
            paired["model"].eq(model)
            & paired["metric"].isin(("rank_ic", "top20_minus_middle"))
        ]
        increment_pass = bool(
            len(paired_value) == 6
            and (paired_value["mean_delta"] > 0).all()
            and (paired_value["one_sided_lower_95"] > 0).all()
        )
        point_pass = bool(
            (point_value["rmse_skill_vs_best_baseline"] > 0).all()
        )
        broad = (
            "PASS"
            if rank_all_positive and rank_all_supported
            else "REAL_BUT_WEAK"
            if rank_all_positive
            else "FAIL"
        )
        top = (
            "PASS"
            if top_all_positive and top_all_supported
            else "UNSTABLE"
            if top_all_positive
            else "FAIL"
        )
        rows.append(
            {
                "model": model,
                "broad_ranking": broad,
                "top_tail_selection": top,
                "return_point_forecast": "PASS" if point_pass else "FAIL",
                "nonlinear_model_increment": "PASS" if increment_pass else "FAIL",
                "rank_all_three_positive": rank_all_positive,
                "rank_all_three_block_lower_positive": rank_all_supported,
                "top20_all_three_positive": top_all_positive,
                "top20_all_three_block_lower_positive": top_all_supported,
                "return_skill_all_three_positive": point_pass,
                "increment_rank_and_top20_all_three_supported": increment_pass,
            }
        )
    return pd.DataFrame(rows)


def plot_outputs(
    decile: pd.DataFrame,
    daily: pd.DataFrame,
    paired: pd.DataFrame,
    model_relations: pd.DataFrame,
) -> list[Path]:
    paths: list[Path] = []
    colors = {"V8A": "#1f77b4", "V8B": "#ff7f0e", "V8C": "#2ca02c", "V8D": "#d62728", "Rank-Ridge": "#111111"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
    for axis, segment in zip(axes, SEGMENTS, strict=True):
        for model, value in decile.loc[decile["segment"].eq(segment)].groupby("model"):
            axis.plot(value["decile"], value["target_bp"], marker="o", label=model, color=colors.get(model))
        axis.axhline(0, color="gray", linewidth=0.8)
        axis.set_title(SEGMENT_LABELS[segment])
        axis.set_xlabel("Score decile (D10 highest)")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Pool-relative return (bp)")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    path = OUT / "DECILE_RETURN_CURVES.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    candidate_daily = daily.loc[daily["model"].isin(MODELS)].copy()
    candidate_daily["date"] = pd.to_datetime(candidate_daily["date"])
    fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    for model, value in candidate_daily.groupby("model"):
        value = value.sort_values("date")
        axes[0].plot(value["date"], value["rank_ic"], marker=".", label=model, color=colors[model])
        axes[1].plot(value["date"], value["top20_minus_middle"] * 10000, marker=".", label=model, color=colors[model])
    for axis in axes:
        axis.axhline(0, color="black", linewidth=0.8)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Daily Rank IC")
    axes[1].set_ylabel("Daily Top20-Middle (bp)")
    axes[1].set_xlabel("Date")
    axes[0].legend(ncol=4)
    fig.tight_layout()
    path = OUT / "DAILY_RANK_IC_TOP20.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    display = paired.loc[paired["metric"].isin(("rank_ic", "top20_minus_middle"))].copy()
    display["display_delta"] = np.where(
        display["metric"].eq("top20_minus_middle"),
        display["mean_delta"] * 10000,
        display["mean_delta"],
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for axis, metric in zip(axes, ("rank_ic", "top20_minus_middle"), strict=True):
        value = display.loc[display["metric"].eq(metric)]
        pivot = value.pivot(index="model", columns="segment", values="display_delta").reindex(index=MODELS, columns=SEGMENTS)
        pivot.plot(kind="bar", ax=axis)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(f"Candidate - Rank-Ridge: {metric}")
        axis.set_ylabel("delta bp" if metric == "top20_minus_middle" else "delta")
        axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path = OUT / "RIDGE_PAIRED_DELTAS.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for axis, segment in zip(axes, SEGMENTS, strict=True):
        matrix = pd.DataFrame(np.eye(4), index=MODELS, columns=MODELS)
        for row in model_relations.loc[model_relations["segment"].eq(segment)].itertuples(index=False):
            matrix.loc[row.left_model, row.right_model] = row.score_rank_correlation
            matrix.loc[row.right_model, row.left_model] = row.score_rank_correlation
        image = axis.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
        axis.set_xticks(range(4), matrix.columns, rotation=45)
        axis.set_yticks(range(4), matrix.index)
        axis.set_title(SEGMENT_LABELS[segment])
        for i in range(4):
            for j in range(4):
                axis.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axes, shrink=0.8)
    fig.subplots_adjust(left=0.06, right=0.92, bottom=0.18, top=0.88, wspace=0.35)
    path = OUT / "MODEL_SCORE_CORRELATION.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)
    return paths


def main() -> None:
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError(f"standard evaluation output already exists: {OUT}")
    OUT.mkdir(parents=True, exist_ok=False)
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    if contract["status"] != "ACCEPTED_REPOSITORY_WIDE_CROSS_SECTIONAL_EVALUATION_RULE":
        raise RuntimeError("Rank evaluation contract is not accepted")

    train = pq.read_table(
        REFERENCE_PATH,
        columns=["period", "target_pool_relative", "target_observed"],
        filters=[("period", "=", "train")],
    ).to_pandas()
    train_target = train.loc[
        train["target_observed"].astype(bool), "target_pool_relative"
    ].to_numpy(dtype=np.float64)
    if not len(train_target) or not np.isfinite(train_target).all():
        raise RuntimeError("Train target baseline population invalid")
    train_mean = float(train_target.mean())
    train_median = float(np.median(train_target))
    train_up_rate = float((train_target > 0).mean())
    huber_delta = float(np.quantile(train_target, 0.75) - np.quantile(train_target, 0.25))
    provider = build_provider()

    summary_rows: list[dict[str, Any]] = []
    signal_frames: list[pd.DataFrame] = []
    daily_frames: list[pd.DataFrame] = []
    block_frames: list[pd.DataFrame] = []
    decile_frames: list[pd.DataFrame] = []
    direction_frames: list[pd.DataFrame] = []
    paired_frames: list[pd.DataFrame] = []
    relationship_frames: list[pd.DataFrame] = []
    model_relationship_frames: list[pd.DataFrame] = []
    point_frames: list[pd.DataFrame] = []
    baseline_frames: list[pd.DataFrame] = []
    point_daily_frames: list[pd.DataFrame] = []
    exposure_frames: list[pd.DataFrame] = []
    grouped_frames: list[pd.DataFrame] = []
    population_rows: list[dict[str, Any]] = []
    max_read_date = pd.Timestamp.min

    for segment_number, segment in enumerate(SEGMENTS):
        rank_ridge = pd.read_parquet(RANK_RIDGE / f"{segment}_predictions.parquet")
        return_ridge = pd.read_parquet(RETURN_RIDGE / f"{segment}_predictions.parquet")
        validate_prediction_population(rank_ridge, model="Rank-Ridge", segment=segment)
        validate_prediction_population(return_ridge, model="Return-Ridge", segment=segment)
        base_frame = pd.read_parquet(Path(MODELS["V8A"]["root"]) / f"{segment}_predictions.parquet")
        features = endpoint_features(base_frame, provider)
        frames: dict[str, pd.DataFrame] = {}

        ridge_summary, ridge_signal, ridge_daily, ridge_blocks, ridge_decile, ridge_direction = signal_rank_evaluation(
            rank_ridge,
            model="Rank-Ridge",
            segment=segment,
            seed=BOOTSTRAP["seed"] + segment_number * 100,
        )
        summary_rows.append(ridge_summary)
        signal_frames.append(ridge_signal)
        daily_frames.append(ridge_daily)
        block_frames.append(ridge_blocks)
        decile_frames.append(ridge_decile)
        direction_frames.append(ridge_direction)

        first_signals = base_frame.groupby("date", sort=True)["calendar_index"].min()
        day_members = {
            str(date): set(
                base_frame.loc[
                    base_frame["calendar_index"].eq(calendar_index), "symbol_position"
                ].astype(int)
            )
            for date, calendar_index in first_signals.items()
        }
        dates = list(day_members)
        retention = [
            len(day_members[dates[index]] & day_members[dates[index - 1]])
            / len(day_members[dates[index - 1]])
            for index in range(1, len(dates))
        ]
        hhi_values: list[float] = []
        for _, value in base_frame.groupby("calendar_index", sort=False):
            proportions = value["industry_id"].value_counts(normalize=True)
            hhi_values.append(float(np.square(proportions).sum()))
        population_rows.append(
            {
                "segment": segment,
                "sessions": int(base_frame["date"].nunique()),
                "signal_timestamps": int(base_frame["calendar_index"].nunique()),
                "full_pit_rows": int(len(base_frame)),
                "day_to_day_retention": float(np.mean(retention)) if retention else math.nan,
                "industry_hhi": float(np.mean(hhi_values)),
                "turnover_p10": float(base_frame["turnover_t1"].quantile(0.10)),
                "turnover_p50": float(base_frame["turnover_t1"].quantile(0.50)),
                "turnover_p90": float(base_frame["turnover_t1"].quantile(0.90)),
                "market_cap_log_p10": float(base_frame["market_cap_log"].quantile(0.10)),
                "market_cap_log_p50": float(base_frame["market_cap_log"].quantile(0.50)),
                "market_cap_log_p90": float(base_frame["market_cap_log"].quantile(0.90)),
            }
        )

        for model_number, (model, spec) in enumerate(MODELS.items()):
            frame = pd.read_parquet(Path(spec["root"]) / f"{segment}_predictions.parquet")
            assert_same_identity(base_frame, frame, context=f"{segment}/A-D")
            max_read_date = max(max_read_date, pd.to_datetime(frame["date"]).max())
            frames[model] = frame
            seed = BOOTSTRAP["seed"] + segment_number * 100 + model_number * 10
            summary, signal, daily, blocks, decile, direction = signal_rank_evaluation(
                frame, model=model, segment=segment, seed=seed
            )
            summary_rows.append(summary)
            signal_frames.append(signal)
            daily_frames.append(daily)
            block_frames.append(blocks)
            decile_frames.append(decile)
            direction_frames.append(direction)
            paired, relationship = rank_ridge_comparison(
                frame,
                rank_ridge,
                daily,
                ridge_daily,
                model=model,
                segment=segment,
                seed=seed,
            )
            paired_frames.append(paired)
            relationship_frames.append(relationship)
            point, baselines, point_daily = return_head_evaluation(
                frame,
                return_ridge,
                features,
                model=model,
                segment=segment,
                train_mean=train_mean,
                train_median=train_median,
                train_up_rate=train_up_rate,
                huber_delta=huber_delta,
            )
            point_frames.append(point)
            baseline_frames.append(baselines)
            point_daily_frames.append(point_daily)
            exposure_frames.append(
                score_exposures(frame, features, model=model, segment=segment, seed=seed)
            )
            grouped_frames.append(
                grouped_diagnostics(frame, features, model=model, segment=segment)
            )
        model_relationship_frames.append(model_relationships(frames, segment=segment))

    summary = pd.DataFrame(summary_rows)
    signal = pd.concat(signal_frames, ignore_index=True)
    daily = pd.concat(daily_frames, ignore_index=True)
    blocks = pd.concat(block_frames, ignore_index=True)
    decile = pd.concat(decile_frames, ignore_index=True)
    direction = pd.concat(direction_frames, ignore_index=True)
    paired = pd.concat(paired_frames, ignore_index=True)
    relationships = pd.concat(relationship_frames, ignore_index=True)
    model_relations = pd.concat(model_relationship_frames, ignore_index=True)
    point = pd.concat(point_frames, ignore_index=True)
    baselines = pd.concat(baseline_frames, ignore_index=True)
    point_daily = pd.concat(point_daily_frames, ignore_index=True)
    exposures = pd.concat(exposure_frames, ignore_index=True)
    grouped = pd.concat(grouped_frames, ignore_index=True)
    population = pd.DataFrame(population_rows)
    artifact_audit, checkpoint_selection = training_artifact_audit()
    verdict = verdicts(summary.loc[summary["model"].isin(MODELS)], paired, point)

    tail_columns = [
        "model",
        "segment",
        *[
            name
            for name in summary.columns
            if name.startswith(("top10", "top20", "middle", "bottom10", "d10", "decile"))
        ],
    ]
    tail = summary.loc[:, list(dict.fromkeys(tail_columns))]
    output_frames = {
        "population_metrics.csv": population,
        "rank_summary_metrics.csv": summary,
        "daily_metrics.csv": daily,
        "block_metrics.csv": blocks,
        "decile_metrics.csv": decile,
        "tail_metrics.csv": tail,
        "rank_direction_metrics.csv": direction,
        "point_and_direction_metrics.csv": point,
        "return_baseline_metrics.csv": baselines,
        "point_daily_metrics.csv": point_daily,
        "comparator_paired_bootstrap.csv": paired,
        "candidate_comparator_score_relationships.csv": relationships,
        "model_score_relationships.csv": model_relations,
        "grouped_metrics.csv": grouped,
        "score_exposure_metrics.csv": exposures,
        "checkpoint_selection.csv": checkpoint_selection,
        "training_artifact_audit.csv": artifact_audit,
        "verdicts.csv": verdict,
    }
    for name, value in output_frames.items():
        value.to_csv(OUT / name, index=False)
    signal.to_parquet(OUT / "signal_metrics.parquet", index=False, compression="zstd")
    plot_paths = plot_outputs(decile, daily, paired, model_relations)

    input_manifests = {}
    for model, spec in MODELS.items():
        path = Path(spec["root"]) / "manifest.json"
        input_manifests[model] = {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256_file(path),
        }
    for name, path in (("rank_ridge", RANK_RIDGE / "manifest.json"), ("return_ridge", RETURN_RIDGE / "manifest.json")):
        input_manifests[name] = {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path)}

    evaluation_summary = {
        "schema_version": "cross_sectional_alpha_v8_abcd_standard_rank_evaluation_v1",
        "status": "V8_ABCD_STANDARD_RANK_EVALUATION_COMPLETE_FORMAL_FROZEN_FAIL_UNCHANGED",
        "standard": {
            "path": str(STANDARD.relative_to(ROOT)),
            "sha256": sha256_file(STANDARD),
            "contract_path": str(CONTRACT.relative_to(ROOT)),
            "contract_sha256": sha256_file(CONTRACT),
        },
        "scope": {
            "models": list(MODELS),
            "segments": list(SEGMENTS),
            "latest_date_read": str(max_read_date.date()),
            "april_or_later_read": False,
            "optimizer_updates": 0,
            "checkpoint_reselection": False,
            "refit_strategy_backtest_trading_remote_push": False,
        },
        "bootstrap": BOOTSTRAP,
        "train_return_baselines": {
            "observed_rows": int(len(train_target)),
            "mean": train_mean,
            "median": train_median,
            "up_rate": train_up_rate,
            "huber_delta_train_iqr": huber_delta,
        },
        "segment_metrics": json.loads(
            summary.loc[summary["model"].isin(MODELS)].to_json(orient="records")
        ),
        "verdicts": verdict.to_dict("records"),
        "input_manifests": input_manifests,
        "retrofit_limitations": [
            "V8 checkpoints predate the Stable-Rank selector; all-step daily predictions and weights were not retained, so no retrospective checkpoint reselection is claimed.",
            "Grouped pooled-row diagnostics are secondary only and do not replace signal-time then date-weighted verdict metrics.",
            "No volatility-band value was retained in frozen predictions; it was reconstructed only from the already authorized pre-April PIT feature provider.",
        ],
    }
    (OUT / "evaluation_summary.json").write_text(
        json.dumps(evaluation_summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    for path in plot_paths:
        shutil.copyfile(path, DOC / path.name)

    files = []
    for path in sorted(OUT.iterdir()):
        if path.is_file() and path.name != "manifest.json":
            files.append(
                {
                    "path": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    manifest = {
        "schema_version": "cross_sectional_alpha_v8_abcd_standard_rank_evaluation_manifest_v1",
        "decision": "PASS_POST_TERMINAL_EVALUATION_DELIVERY_FORMAL_V8_FAILURES_UNCHANGED",
        "evaluation_summary_sha256": sha256_file(OUT / "evaluation_summary.json"),
        "input_manifests": input_manifests,
        "files": files,
        "latest_date_read": str(max_read_date.date()),
        "april_or_later_read": False,
        "optimizer_updates": 0,
        "checkpoint_reselection_executed": False,
        "refit_strategy_backtest_trading_remote_push_executed": False,
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(evaluation_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
