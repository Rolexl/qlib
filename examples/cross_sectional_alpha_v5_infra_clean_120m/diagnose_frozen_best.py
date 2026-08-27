"""Post-hoc diagnostic closure for the frozen V5 120-minute checkpoint.

This program is deliberately outside the immutable formal-training directory.  It
does not load a model, train, select a checkpoint, or read April.  It only reads the
already frozen January/February/March predictions and a deterministic, bounded
sample of pre-April raw feature sequences.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.evaluation import (
    point_metrics,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.dataset import (
    DYNAMIC_FEATURES,
    LOOKBACK,
    SLOW_FEATURES,
    V5RawDataset,
)
from qlib.contrib.model.cross_sectional_alpha_v5_execution import close_v5_array_cache

CUTOFF = "2026-04-01"
SEGMENT_FILES = {
    "select_valid": "select_valid_predictions.parquet",
    "february": "february_predictions.parquet",
    "march": "march_predictions.parquet",
}
RIDGE_FILES = {
    "select_valid": "select_valid_predictions.parquet",
    "february": "february_predictions.parquet",
    "march": "march_predictions.parquet",
}
QUANTILES = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)


class DiagnosticError(RuntimeError):
    """Fail-closed diagnostic contract violation."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_dump(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def finite_observed(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "calendar_index",
        "symbol_position",
        "date",
        "prediction",
        "target",
        "target_observed",
    }
    if not required.issubset(frame.columns):
        raise DiagnosticError(
            f"prediction schema missing {sorted(required - set(frame))}"
        )
    observed = frame.loc[frame["target_observed"].astype(bool)].copy()
    finite = np.isfinite(observed["prediction"]) & np.isfinite(observed["target"])
    if not finite.all():
        raise DiagnosticError("observed prediction/target contains non-finite values")
    return observed


def quantile_columns(values: np.ndarray, prefix: str) -> dict[str, float]:
    result = np.quantile(np.asarray(values, dtype=np.float64), QUANTILES)
    return {
        f"{prefix}_q{int(level * 100):02d}": float(value)
        for level, value in zip(QUANTILES, result, strict=True)
    }


def safe_point_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {"rows": 0}
    metrics = point_metrics(
        frame["target"].to_numpy(dtype=np.float64),
        frame["prediction"].to_numpy(dtype=np.float64),
    )
    truth = frame["target"].to_numpy(dtype=np.float64) > 0
    positive = int(truth.sum())
    negative = int(len(truth) - positive)
    if positive and negative:
        ranks = pd.Series(frame["prediction"].to_numpy(dtype=np.float64)).rank(
            method="average"
        )
        metrics["auc"] = float(
            (ranks.to_numpy()[truth].sum() - positive * (positive + 1) / 2)
            / (positive * negative)
        )
    else:
        metrics["auc"] = None
    return metrics


def signal_rank_ic(frame: pd.DataFrame, extra_group: str | None = None) -> pd.DataFrame:
    groups = ["calendar_index"] + ([extra_group] if extra_group else [])
    work = frame.loc[:, groups + ["prediction", "target"]].copy()
    sizes = work.groupby(groups, observed=True, sort=False)["target"].transform("size")
    work = work.loc[sizes >= 5].copy()
    if work.empty:
        return pd.DataFrame(columns=groups + ["rank_ic"])
    grouped = work.groupby(groups, observed=True, sort=False)
    score_rank = grouped["prediction"].rank(method="average", pct=True)
    target_rank = grouped["target"].rank(method="average", pct=True)
    score_delta = score_rank - grouped["prediction"].transform(
        lambda value: value.rank(method="average", pct=True).mean()
    )
    target_delta = target_rank - grouped["target"].transform(
        lambda value: value.rank(method="average", pct=True).mean()
    )
    temporary = work.loc[:, groups].copy()
    temporary["product"] = score_delta.to_numpy() * target_delta.to_numpy()
    temporary["score_square"] = np.square(score_delta.to_numpy())
    temporary["target_square"] = np.square(target_delta.to_numpy())
    aggregate = temporary.groupby(groups, observed=True, sort=False)[
        ["product", "score_square", "target_square"]
    ].sum()
    denominator = np.sqrt(aggregate["score_square"] * aggregate["target_square"])
    aggregate["rank_ic"] = aggregate["product"] / denominator.replace(0.0, np.nan)
    return aggregate.reset_index()[groups + ["rank_ic"]]


def daily_diagnostics(frame: pd.DataFrame, segment: str) -> pd.DataFrame:
    rank = signal_rank_ic(frame)
    date_by_signal = frame[["calendar_index", "date"]].drop_duplicates()
    rank = rank.merge(
        date_by_signal, on="calendar_index", how="left", validate="one_to_one"
    )
    rank_by_date = rank.groupby("date", sort=True)["rank_ic"].mean()
    rows: list[dict[str, Any]] = []
    for date, value in frame.groupby("date", sort=True):
        metrics = safe_point_metrics(value)
        rows.append(
            {
                "segment": segment,
                "date": str(date),
                **metrics,
                **quantile_columns(value["prediction"].to_numpy(), "prediction"),
                **quantile_columns(value["target"].to_numpy(), "target"),
                "daily_rank_ic": float(rank_by_date.get(date, math.nan)),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_sensitivity(
    daily: pd.DataFrame, *, base_seed: int, replicates: int
) -> pd.DataFrame:
    """Expose small-sample/non-circular edge bias without changing formal metrics."""

    rows: list[dict[str, Any]] = []
    segment_order = {"select_valid": 0, "february": 1, "march": 2}
    for segment, value in daily.groupby("segment", sort=False):
        ordered = value.sort_values("date")["daily_rank_ic"].dropna().to_numpy(float)
        sample_mean = float(ordered.mean())
        for block_length in (1, 3, 5):
            effective = min(block_length, len(ordered))
            blocks = math.ceil(len(ordered) / effective)
            rng = np.random.default_rng(base_seed + 1000 * segment_order[segment])
            starts = rng.integers(
                0,
                len(ordered) - effective + 1,
                size=(replicates, blocks),
                endpoint=False,
            )
            offsets = np.arange(effective)[None, None, :]
            indices = (starts[:, :, None] + offsets).reshape(replicates, -1)[
                :, : len(ordered)
            ]
            draws = ordered[indices].mean(axis=1)
            centered_draws = sample_mean + draws - draws.mean()
            inclusion = (
                np.bincount(indices.ravel(), minlength=len(ordered)) / indices.size
            )
            rows.append(
                {
                    "segment": segment,
                    "dates": len(ordered),
                    "block_length_sessions": block_length,
                    "replicates": replicates,
                    "sample_mean": sample_mean,
                    "daily_std": float(ordered.std(ddof=1)),
                    "positive_days": int((ordered > 0).sum()),
                    "raw_draw_mean": float(draws.mean()),
                    "raw_draw_mean_bias": float(draws.mean() - sample_mean),
                    "raw_one_sided_lower_95": float(np.quantile(draws, 0.05)),
                    "centered_one_sided_lower_95": float(
                        np.quantile(centered_draws, 0.05)
                    ),
                    "centered_two_sided_lower_95": float(
                        np.quantile(centered_draws, 0.025)
                    ),
                    "centered_two_sided_upper_95": float(
                        np.quantile(centered_draws, 0.975)
                    ),
                    "maximum_absolute_inclusion_probability_error": float(
                        np.abs(inclusion - 1.0 / len(ordered)).max()
                    ),
                }
            )
    return pd.DataFrame(rows)


def grouped_diagnostics(
    frame: pd.DataFrame, *, segment: str, group_column: str
) -> pd.DataFrame:
    rank = signal_rank_ic(frame, extra_group=group_column)
    rank_summary = rank.groupby(group_column, observed=True)["rank_ic"].agg(
        ["mean", "std", "count"]
    )
    rows: list[dict[str, Any]] = []
    for group, value in frame.groupby(group_column, observed=True, sort=True):
        metrics = safe_point_metrics(value)
        rank_row = rank_summary.loc[group] if group in rank_summary.index else None
        rows.append(
            {
                "segment": segment,
                group_column: group,
                **metrics,
                "mean_within_group_signal_rank_ic": (
                    float(rank_row["mean"]) if rank_row is not None else None
                ),
                "within_group_signal_rank_ic_std": (
                    float(rank_row["std"]) if rank_row is not None else None
                ),
                "rank_ic_signal_count": (
                    int(rank_row["count"]) if rank_row is not None else 0
                ),
            }
        )
    return pd.DataFrame(rows)


def add_diagnostic_groups(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["turnover_bucket"] = pd.cut(
        result["turnover_t1"],
        bins=[-np.inf, 5.0, 10.0, 15.0, np.inf],
        labels=["lt_5", "5_to_10", "10_to_15", "ge_15"],
        right=False,
    ).astype(str)
    cap_pct = result.groupby("calendar_index", sort=False)["market_cap_log"].rank(
        method="average", pct=True
    )
    result["market_cap_quintile"] = pd.cut(
        cap_pct,
        bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        labels=["Q1_small", "Q2", "Q3", "Q4", "Q5_large"],
        include_lowest=True,
    ).astype(str)
    result["industry_group"] = result["industry_id"].astype("Int64").astype(str)
    return result


def deterministic_sequence_indices(
    references: pd.DataFrame, *, signals_per_slot: int, rows_per_signal: int
) -> np.ndarray:
    selected_signals: list[int] = []
    signal_table = references[["signal_offset", "minute_slot"]].drop_duplicates()
    for _, values in signal_table.groupby("minute_slot", sort=True):
        signals = np.sort(values["signal_offset"].to_numpy(dtype=np.int64))
        take = min(signals_per_slot, len(signals))
        positions = np.unique(
            np.linspace(0, len(signals) - 1, take).round().astype(int)
        )
        selected_signals.extend(signals[positions].tolist())
    selected_rows: list[int] = []
    for signal in sorted(set(selected_signals)):
        rows = np.flatnonzero(references["signal_offset"].to_numpy() == signal)
        take = min(rows_per_signal, len(rows))
        positions = np.unique(np.linspace(0, len(rows) - 1, take).round().astype(int))
        selected_rows.extend(rows[positions].tolist())
    # Process a symbol's selected histories together to avoid mmap churn.
    selected = references.iloc[selected_rows][
        ["symbol_position", "signal_offset"]
    ].copy()
    selected["row_index"] = selected_rows
    return selected.sort_values(["symbol_position", "signal_offset"], kind="mergesort")[
        "row_index"
    ].to_numpy(dtype=np.int64)


def sampled_feature_drift(
    *,
    config_path: Path,
    period: str,
    bounds: Iterable[str],
    signals_per_slot: int,
    rows_per_signal: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    start, end = tuple(bounds)
    if end > CUTOFF:
        raise DiagnosticError("feature diagnostic attempted to read April or later")
    raw = V5RawDataset(config_path=config_path, start=start, end=end, cache_capacity=64)
    observed_targets = raw.references.loc[
        raw.references["target_observed"].astype(bool), "target_pool_relative"
    ].to_numpy(dtype=np.float64)
    if not len(observed_targets) or not np.isfinite(observed_targets).all():
        raise DiagnosticError(f"{period} observed target distribution is invalid")
    indices = deterministic_sequence_indices(
        raw.references,
        signals_per_slot=signals_per_slot,
        rows_per_signal=rows_per_signal,
    )
    dynamic_values: list[list[np.ndarray]] = [[] for _ in DYNAMIC_FEATURES]
    dynamic_total = np.zeros(len(DYNAMIC_FEATURES), dtype=np.int64)
    dynamic_available = np.zeros(len(DYNAMIC_FEATURES), dtype=np.int64)
    dynamic_source_missing = np.zeros(len(DYNAMIC_FEATURES), dtype=np.int64)
    slow_values: list[list[float]] = [[] for _ in SLOW_FEATURES]
    slow_total = np.zeros(len(SLOW_FEATURES), dtype=np.int64)
    slow_available = np.zeros(len(SLOW_FEATURES), dtype=np.int64)
    bucket_size = 30
    bucket_count = LOOKBACK // bucket_size
    lag_total = np.zeros((bucket_count, len(DYNAMIC_FEATURES)), dtype=np.int64)
    lag_unusable = np.zeros_like(lag_total)
    for index in indices:
        item = raw[int(index)]
        values = item["values"].numpy()
        available = item["available"].numpy()
        missing = item["missing"].numpy()
        usable = available & ~missing & np.isfinite(values)
        dynamic_total += values.shape[0]
        dynamic_available += available.sum(axis=0)
        dynamic_source_missing += missing.sum(axis=0)
        for feature_index in range(len(DYNAMIC_FEATURES)):
            if usable[:, feature_index].any():
                dynamic_values[feature_index].append(
                    values[usable[:, feature_index], feature_index].astype(
                        np.float32, copy=True
                    )
                )
        for bucket in range(bucket_count):
            # bucket 0 is the newest 0--29 minutes; storage runs oldest -> newest.
            right = LOOKBACK - bucket * bucket_size
            left = right - bucket_size
            lag_total[bucket] += bucket_size
            lag_unusable[bucket] += (~usable[left:right]).sum(axis=0)
        values_slow = item["slow_values"].numpy()
        available_slow = item["slow_available"].numpy()
        slow_total += 1
        slow_available += available_slow
        for feature_index, is_available in enumerate(available_slow):
            if is_available and np.isfinite(values_slow[feature_index]):
                slow_values[feature_index].append(float(values_slow[feature_index]))
    close_evidence = close_v5_array_cache(raw)

    distribution_rows: list[dict[str, Any]] = []
    for index, feature in enumerate(DYNAMIC_FEATURES):
        values = (
            np.concatenate(dynamic_values[index])
            if dynamic_values[index]
            else np.array([])
        )
        distribution_rows.append(
            {
                "period": period,
                "feature_family": "dynamic_full_lookback",
                "feature": feature,
                "sample_cells": int(dynamic_total[index]),
                "usable_cells": len(values),
                "available_rate": float(
                    dynamic_available[index] / dynamic_total[index]
                ),
                "source_missing_rate": float(
                    dynamic_source_missing[index] / dynamic_total[index]
                ),
                "usable_rate": float(len(values) / dynamic_total[index]),
                "median": float(np.median(values)) if len(values) else None,
                "iqr": float(np.quantile(values, 0.75) - np.quantile(values, 0.25))
                if len(values)
                else None,
            }
        )
    for index, feature in enumerate(SLOW_FEATURES):
        values = np.asarray(slow_values[index], dtype=np.float64)
        distribution_rows.append(
            {
                "period": period,
                "feature_family": "slow_at_signal",
                "feature": feature,
                "sample_cells": int(slow_total[index]),
                "usable_cells": len(values),
                "available_rate": float(slow_available[index] / slow_total[index]),
                "source_missing_rate": float(
                    1.0 - slow_available[index] / slow_total[index]
                ),
                "usable_rate": float(len(values) / slow_total[index]),
                "median": float(np.median(values)) if len(values) else None,
                "iqr": float(np.quantile(values, 0.75) - np.quantile(values, 0.25))
                if len(values)
                else None,
            }
        )
    lag_rows: list[dict[str, Any]] = []
    for bucket in range(bucket_count):
        for feature_index, feature in enumerate(DYNAMIC_FEATURES):
            lag_rows.append(
                {
                    "period": period,
                    "feature": feature,
                    "lag_start_minutes": bucket * bucket_size,
                    "lag_end_minutes": (bucket + 1) * bucket_size - 1,
                    "sample_cells": int(lag_total[bucket, feature_index]),
                    "unusable_cells": int(lag_unusable[bucket, feature_index]),
                    "unusable_rate": float(
                        lag_unusable[bucket, feature_index]
                        / lag_total[bucket, feature_index]
                    ),
                }
            )
    evidence = {
        "period": period,
        "bounds": [start, end],
        "population_rows": len(raw),
        "sampled_sequences": len(indices),
        "sample_reference_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
        "signals_per_minute_slot": signals_per_slot,
        "rows_per_signal": rows_per_signal,
        "lookback": LOOKBACK,
        "lag_bucket_minutes": bucket_size,
        "cache_close": close_evidence,
    }
    target_distribution = {
        "period": period,
        "population_rows": len(raw),
        "observed_target_rows": len(observed_targets),
        "observed_coverage": len(observed_targets) / len(raw),
        "target_mean": float(observed_targets.mean()),
        "target_std": float(observed_targets.std(ddof=0)),
        "target_up_rate": float((observed_targets > 0).mean()),
        **quantile_columns(observed_targets, "target"),
    }
    return (
        pd.DataFrame(distribution_rows),
        pd.DataFrame(lag_rows),
        evidence,
        target_distribution,
    )


def run(
    root: Path, output: Path, *, signals_per_slot: int, rows_per_signal: int
) -> None:
    config_path = (
        root / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    periods = {
        "train": config["time_protocol"]["train"],
        "select_valid": config["time_protocol"]["select_valid"],
        **config["time_protocol"]["development_stress"],
    }
    if any(bounds[1] > CUTOFF for bounds in periods.values()):
        raise DiagnosticError("registered diagnostic period reaches April or later")
    training = root / config["roots"]["artifact_root"] / "training_120m"
    ridge = root / config["roots"]["artifact_root"] / "comparators/ridge"
    baseline_path = ridge / "diagnostic_baselines.json"
    baselines = json.loads(baseline_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)

    inputs: list[dict[str, Any]] = [
        {
            "path": str(Path(__file__).resolve().relative_to(root)),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        {
            "path": str(config_path.relative_to(root)),
            "sha256": sha256_file(config_path),
        },
        {
            "path": str(baseline_path.relative_to(root)),
            "sha256": sha256_file(baseline_path),
        },
    ]
    segment_rows: list[dict[str, Any]] = []
    daily_frames: list[pd.DataFrame] = []
    grouped: dict[str, list[pd.DataFrame]] = {
        "minute_slot": [],
        "industry_group": [],
        "turnover_bucket": [],
        "market_cap_quintile": [],
    }
    for segment, filename in SEGMENT_FILES.items():
        prediction_path = training / filename
        ridge_path = ridge / RIDGE_FILES[segment]
        inputs.extend(
            [
                {
                    "path": str(prediction_path.relative_to(root)),
                    "sha256": sha256_file(prediction_path),
                },
                {
                    "path": str(ridge_path.relative_to(root)),
                    "sha256": sha256_file(ridge_path),
                },
            ]
        )
        full = pd.read_parquet(prediction_path)
        observed = add_diagnostic_groups(finite_observed(full))
        metrics = safe_point_metrics(observed)
        ridge_observed = finite_observed(pd.read_parquet(ridge_path))
        ridge_rmse = float(safe_point_metrics(ridge_observed)["rmse"])
        named_rmse = {
            name: float(value["point"]["rmse"])
            for name, value in baselines[segment].items()
        }
        named_rmse["ridge"] = ridge_rmse
        best_name = min(named_rmse, key=named_rmse.get)
        best_rmse = named_rmse[best_name]
        segment_rows.append(
            {
                "segment": segment,
                **metrics,
                **quantile_columns(observed["prediction"].to_numpy(), "prediction"),
                **quantile_columns(observed["target"].to_numpy(), "target"),
                "best_rmse_baseline": best_name,
                "best_rmse_baseline_value": best_rmse,
                "rmse_skill_vs_best_baseline": 1.0 - float(metrics["rmse"]) / best_rmse,
                "full_population_rows": len(full),
                "observed_coverage": len(observed) / len(full),
            }
        )
        daily_frames.append(daily_diagnostics(observed, segment))
        for group_column, frames in grouped.items():
            frames.append(
                grouped_diagnostics(
                    observed, segment=segment, group_column=group_column
                )
            )
        del full, observed, ridge_observed

    pd.DataFrame(segment_rows).to_csv(output / "segment_summary.csv", index=False)
    daily = pd.concat(daily_frames, ignore_index=True)
    daily.to_csv(output / "daily_direction_metrics.csv", index=False)
    bootstrap_sensitivity(
        daily,
        base_seed=int(config["evaluation"]["bootstrap"]["seed"]),
        replicates=int(config["evaluation"]["bootstrap"]["replicates"]),
    ).to_csv(output / "rank_ic_bootstrap_sensitivity.csv", index=False)
    for group_column, frames in grouped.items():
        pd.concat(frames, ignore_index=True).to_csv(
            output / f"{group_column}_metrics.csv", index=False
        )

    distribution_frames: list[pd.DataFrame] = []
    lag_frames: list[pd.DataFrame] = []
    sampling: list[dict[str, Any]] = []
    target_distributions: list[dict[str, Any]] = []
    materialization_path = (
        root / config["immutable_data_inputs"]["materialization_config"]["path"]
    )
    for period, bounds in periods.items():
        distribution, lag, evidence, target_distribution = sampled_feature_drift(
            config_path=materialization_path,
            period=period,
            bounds=bounds,
            signals_per_slot=signals_per_slot,
            rows_per_signal=rows_per_signal,
        )
        distribution_frames.append(distribution)
        lag_frames.append(lag)
        sampling.append(evidence)
        target_distributions.append(target_distribution)
    pd.concat(distribution_frames, ignore_index=True).to_csv(
        output / "feature_distribution_by_period.csv", index=False
    )
    pd.concat(lag_frames, ignore_index=True).to_csv(
        output / "lookback_missingness_by_period_lag_bucket.csv", index=False
    )
    pd.DataFrame(target_distributions).to_csv(
        output / "target_distribution_by_period.csv", index=False
    )

    generated = sorted(
        path for path in output.iterdir() if path.name != "manifest.json"
    )
    manifest = {
        "schema_version": "cross_sectional_alpha_v5_frozen_best_diagnostic_closure_v1",
        "experiment_id": config["experiment_id"],
        "decision": "DIAGNOSTIC_CLOSURE_COMPLETE_FORMAL_V5_FAIL_UNCHANGED",
        "formal_training_manifest_sha256": sha256_file(training / "manifest.json"),
        "formal_checkpoint_sha256": sha256_file(training / "best.pt"),
        "formal_model_training_executed": False,
        "checkpoint_selection_executed": False,
        "april_or_later_read": False,
        "latest_date_exclusive": CUTOFF,
        "multi_horizon_refit_strategy_backtest_trading_remote_push_executed": False,
        "single_horizon_note": "The proposed 4-of-7 RMSE-skill gate is inapplicable; V5 has only the frozen 120m horizon.",
        "feature_drift_sampling": sampling,
        "inputs": inputs,
        "files": [
            {
                "path": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in generated
        ],
    }
    json_dump(output / "manifest.json", manifest)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/frozen_best_diagnostic_closure"
        ),
    )
    parser.add_argument("--signals-per-slot", type=int, default=4)
    parser.add_argument("--rows-per-signal", type=int, default=24)
    args = parser.parse_args()
    if args.signals_per_slot < 1 or args.rows_per_signal < 1:
        raise DiagnosticError("sampling parameters must be positive")
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    run(
        root,
        output.resolve(),
        signals_per_slot=args.signals_per_slot,
        rows_per_signal=args.rows_per_signal,
    )


if __name__ == "__main__":
    main()
