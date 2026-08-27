"""Independent evaluation primitives for the V5 infrastructure-clean experiment.

The functions in this module intentionally do not call the V1--V4 metric helpers.
That keeps the V5 verifier independent from the code that writes training metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


class V5EvaluationError(RuntimeError):
    """Raised when an evaluation population or contract is invalid."""


IDENTITY_COLUMNS = ("calendar_index", "symbol_position")
GLOBAL_REQUIRED_COLUMNS = (
    *IDENTITY_COLUMNS,
    "date",
    "prediction",
    "target",
    "raw_target",
)
PAIRED_METRICS = ("rank_ic", "top10_minus_middle", "top20_minus_middle")
POPULATION_COLUMNS = (
    *IDENTITY_COLUMNS,
    "date",
    "prediction",
    "signal_population_member",
    "price_outcome_observed",
    "execution_state",
)


@dataclass(frozen=True)
class BootstrapSpec:
    """Finite non-circular moving-block bootstrap specification."""

    block_length: int = 5
    replicates: int = 5000
    seed: int = 20260822
    lower_quantile: float = 0.05
    interval_lower_quantile: float = 0.025
    interval_upper_quantile: float = 0.975

    def validate(self) -> None:
        if self.block_length <= 0:
            raise V5EvaluationError("bootstrap block_length must be positive")
        if self.replicates <= 0:
            raise V5EvaluationError("bootstrap replicates must be positive")
        quantiles = (
            self.lower_quantile,
            self.interval_lower_quantile,
            self.interval_upper_quantile,
        )
        if not all(0.0 <= value <= 1.0 for value in quantiles):
            raise V5EvaluationError("bootstrap quantiles must be in [0, 1]")
        if self.interval_lower_quantile >= self.interval_upper_quantile:
            raise V5EvaluationError("bootstrap interval quantiles are reversed")


@dataclass
class EvaluationBundle:
    """JSON summary plus independently derived signal/day tables."""

    summary: dict[str, Any]
    signal_tables: dict[str, pd.DataFrame]
    daily_tables: dict[str, pd.DataFrame]


def bootstrap_spec_from_mapping(value: Mapping[str, Any]) -> BootstrapSpec:
    """Parse the explicit V5 bootstrap mapping without accepting string aliases."""

    interval = value.get("interval_quantiles", (0.025, 0.975))
    if not isinstance(interval, Sequence) or len(interval) != 2:
        raise V5EvaluationError("bootstrap interval_quantiles must have two values")
    result = BootstrapSpec(
        block_length=int(
            value.get("block_length_sessions", value.get("block_length", 5))
        ),
        replicates=int(value.get("replicates", 5000)),
        seed=int(value.get("seed", 20260822)),
        lower_quantile=float(value.get("lower_quantile", 0.05)),
        interval_lower_quantile=float(interval[0]),
        interval_upper_quantile=float(interval[1]),
    )
    result.validate()
    return result


def noncircular_moving_block_indices(
    population_size: int,
    *,
    block_length: int,
    replicates: int,
    seed: int,
) -> np.ndarray:
    """Draw ordinary moving blocks without wrapping the last day to the first.

    Each complete block is a contiguous slice from the observed ordered series.
    The concatenated draw is truncated to ``population_size``.  This differs from
    the prior circular implementation, which used modulo arithmetic.
    """

    if population_size <= 0:
        raise V5EvaluationError("bootstrap population must not be empty")
    if block_length <= 0 or replicates <= 0:
        raise V5EvaluationError("bootstrap block_length/replicates must be positive")
    effective = min(int(block_length), int(population_size))
    blocks = math.ceil(population_size / effective)
    maximum_start = population_size - effective
    rng = np.random.default_rng(seed)
    starts = rng.integers(
        0,
        maximum_start + 1,
        size=(replicates, blocks),
        endpoint=False,
    )
    offsets = np.arange(effective, dtype=np.int64)[None, None, :]
    indices = starts[:, :, None] + offsets
    return indices.reshape(replicates, -1)[:, :population_size]


def noncircular_moving_block_summary(
    values: np.ndarray,
    *,
    spec: BootstrapSpec,
) -> dict[str, float | int]:
    """Bootstrap the ordered finite daily series and report honest intervals."""

    spec.validate()
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        raise V5EvaluationError("bootstrap received no finite observations")
    indices = noncircular_moving_block_indices(
        len(finite),
        block_length=spec.block_length,
        replicates=spec.replicates,
        seed=spec.seed,
    )
    draws = finite[indices].mean(axis=1)
    return {
        "dates": len(finite),
        "mean": float(finite.mean()),
        "one_sided_lower_95": float(np.quantile(draws, spec.lower_quantile)),
        "one_sided_upper_95": float(np.quantile(draws, 1.0 - spec.lower_quantile)),
        "two_sided_lower_95": float(np.quantile(draws, spec.interval_lower_quantile)),
        "two_sided_upper_95": float(np.quantile(draws, spec.interval_upper_quantile)),
        "bootstrap_probability_positive": float((draws > 0).mean()),
    }


def _require_finite_frame(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    required = tuple(columns)
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise V5EvaluationError(f"prediction schema is missing columns: {missing}")
    if frame.empty:
        raise V5EvaluationError("prediction population is empty")
    numeric = [name for name in required if name != "date"]
    for name in numeric:
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise V5EvaluationError(f"prediction column is non-finite: {name}")
    if frame["date"].isna().any():
        raise V5EvaluationError("prediction date contains missing values")


def _require_unique_population(frame: pd.DataFrame) -> None:
    if frame.duplicated(list(IDENTITY_COLUMNS)).any():
        raise V5EvaluationError("prediction identity contains duplicate rows")
    date_count = frame.groupby("calendar_index", sort=False)["date"].nunique()
    if not bool((date_count == 1).all()):
        raise V5EvaluationError("one signal time maps to multiple dates")


def validate_full_prediction_population(frame: pd.DataFrame) -> pd.Series:
    """Validate the full signal-time PIT population before outcome masking.

    Future outcome/execution state may describe a row, but may never decide
    whether that row is present in the prediction file.
    """

    missing = sorted(set(POPULATION_COLUMNS) - set(frame.columns))
    if missing:
        raise V5EvaluationError(f"full prediction population is missing: {missing}")
    if frame.empty:
        raise V5EvaluationError("full prediction population is empty")
    _require_unique_population(frame)
    prediction = pd.to_numeric(frame["prediction"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(prediction).all():
        raise V5EvaluationError("full-population predictions must all be finite")
    population = frame["signal_population_member"]
    if population.isna().any() or bool(population.ne(True).any()):
        raise V5EvaluationError(
            "prediction file omitted or retained a non-member instead of the full PIT population"
        )
    observed = frame["price_outcome_observed"]
    if observed.isna().any():
        raise V5EvaluationError("price_outcome_observed contains missing values")
    observed = observed.astype(bool)
    if not bool(observed.any()):
        raise V5EvaluationError("no observed price outcomes are available")
    if frame["execution_state"].isna().any():
        raise V5EvaluationError("execution_state contains missing values")
    for name in ("target", "raw_target"):
        if name not in frame.columns:
            raise V5EvaluationError(f"full prediction population is missing: {name}")
        values = pd.to_numeric(frame.loc[observed, name], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if not np.isfinite(values).all():
            raise V5EvaluationError(f"observed outcome is non-finite: {name}")
    return observed


def outcome_population_diagnostics(
    frame: pd.DataFrame,
    *,
    normal_execution_states: Sequence[str] = ("NORMAL",),
    blocked_execution_states: Sequence[str] = (
        "ENTRY_LIMIT_LOCKED",
        "TARGET_LIMIT_LOCKED",
    ),
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Report blocked/censored incidence across full-population score deciles."""

    observed = validate_full_prediction_population(frame)
    normal = {str(value) for value in normal_execution_states}
    blocked = {str(value) for value in blocked_execution_states}
    if not normal:
        raise V5EvaluationError("normal_execution_states must not be empty")
    work = frame.loc[
        :,
        [
            "calendar_index",
            "date",
            "prediction",
            "price_outcome_observed",
            "execution_state",
        ],
    ].copy()
    score_pct = work.groupby("calendar_index", sort=False)["prediction"].rank(
        method="average", pct=True
    )
    work["score_decile"] = np.ceil(score_pct * 10).clip(1, 10).astype(np.int8)
    work["observed"] = observed.to_numpy(dtype=bool)
    work["censored"] = ~work["observed"]
    work["blocked"] = work["execution_state"].astype(str).isin(blocked)
    work["non_normal"] = ~work["execution_state"].astype(str).isin(normal)
    decile = (
        work.groupby("score_decile", sort=True, observed=True)
        .agg(
            rows=("prediction", "size"),
            observed_rows=("observed", "sum"),
            censored_rows=("censored", "sum"),
            blocked_rows=("blocked", "sum"),
            non_normal_rows=("non_normal", "sum"),
        )
        .reset_index()
    )
    decile["observed_rate"] = decile["observed_rows"] / decile["rows"]
    decile["censored_rate"] = decile["censored_rows"] / decile["rows"]
    decile["blocked_rate"] = decile["blocked_rows"] / decile["rows"]
    decile["non_normal_rate"] = decile["non_normal_rows"] / decile["rows"]
    state = (
        work.groupby(["score_decile", "execution_state"], sort=True, observed=True)
        .size()
        .rename("rows")
        .reset_index()
    )
    state["rate_within_decile"] = state["rows"] / state.groupby(
        "score_decile", observed=True
    )["rows"].transform("sum")
    counts = work["execution_state"].astype(str).value_counts(sort=False)
    summary = {
        "identity": "full_signal_time_PIT_population_before_outcome_mask",
        "rows": len(work),
        "observed_rows": int(work["observed"].sum()),
        "censored_rows": int(work["censored"].sum()),
        "blocked_rows": int(work["blocked"].sum()),
        "non_normal_rows": int(work["non_normal"].sum()),
        "observed_rate": float(work["observed"].mean()),
        "censored_rate": float(work["censored"].mean()),
        "blocked_rate": float(work["blocked"].mean()),
        "non_normal_rate": float(work["non_normal"].mean()),
        "normal_execution_states": sorted(normal),
        "blocked_execution_states": sorted(blocked),
        "execution_state_counts": {
            str(name): int(value) for name, value in counts.items()
        },
        "score_decile_population": "full_PIT_population_not_observed_subset",
    }
    return summary, decile, state


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def point_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    """Independently recompute finite point and direction diagnostics."""

    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if not len(target) or target.shape != prediction.shape:
        raise V5EvaluationError("point metric population shape is invalid")
    if not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise V5EvaluationError("point metric population is non-finite")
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
    target_centered = target - target.mean()
    prediction_centered = prediction - prediction.mean()
    pearson_denominator = math.sqrt(
        float(np.square(target_centered).sum() * np.square(prediction_centered).sum())
    )
    return {
        "rows": len(target),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "mae": float(np.abs(error).mean()),
        "bias": float(error.mean()),
        "pearson": float(
            np.dot(target_centered, prediction_centered) / pearson_denominator
        )
        if pearson_denominator
        else 0.0,
        "accuracy": float((truth == predicted).mean()),
        "balanced_accuracy": _finite_or_none((recall_up + recall_down) / 2),
        "mcc": float((tp * tn - fp * fn) / denominator) if denominator else 0.0,
        "target_mean": float(target.mean()),
        "target_std": float(target.std(ddof=0)),
        "target_up_rate": float(truth.mean()),
        "prediction_mean": float(prediction.mean()),
        "prediction_std": float(prediction.std(ddof=0)),
        "prediction_up_rate": float(predicted.mean()),
    }


def _rank_correlation_by_group(
    frame: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    score_column: str,
    target_column: str,
) -> pd.Series:
    grouped = frame.groupby(list(group_columns), sort=False, observed=True)
    score_rank = grouped[score_column].rank(method="average", pct=True)
    target_rank = grouped[target_column].rank(method="average", pct=True)
    keys = [frame[name].to_numpy() for name in group_columns]
    work = pd.DataFrame(
        {
            **{name: values for name, values in zip(group_columns, keys, strict=True)},
            "score_rank": score_rank.to_numpy(dtype=np.float64),
            "target_rank": target_rank.to_numpy(dtype=np.float64),
        }
    )
    centers = work.groupby(list(group_columns), sort=False, observed=True)[
        ["score_rank", "target_rank"]
    ].transform("mean")
    score_delta = work["score_rank"].to_numpy() - centers["score_rank"].to_numpy()
    target_delta = work["target_rank"].to_numpy() - centers["target_rank"].to_numpy()
    work["product"] = score_delta * target_delta
    work["score_square"] = np.square(score_delta)
    work["target_square"] = np.square(target_delta)
    aggregated = work.groupby(list(group_columns), sort=False, observed=True)[
        ["product", "score_square", "target_square"]
    ].sum()
    denominator = np.sqrt(aggregated["score_square"] * aggregated["target_square"])
    result = aggregated["product"] / denominator.replace(0.0, np.nan)
    result.name = "rank_ic"
    return result


def _pearson_by_group(
    frame: pd.DataFrame,
    *,
    group_column: str,
    left_column: str,
    right_column: str,
) -> pd.Series:
    grouped = frame.groupby(group_column, sort=False)
    left_centered = frame[left_column] - grouped[left_column].transform("mean")
    right_centered = frame[right_column] - grouped[right_column].transform("mean")
    temporary = (
        pd.DataFrame(
            {
                group_column: frame[group_column].to_numpy(),
                "product": left_centered.to_numpy() * right_centered.to_numpy(),
                "left_square": np.square(left_centered.to_numpy()),
                "right_square": np.square(right_centered.to_numpy()),
            }
        )
        .groupby(group_column, sort=False)
        .sum()
    )
    denominator = np.sqrt(temporary["left_square"] * temporary["right_square"])
    result = temporary["product"] / denominator.replace(0.0, np.nan)
    result.name = "correlation"
    return result


def cross_sectional_metrics(
    frame: pd.DataFrame,
    *,
    bootstrap: BootstrapSpec,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Recompute ranking/tail metrics without survivor-defined score buckets.

    When the V5 population columns are present, score percentiles and all tail
    identities are formed on the complete signal-time PIT population first.
    Returns are then averaged only over observed price outcomes inside those
    already-frozen buckets.  A future censored/blocked state therefore cannot
    move another stock into Top10/Top20/Middle.
    """

    full_population = set(POPULATION_COLUMNS).issubset(frame.columns)
    if full_population:
        observed_mask = validate_full_prediction_population(frame)
        work = frame.copy()
    else:
        _require_finite_frame(frame, GLOBAL_REQUIRED_COLUMNS)
        _require_unique_population(frame)
        observed_mask = pd.Series(True, index=frame.index)
        work = frame.copy()
    bootstrap.validate()
    grouped = work.groupby("calendar_index", sort=False)
    work["score_pct_full_population"] = grouped["prediction"].rank(
        method="average", pct=True
    )
    work["outcome_observed"] = observed_mask.to_numpy(dtype=bool)
    observed = work.loc[work["outcome_observed"]].copy()
    observed["target_pct_observed_population"] = observed.groupby(
        "calendar_index", sort=False
    )["target"].rank(method="average", pct=True)
    rank_ic = _rank_correlation_by_group(
        observed,
        group_columns=("calendar_index",),
        score_column="prediction",
        target_column="target",
    )
    full_score_correlation = _pearson_by_group(
        observed,
        group_column="calendar_index",
        left_column="score_pct_full_population",
        right_column="target_pct_observed_population",
    )
    work["top10"] = work["score_pct_full_population"] > 0.9
    work["top20"] = work["score_pct_full_population"] > 0.8
    work["middle"] = work["score_pct_full_population"].between(
        0.4, 0.6, inclusive="both"
    )
    work["bottom10"] = work["score_pct_full_population"] <= 0.1
    rows: list[dict[str, Any]] = []
    for calendar_index, value in work.groupby("calendar_index", sort=False):
        observed_value = value.loc[value["outcome_observed"]].copy()
        observed_value["target_pct_observed_population"] = observed_value[
            "target"
        ].rank(method="average", pct=True)
        observed_value["actual_top10"] = (
            observed_value["target_pct_observed_population"] > 0.9
        )
        buckets: dict[str, tuple[pd.DataFrame, int]] = {}
        for bucket in ("top10", "top20", "middle", "bottom10"):
            total_rows = int(value[bucket].sum())
            selected = observed_value.loc[observed_value[bucket]]
            buckets[bucket] = selected, total_rows

        def bucket_mean(
            bucket: str,
            column: str,
            bucket_values: Mapping[str, tuple[pd.DataFrame, int]] = buckets,
        ) -> float:
            selected, _ = bucket_values[bucket]
            return float(selected[column].mean()) if len(selected) else math.nan

        def bucket_coverage(
            bucket: str,
            bucket_values: Mapping[str, tuple[pd.DataFrame, int]] = buckets,
        ) -> float:
            selected, total_rows = bucket_values[bucket]
            return len(selected) / total_rows if total_rows else math.nan

        top10, top10_total = buckets["top10"]
        top20, top20_total = buckets["top20"]
        middle, middle_total = buckets["middle"]
        bottom10, bottom10_total = buckets["bottom10"]
        rows.append(
            {
                "calendar_index": int(calendar_index),
                "date": str(value["date"].iloc[0]),
                "rows": len(value),
                "observed_outcome_rows": len(observed_value),
                "rank_ic": float(rank_ic.get(calendar_index, np.nan)),
                "full_score_pct_vs_observed_target_rank": float(
                    full_score_correlation.get(calendar_index, np.nan)
                ),
                "top10_target": bucket_mean("top10", "target"),
                "top20_target": bucket_mean("top20", "target"),
                "middle_target": bucket_mean("middle", "target"),
                "bottom10_target": bucket_mean("bottom10", "target"),
                "top10_absolute": bucket_mean("top10", "raw_target"),
                "top10_precision": float(top10["actual_top10"].mean())
                if len(top10)
                else math.nan,
                "top10_full_population_rows": top10_total,
                "top20_full_population_rows": top20_total,
                "middle_full_population_rows": middle_total,
                "bottom10_full_population_rows": bottom10_total,
                "top10_observed_rows": len(top10),
                "top20_observed_rows": len(top20),
                "middle_observed_rows": len(middle),
                "bottom10_observed_rows": len(bottom10),
                "top10_coverage": bucket_coverage("top10"),
                "top20_coverage": bucket_coverage("top20"),
                "middle_coverage": bucket_coverage("middle"),
                "bottom10_coverage": bucket_coverage("bottom10"),
                "score_std": float(value["prediction"].std(ddof=0)),
            }
        )
    signal = pd.DataFrame(rows)
    signal["top10_minus_middle"] = signal["top10_target"] - signal["middle_target"]
    signal["top20_minus_middle"] = signal["top20_target"] - signal["middle_target"]
    daily = signal.groupby("date", sort=True).mean(numeric_only=True).reset_index()
    rank = noncircular_moving_block_summary(
        daily["rank_ic"].to_numpy(dtype=np.float64), spec=bootstrap
    )
    rank_values = daily["rank_ic"].dropna().to_numpy(dtype=np.float64)
    score_target_values = (
        daily["full_score_pct_vs_observed_target_rank"]
        .dropna()
        .to_numpy(dtype=np.float64)
    )
    summary = {
        "signal_timestamps": len(signal),
        "official_sessions": len(daily),
        "ranking_population_identity": (
            "full_signal_time_PIT_score_buckets_then_observed_price_outcome_payoff"
            if full_population
            else "all_rows_observed_legacy_compatible"
        ),
        "rank_ic_identity": "observed_outcome_rank_ic",
        "daily_rank_ic": float(rank_values.mean()) if len(rank_values) else None,
        "observed_outcome_daily_rank_ic": float(rank_values.mean())
        if len(rank_values)
        else None,
        "full_score_pct_vs_observed_target_rank": float(score_target_values.mean())
        if len(score_target_values)
        else None,
        "daily_rank_ic_std": float(rank_values.std(ddof=1))
        if len(rank_values) > 1
        else None,
        "daily_icir": float(rank_values.mean() / rank_values.std(ddof=1))
        if len(rank_values) > 1 and rank_values.std(ddof=1) > 0
        else None,
        "daily_rank_ic_block_lower_95": rank["one_sided_lower_95"],
        "daily_rank_ic_block_two_sided_lower_95": rank["two_sided_lower_95"],
        "daily_rank_ic_block_two_sided_upper_95": rank["two_sided_upper_95"],
        "top10_minus_middle": _finite_or_none(daily["top10_minus_middle"].mean()),
        "top20_minus_middle": _finite_or_none(daily["top20_minus_middle"].mean()),
        "top10_actual_absolute_return": _finite_or_none(daily["top10_absolute"].mean()),
        "top10_precision": _finite_or_none(daily["top10_precision"].mean()),
        "top10_lift": _finite_or_none(daily["top10_precision"].mean() / 0.1),
        "top10_target": _finite_or_none(daily["top10_target"].mean()),
        "middle_target": _finite_or_none(daily["middle_target"].mean()),
        "bottom10_target": _finite_or_none(daily["bottom10_target"].mean()),
        "score_std": _finite_or_none(daily["score_std"].mean()),
        "top10_coverage": _finite_or_none(daily["top10_coverage"].mean()),
        "top20_coverage": _finite_or_none(daily["top20_coverage"].mean()),
        "middle_coverage": _finite_or_none(daily["middle_coverage"].mean()),
        "bottom10_coverage": _finite_or_none(daily["bottom10_coverage"].mean()),
        "top10_empty_signal_rate": float((signal["top10_observed_rows"] == 0).mean()),
        "top20_empty_signal_rate": float((signal["top20_observed_rows"] == 0).mean()),
        "middle_empty_signal_rate": float((signal["middle_observed_rows"] == 0).mean()),
        "bottom10_empty_signal_rate": float(
            (signal["bottom10_observed_rows"] == 0).mean()
        ),
        "top10_low_coverage_signal_rate_lt_0p8": float(
            (signal["top10_coverage"] < 0.8).mean()
        ),
        "top20_low_coverage_signal_rate_lt_0p8": float(
            (signal["top20_coverage"] < 0.8).mean()
        ),
        "bootstrap_identity": "noncircular_moving_block",
    }
    return summary, signal, daily


def within_industry_rank_metrics(
    frame: pd.DataFrame,
    *,
    score_column: str,
    target_column: str,
    bootstrap: BootstrapSpec,
    minimum_rows_per_industry_cell: int,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute genuine signal-time-within-industry Spearman correlations.

    This is deliberately different from ranking a residual score over the full
    stock pool.  Each eligible ``signal time x industry`` cell is ranked on its
    own, industries are averaged within a signal time, and signal times are then
    averaged within a session.
    """

    required = (
        *IDENTITY_COLUMNS,
        "date",
        "industry_id",
        score_column,
        target_column,
    )
    _require_finite_frame(frame, required)
    if minimum_rows_per_industry_cell < 2:
        raise V5EvaluationError("within-industry minimum rows must be at least two")
    work = frame.loc[:, list(dict.fromkeys(required))].copy()
    work = work.loc[work["industry_id"] > 0].copy()
    sizes = work.groupby(["calendar_index", "industry_id"], sort=False, observed=True)[
        target_column
    ].transform("size")
    work = work.loc[sizes >= minimum_rows_per_industry_cell].copy()
    if work.empty:
        raise V5EvaluationError("no eligible within-industry cells")
    rank_ic = _rank_correlation_by_group(
        work,
        group_columns=("calendar_index", "industry_id"),
        score_column=score_column,
        target_column=target_column,
    ).rename("rank_ic")
    cell_rows = (
        work.groupby(["calendar_index", "industry_id"], sort=False, observed=True)
        .agg(date=("date", "first"), rows=(target_column, "size"))
        .join(rank_ic)
        .reset_index()
    )
    finite_cells = cell_rows.loc[np.isfinite(cell_rows["rank_ic"])].copy()
    if finite_cells.empty:
        raise V5EvaluationError("within-industry correlations are all undefined")
    signal = (
        finite_cells.groupby(["calendar_index", "date"], sort=False)
        .agg(
            rank_ic=("rank_ic", "mean"),
            eligible_industries=("industry_id", "size"),
            eligible_rows=("rows", "sum"),
        )
        .reset_index()
    )
    daily = signal.groupby("date", sort=True).mean(numeric_only=True).reset_index()
    rank = noncircular_moving_block_summary(
        daily["rank_ic"].to_numpy(dtype=np.float64), spec=bootstrap
    )
    summary = {
        "identity": "rank_within_signal_time_and_industry_then_equal_industry_signal_day",
        "score_column": score_column,
        "target_column": target_column,
        "minimum_rows_per_industry_cell": int(minimum_rows_per_industry_cell),
        "eligible_rows": int(finite_cells["rows"].sum()),
        "eligible_industry_cells": len(finite_cells),
        "signal_timestamps": len(signal),
        "official_sessions": len(daily),
        "daily_rank_ic": float(daily["rank_ic"].mean()),
        "daily_rank_ic_block_lower_95": rank["one_sided_lower_95"],
        "daily_rank_ic_block_two_sided_lower_95": rank["two_sided_lower_95"],
        "daily_rank_ic_block_two_sided_upper_95": rank["two_sided_upper_95"],
        "bootstrap_identity": "noncircular_moving_block",
    }
    return summary, finite_cells, signal, daily


def evaluate_prediction_frame(
    frame: pd.DataFrame,
    *,
    bootstrap: BootstrapSpec,
    minimum_rows_per_industry_cell: int = 5,
    within_industry_score_column: str = "residual_prediction",
    within_industry_target_column: str = "residual_target",
    normal_execution_states: Sequence[str] = ("NORMAL",),
    blocked_execution_states: Sequence[str] = (
        "ENTRY_LIMIT_LOCKED",
        "TARGET_LIMIT_LOCKED",
    ),
) -> EvaluationBundle:
    """Build explicitly named final-global, residual-global and within-industry views."""

    observed_mask = validate_full_prediction_population(frame)
    population_summary, outcome_decile, outcome_state = outcome_population_diagnostics(
        frame,
        normal_execution_states=normal_execution_states,
        blocked_execution_states=blocked_execution_states,
    )
    global_summary, global_signal, global_daily = cross_sectional_metrics(
        frame, bootstrap=bootstrap
    )
    residual_columns = ("residual_prediction", "residual_target")
    if not set(residual_columns).issubset(frame.columns):
        raise V5EvaluationError("V5 evaluation requires explicit residual columns")
    residual = frame.copy()
    residual["prediction"] = frame["residual_prediction"].to_numpy()
    residual["target"] = frame["residual_target"].to_numpy()
    residual["raw_target"] = residual["target"]
    residual_summary, residual_signal, residual_daily = cross_sectional_metrics(
        residual,
        bootstrap=BootstrapSpec(**{**bootstrap.__dict__, "seed": bootstrap.seed + 1}),
    )
    within_summary, cells, within_signal, within_daily = within_industry_rank_metrics(
        frame.loc[observed_mask],
        score_column=within_industry_score_column,
        target_column=within_industry_target_column,
        bootstrap=BootstrapSpec(**{**bootstrap.__dict__, "seed": bootstrap.seed + 2}),
        minimum_rows_per_industry_cell=minimum_rows_per_industry_cell,
    )
    return EvaluationBundle(
        summary={
            "outcome_population": population_summary,
            "point": point_metrics(
                frame.loc[observed_mask, "target"],
                frame.loc[observed_mask, "prediction"],
            ),
            "global": global_summary,
            "residual_global": residual_summary,
            "within_industry": within_summary,
        },
        signal_tables={
            "global": global_signal,
            "residual_global": residual_signal,
            "within_industry_cells": cells,
            "within_industry": within_signal,
            "outcome_score_decile": outcome_decile,
            "execution_state_by_score_decile": outcome_state,
        },
        daily_tables={
            "global": global_daily,
            "residual_global": residual_daily,
            "within_industry": within_daily,
        },
    )


def align_comparator_population(
    candidate: pd.DataFrame,
    comparator: pd.DataFrame,
    *,
    score_column: str,
    population_policy: str = "exact",
    minimum_candidate_coverage: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Align a configured comparator score onto the candidate outcome population."""

    if set(POPULATION_COLUMNS).issubset(candidate.columns):
        validate_full_prediction_population(candidate)
    else:
        _require_finite_frame(candidate, GLOBAL_REQUIRED_COLUMNS)
        _require_unique_population(candidate)
    needed = {*IDENTITY_COLUMNS, score_column}
    missing = sorted(needed - set(comparator.columns))
    if missing:
        raise V5EvaluationError(f"comparator schema is missing columns: {missing}")
    if comparator.duplicated(list(IDENTITY_COLUMNS)).any():
        raise V5EvaluationError("comparator identity contains duplicate rows")
    left = candidate.sort_values(list(IDENTITY_COLUMNS), ignore_index=True)
    right = comparator.sort_values(list(IDENTITY_COLUMNS), ignore_index=True)
    if population_policy == "exact":
        if len(left) != len(right) or not np.array_equal(
            left.loc[:, IDENTITY_COLUMNS].to_numpy(),
            right.loc[:, IDENTITY_COLUMNS].to_numpy(),
        ):
            raise V5EvaluationError("comparator population is not exactly paired")
        aligned = left.copy()
        aligned["prediction"] = right[score_column].to_numpy(dtype=np.float64)
        for target_name in ("target", "raw_target"):
            if target_name not in right:
                continue
            expected = left[target_name].to_numpy(dtype=np.float64)
            actual = right[target_name].to_numpy(dtype=np.float64)
            finite = np.isfinite(expected) & np.isfinite(actual)
            if not finite.any() or not np.allclose(
                expected[finite], actual[finite], rtol=0.0, atol=2e-8
            ):
                raise V5EvaluationError(
                    f"comparator target identity drift: {target_name}"
                )
    elif population_policy in ("intersection", "exact_identity_intersection"):
        comparator_columns = [*IDENTITY_COLUMNS, score_column]
        comparator_columns.extend(
            name
            for name in ("target", "raw_target")
            if name in right and name != score_column
        )
        joined = left.merge(
            right.loc[:, list(dict.fromkeys(comparator_columns))],
            on=list(IDENTITY_COLUMNS),
            how="inner",
            validate="one_to_one",
            suffixes=("", "_comparator"),
        )
        coverage = len(joined) / len(left)
        if coverage < minimum_candidate_coverage:
            raise V5EvaluationError(
                f"comparator intersection coverage {coverage:.6f} is below contract"
            )
        candidate_columns = [name for name in left.columns if name in joined.columns]
        aligned = joined.loc[:, candidate_columns].copy()
        comparator_name = (
            f"{score_column}_comparator"
            if score_column in GLOBAL_REQUIRED_COLUMNS
            else score_column
        )
        aligned["prediction"] = joined[comparator_name].to_numpy(dtype=np.float64)
        for target_name in ("target", "raw_target"):
            comparator_target = f"{target_name}_comparator"
            if comparator_target not in joined:
                continue
            expected = joined[target_name].to_numpy(dtype=np.float64)
            actual = joined[comparator_target].to_numpy(dtype=np.float64)
            finite = np.isfinite(expected) & np.isfinite(actual)
            if not finite.any() or not np.allclose(
                expected[finite], actual[finite], rtol=0.0, atol=2e-8
            ):
                raise V5EvaluationError(
                    f"comparator common-population target drift: {target_name}"
                )
    else:
        raise V5EvaluationError(
            f"unknown comparator population policy: {population_policy}"
        )
    score = aligned["prediction"].to_numpy(dtype=np.float64)
    if not np.isfinite(score).all():
        raise V5EvaluationError("comparator score contains non-finite values")
    identity = {
        "population_policy": population_policy,
        "candidate_rows": len(candidate),
        "comparator_rows": len(comparator),
        "paired_rows": len(aligned),
        "candidate_coverage": float(len(aligned) / len(candidate)),
    }
    return aligned, identity


def compare_daily_metrics(
    candidate_daily: pd.DataFrame,
    comparator_daily: pd.DataFrame,
    *,
    comparator_name: str,
    segment: str,
    bootstrap: BootstrapSpec,
) -> list[dict[str, Any]]:
    """Compute paired candidate-minus-comparator daily deltas."""

    left = candidate_daily.set_index("date")
    right = comparator_daily.set_index("date")
    if not left.index.is_unique or not right.index.is_unique:
        raise V5EvaluationError("paired daily table has duplicate dates")
    if not left.index.equals(right.index):
        raise V5EvaluationError(
            f"candidate/comparator daily identity drift: {comparator_name}/{segment}"
        )
    rows: list[dict[str, Any]] = []
    for number, metric in enumerate(PAIRED_METRICS):
        delta = left[metric].to_numpy(dtype=np.float64) - right[metric].to_numpy(
            dtype=np.float64
        )
        finite = np.isfinite(delta)
        if not finite.all():
            raise V5EvaluationError(
                f"paired metric contains undefined dates: {comparator_name}/{segment}/{metric}"
            )
        result = noncircular_moving_block_summary(
            delta,
            spec=BootstrapSpec(
                **{**bootstrap.__dict__, "seed": bootstrap.seed + number}
            ),
        )
        rows.append(
            {
                "comparator": comparator_name,
                "segment": segment,
                "metric": metric,
                "candidate_mean": float(left[metric].mean()),
                "comparator_mean": float(right[metric].mean()),
                "mean_delta": result["mean"],
                "block_lower_95": result["one_sided_lower_95"],
                "block_two_sided_lower_95": result["two_sided_lower_95"],
                "block_two_sided_upper_95": result["two_sided_upper_95"],
                "bootstrap_probability_positive": result[
                    "bootstrap_probability_positive"
                ],
                "dates": result["dates"],
                "bootstrap_identity": "noncircular_moving_block",
            }
        )
    return rows


def evaluate_comparator(
    candidate: pd.DataFrame,
    candidate_bundle: EvaluationBundle,
    comparator: pd.DataFrame,
    *,
    comparator_name: str,
    segment: str,
    score_column: str,
    bootstrap: BootstrapSpec,
    population_policy: str = "exact",
    minimum_candidate_coverage: float = 1.0,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate one configured comparator on a paired target population."""

    aligned, identity = align_comparator_population(
        candidate,
        comparator,
        score_column=score_column,
        population_policy=population_policy,
        minimum_candidate_coverage=minimum_candidate_coverage,
    )
    # Intersection comparisons must use the identical full score population for both sides.
    if population_policy in ("intersection", "exact_identity_intersection"):
        candidate_for_comparison = candidate.merge(
            aligned.loc[:, list(IDENTITY_COLUMNS)],
            on=list(IDENTITY_COLUMNS),
            how="inner",
            validate="one_to_one",
        )
        _, _, candidate_daily = cross_sectional_metrics(
            candidate_for_comparison,
            bootstrap=BootstrapSpec(
                **{**bootstrap.__dict__, "seed": bootstrap.seed + 50}
            ),
        )
    else:
        candidate_daily = candidate_bundle.daily_tables["global"]
    summary, signal, daily = cross_sectional_metrics(
        aligned,
        bootstrap=BootstrapSpec(**{**bootstrap.__dict__, "seed": bootstrap.seed + 100}),
    )
    comparisons = compare_daily_metrics(
        candidate_daily,
        daily,
        comparator_name=comparator_name,
        segment=segment,
        bootstrap=BootstrapSpec(**{**bootstrap.__dict__, "seed": bootstrap.seed + 200}),
    )
    return {"population": identity, "global": summary}, signal, daily, comparisons


def checkpoint_selection_key(
    row: Mapping[str, Any], spec: Mapping[str, Any]
) -> tuple[float, float, float]:
    """Return Top20-primary, Top10/earlier-step tie-break key after Rank-IC gate."""

    primary = str(spec.get("primary_field", "valid_top20_minus_middle"))
    rank_field = str(spec.get("rank_ic_constraint_field", "valid_daily_rank_ic"))
    top10 = str(spec.get("top10_tiebreak_field", "valid_top10_minus_middle"))
    step_field = str(spec.get("step_field", "global_step"))
    minimum_rank = float(spec.get("minimum_rank_ic", 0.0))
    constraint_operator = str(spec.get("constraint_operator", "gt"))
    values = (
        row.get(primary),
        row.get(rank_field),
        row.get(top10),
        row.get(step_field),
    )
    if any(value is None or not np.isfinite(float(value)) for value in values):
        raise V5EvaluationError("checkpoint selector row is missing a finite field")
    if constraint_operator not in {"gt", "ge"}:
        raise V5EvaluationError("unsupported Rank-IC constraint operator")
    rank_value = float(row[rank_field])
    violates = (
        rank_value <= minimum_rank
        if constraint_operator == "gt"
        else rank_value < minimum_rank
    )
    if violates:
        raise V5EvaluationError("checkpoint violates the Rank-IC constraint")
    return float(row[primary]), float(row[top10]), -float(row[step_field])


def select_checkpoint(
    rows: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]
) -> tuple[Mapping[str, Any], tuple[float, float, float]]:
    """Select a checkpoint without silently falling back past the Rank-IC gate."""

    eligible: list[tuple[tuple[float, float, float], Mapping[str, Any]]] = []
    for row in rows:
        try:
            key = checkpoint_selection_key(row, spec)
        except V5EvaluationError:
            continue
        eligible.append((key, row))
    if not eligible:
        raise V5EvaluationError("no checkpoint satisfies the Rank-IC constraint")
    key, row = max(eligible, key=lambda item: item[0])
    return row, key


def _compare(value: float, operator: str, threshold: float) -> bool:
    operations = {
        "gt": lambda left, right: left > right,
        "ge": lambda left, right: left >= right,
        "lt": lambda left, right: left < right,
        "le": lambda left, right: left <= right,
    }
    if operator not in operations:
        raise V5EvaluationError(f"unsupported gate operator: {operator}")
    return bool(operations[operator](value, threshold))


def evaluate_gate(
    candidate: Mapping[str, EvaluationBundle],
    comparisons: pd.DataFrame,
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate only pre-registered config requirements and derive the decision."""

    requirements = spec.get("requirements")
    if not isinstance(requirements, list) or not requirements:
        raise V5EvaluationError("terminal gate requires a non-empty requirements list")
    details: list[dict[str, Any]] = []
    for requirement in requirements:
        name = str(requirement["name"])
        source = str(requirement["source"])
        segments = [str(value) for value in requirement["segments"]]
        operator = str(requirement.get("operator", "gt"))
        threshold = float(requirement.get("threshold", 0.0))
        minimum_passes = int(requirement.get("minimum_passes", len(segments)))
        values: list[dict[str, Any]] = []
        if source == "candidate":
            component = str(requirement.get("component", "global"))
            field = str(requirement["field"])
            for segment in segments:
                if segment not in candidate:
                    raise V5EvaluationError(
                        f"gate candidate segment is missing: {segment}"
                    )
                section = candidate[segment].summary.get(component)
                if not isinstance(section, Mapping) or field not in section:
                    raise V5EvaluationError(
                        f"gate candidate metric is missing: {segment}/{component}/{field}"
                    )
                value = float(section[field])
                values.append(
                    {
                        "segment": segment,
                        "value": value,
                        "pass": _compare(value, operator, threshold),
                    }
                )
        elif source == "comparison":
            comparator = str(requirement["comparator"])
            metric = str(requirement["metric"])
            field = str(requirement["field"])
            for segment in segments:
                selected = comparisons.loc[
                    (comparisons["comparator"] == comparator)
                    & (comparisons["segment"] == segment)
                    & (comparisons["metric"] == metric)
                ]
                if len(selected) != 1 or field not in selected.columns:
                    raise V5EvaluationError(
                        f"gate comparison metric is missing: {comparator}/{segment}/{metric}/{field}"
                    )
                value = float(selected.iloc[0][field])
                values.append(
                    {
                        "segment": segment,
                        "value": value,
                        "pass": _compare(value, operator, threshold),
                    }
                )
        else:
            raise V5EvaluationError(f"unsupported gate source: {source}")
        passed = sum(bool(item["pass"]) for item in values)
        if minimum_passes < 0 or minimum_passes > len(values):
            raise V5EvaluationError(
                f"invalid minimum_passes for gate requirement: {name}"
            )
        details.append(
            {
                "name": name,
                "source": source,
                "operator": operator,
                "threshold": threshold,
                "minimum_passes": minimum_passes,
                "actual_passes": passed,
                "pass": passed >= minimum_passes,
                "values": values,
            }
        )
    overall = all(bool(item["pass"]) for item in details)
    pass_decision = spec.get("pass_decision")
    fail_decision = spec.get("fail_decision")
    if not isinstance(pass_decision, str) or not isinstance(fail_decision, str):
        raise V5EvaluationError(
            "terminal gate must configure pass/fail decision strings"
        )
    if pass_decision == fail_decision:
        raise V5EvaluationError("terminal gate pass/fail decisions must differ")
    return {
        "pass": overall,
        "decision": pass_decision if overall else fail_decision,
        "requirements": details,
    }


__all__ = [
    "GLOBAL_REQUIRED_COLUMNS",
    "IDENTITY_COLUMNS",
    "PAIRED_METRICS",
    "BootstrapSpec",
    "EvaluationBundle",
    "V5EvaluationError",
    "align_comparator_population",
    "bootstrap_spec_from_mapping",
    "checkpoint_selection_key",
    "compare_daily_metrics",
    "cross_sectional_metrics",
    "evaluate_comparator",
    "evaluate_gate",
    "evaluate_prediction_frame",
    "noncircular_moving_block_indices",
    "noncircular_moving_block_summary",
    "point_metrics",
    "select_checkpoint",
    "within_industry_rank_metrics",
]
