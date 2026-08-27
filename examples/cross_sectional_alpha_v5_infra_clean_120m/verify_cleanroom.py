#!/usr/bin/env python3
"""Post-hoc clean-room verifier for the frozen V5 120-minute experiment.

This executable deliberately does not import any V5 evaluation, selection, or
verification helper.  It reads only the frozen prediction artifacts, the
configured full-population reference, the same-population Ridge predictions,
the loss curve, and the training manifest.  All population, metric, bootstrap,
selection, and terminal-gate calculations below are local implementations made
from pandas/numpy/pyarrow primitives.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


class CleanroomVerificationError(RuntimeError):
    """Raised when frozen evidence cannot be verified without assumptions."""


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"
IDENTITY = ("calendar_index", "symbol_position")
SEGMENTS = ("select_valid", "february", "march")
PERIOD_NAMES = {
    "select_valid": "january",
    "february": "february",
    "march": "march",
}
REQUIRED_PREDICTION_COLUMNS = {
    *IDENTITY,
    "date",
    "prediction",
    "target",
    "raw_target",
    "signal_population_member",
    "price_outcome_observed",
    "execution_state",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CleanroomVerificationError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def json_default(value: object) -> object:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=json_default,
    ).encode("utf-8")
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(payload + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def cleanroom_import_audit(path: Path) -> dict[str, Any]:
    """Prove that this implementation imports no project evaluation code."""

    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module or "")
    forbidden = sorted(name for name in modules if name == "qlib" or name.startswith("qlib."))
    require(not forbidden, f"clean-room verifier imports project code: {forbidden}")
    return {
        "stdlib_or_base_library_imports": sorted(modules),
        "qlib_imports": forbidden,
        "shared_v5_metric_or_gate_helpers_imported": False,
    }


def parquet_date_bounds(path: Path) -> tuple[str, str]:
    """Obtain fail-closed date bounds from Parquet row-group statistics."""

    parquet = pq.ParquetFile(path)
    names = parquet.schema_arrow.names
    require("date" in names, f"Parquet lacks date column: {path}")
    column = names.index("date")
    minima: list[str] = []
    maxima: list[str] = []
    for number in range(parquet.metadata.num_row_groups):
        statistics = parquet.metadata.row_group(number).column(column).statistics
        require(
            statistics is not None and statistics.has_min_max,
            f"Parquet date statistics unavailable: {path}",
        )

        def decode(value: object) -> str:
            return value.decode("utf-8") if isinstance(value, bytes) else str(value)

        minima.append(decode(statistics.min))
        maxima.append(decode(statistics.max))
    require(bool(minima), f"Parquet has no row groups: {path}")
    return min(minima), max(maxima)


def segment_bounds(config: Mapping[str, Any], segment: str) -> tuple[str, str]:
    protocol = config["time_protocol"]
    value = (
        protocol[segment]
        if segment == "select_valid"
        else protocol["development_stress"][segment]
    )
    require(isinstance(value, list) and len(value) == 2, f"invalid bounds: {segment}")
    return str(value[0]), str(value[1])


def read_bounded_parquet(
    path: Path, *, start: str, end: str, unread_cutoff: str
) -> pd.DataFrame:
    require(path.is_file(), f"input absent: {path}")
    minimum, maximum = parquet_date_bounds(path)
    require(minimum >= start, f"input starts before segment boundary: {path}")
    require(maximum < end, f"input reaches segment end: {path}")
    require(maximum < unread_cutoff, f"refusing April-or-later input: {path}")
    frame = pd.read_parquet(path)
    require(
        frame["date"].astype(str).ge(start).all()
        and frame["date"].astype(str).lt(end).all()
        and frame["date"].astype(str).lt(unread_cutoff).all(),
        f"row-level date boundary drift: {path}",
    )
    return frame


def _allclose(left: pd.Series, right: pd.Series, *, atol: float = 2e-8) -> bool:
    a = pd.to_numeric(left, errors="coerce").to_numpy(dtype=np.float64)
    b = pd.to_numeric(right, errors="coerce").to_numpy(dtype=np.float64)
    return bool(np.allclose(a, b, rtol=0.0, atol=atol, equal_nan=True))


def validate_candidate_population(
    candidate: pd.DataFrame,
    reference_path: Path,
    *,
    period: str,
) -> dict[str, Any]:
    """Check exact mature PIT identity, observed mask, outcomes, and state."""

    missing = sorted(REQUIRED_PREDICTION_COLUMNS - set(candidate.columns))
    require(not missing, f"candidate schema missing: {missing}")
    require(not candidate.empty, "candidate population is empty")
    require(
        not candidate.duplicated(list(IDENTITY)).any(),
        "candidate population has duplicate identities",
    )
    require(
        candidate["signal_population_member"].notna().all()
        and candidate["signal_population_member"].astype(bool).all(),
        "candidate omitted or added a non-population row",
    )
    prediction = pd.to_numeric(candidate["prediction"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    require(np.isfinite(prediction).all(), "candidate prediction is non-finite")
    require(candidate["price_outcome_observed"].notna().all(), "observed mask is null")
    observed = candidate["price_outcome_observed"].astype(bool)
    require(bool(observed.any()), "candidate has no observed outcomes")
    for name in ("target", "raw_target"):
        values = pd.to_numeric(candidate[name], errors="coerce")
        require(
            np.isfinite(values.loc[observed].to_numpy(dtype=np.float64)).all(),
            f"observed candidate {name} is non-finite",
        )
        require(values.loc[~observed].isna().all(), f"unobserved {name} is not null")

    reference_columns = [
        "signal_offset",
        "symbol_position",
        "signal_date",
        "signal_time_population_member",
        "period_mature",
        "price_outcome_observed",
        "execution_state",
        "expanded_pool_relative_return",
        "price_return",
    ]
    reference = pd.read_parquet(
        reference_path,
        columns=reference_columns,
        filters=[("period", "==", period), ("period_mature", "==", True)],
    ).rename(columns={"signal_offset": "calendar_index"})
    require(not reference.empty, f"empty PIT reference period: {period}")
    require(
        reference["signal_time_population_member"].astype(bool).all(),
        "reference contains a non-population row",
    )
    require(reference["period_mature"].astype(bool).all(), "reference maturity drift")
    require(
        not reference.duplicated(list(IDENTITY)).any(),
        "reference population has duplicate identities",
    )
    left = candidate.sort_values(list(IDENTITY), ignore_index=True)
    right = reference.sort_values(list(IDENTITY), ignore_index=True)
    require(
        len(left) == len(right)
        and np.array_equal(
            left.loc[:, IDENTITY].to_numpy(), right.loc[:, IDENTITY].to_numpy()
        ),
        "candidate is not the exact mature full PIT population",
    )
    require(
        np.array_equal(
            left["price_outcome_observed"].astype(bool).to_numpy(),
            right["price_outcome_observed"].astype(bool).to_numpy(),
        ),
        "candidate observed mask differs from PIT reference",
    )
    require(
        np.array_equal(
            left["execution_state"].astype(str).to_numpy(),
            right["execution_state"].astype(str).to_numpy(),
        ),
        "candidate execution state differs from PIT reference",
    )
    expected_dates = pd.to_datetime(right["signal_date"]).dt.strftime("%Y-%m-%d")
    require(
        np.array_equal(left["date"].astype(str).to_numpy(), expected_dates.to_numpy()),
        "candidate signal date differs from PIT reference",
    )
    observed_sorted = left["price_outcome_observed"].astype(bool)
    require(
        _allclose(
            left.loc[observed_sorted, "target"],
            right.loc[observed_sorted, "expanded_pool_relative_return"],
        ),
        "candidate relative target differs from PIT reference",
    )
    require(
        _allclose(
            left.loc[observed_sorted, "raw_target"],
            right.loc[observed_sorted, "price_return"],
        ),
        "candidate raw target differs from PIT reference",
    )
    zero_signal = (
        left.assign(_observed=observed_sorted.to_numpy())
        .groupby("calendar_index", sort=False)["_observed"]
        .sum()
        .eq(0)
    )
    return {
        "rows": len(left),
        "signals": int(left["calendar_index"].nunique()),
        "observed_rows": int(observed_sorted.sum()),
        "censored_rows": int((~observed_sorted).sum()),
        "observed_rate": float(observed_sorted.mean()),
        "zero_supervision_signals": int(zero_signal.sum()),
        "exact_mature_pit_identity": True,
        "exact_observed_mask": True,
        "exact_target_and_raw_target": True,
        "reference_sha256": sha256_file(reference_path),
    }


def validate_ridge_population(
    candidate: pd.DataFrame, ridge: pd.DataFrame, *, score_column: str
) -> dict[str, Any]:
    needed = {*IDENTITY, score_column, "price_outcome_observed", "target", "raw_target"}
    missing = sorted(needed - set(ridge.columns))
    require(not missing, f"Ridge schema missing: {missing}")
    require(not ridge.duplicated(list(IDENTITY)).any(), "Ridge duplicate identities")
    left = candidate.sort_values(list(IDENTITY), ignore_index=True)
    right = ridge.sort_values(list(IDENTITY), ignore_index=True)
    require(
        len(left) == len(right)
        and np.array_equal(
            left.loc[:, IDENTITY].to_numpy(), right.loc[:, IDENTITY].to_numpy()
        ),
        "Ridge population is not exactly paired",
    )
    require(
        np.array_equal(
            left["price_outcome_observed"].astype(bool).to_numpy(),
            right["price_outcome_observed"].astype(bool).to_numpy(),
        ),
        "Ridge observed mask differs from candidate",
    )
    require(_allclose(left["target"], right["target"]), "Ridge target identity drift")
    require(
        _allclose(left["raw_target"], right["raw_target"]),
        "Ridge raw target identity drift",
    )
    score = pd.to_numeric(right[score_column], errors="coerce").to_numpy(
        dtype=np.float64
    )
    require(np.isfinite(score).all(), "Ridge score is non-finite")
    aligned = left.copy()
    aligned["prediction"] = score
    return {
        "rows": len(aligned),
        "exact_identity": True,
        "exact_observed_mask": True,
        "exact_target_identity": True,
        "aligned": aligned,
    }


def rank_ic_by_signal(observed: pd.DataFrame) -> pd.Series:
    grouped = observed.groupby("calendar_index", sort=False)
    score_rank = grouped["prediction"].rank(method="average", pct=True)
    target_rank = grouped["target"].rank(method="average", pct=True)
    work = pd.DataFrame(
        {
            "calendar_index": observed["calendar_index"].to_numpy(),
            "score": score_rank.to_numpy(dtype=np.float64),
            "target": target_rank.to_numpy(dtype=np.float64),
        }
    )
    centers = work.groupby("calendar_index", sort=False)[["score", "target"]].transform(
        "mean"
    )
    score = work["score"].to_numpy() - centers["score"].to_numpy()
    target = work["target"].to_numpy() - centers["target"].to_numpy()
    work["product"] = score * target
    work["score_square"] = np.square(score)
    work["target_square"] = np.square(target)
    sums = work.groupby("calendar_index", sort=False)[
        ["product", "score_square", "target_square"]
    ].sum()
    denominator = np.sqrt(sums["score_square"] * sums["target_square"])
    return (sums["product"] / denominator.replace(0.0, np.nan)).rename("rank_ic")


def metric_tables(frame: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute observed RankIC and payoff for full-population score buckets."""

    work = frame.copy()
    observed_mask = work["price_outcome_observed"].astype(bool)
    work["score_pct"] = work.groupby("calendar_index", sort=False)["prediction"].rank(
        method="average", pct=True
    )
    work["top10"] = work["score_pct"] > 0.9
    work["top20"] = work["score_pct"] > 0.8
    work["middle"] = work["score_pct"].between(0.4, 0.6, inclusive="both")
    work["observed"] = observed_mask.to_numpy()
    observed = work.loc[work["observed"]].copy()
    rank_ic = rank_ic_by_signal(observed)

    rows: list[dict[str, Any]] = []
    for signal, cell in work.groupby("calendar_index", sort=False):
        observed_cell = cell.loc[cell["observed"]]

        def bucket(
            name: str,
            full_cell: pd.DataFrame = cell,
            observed_rows: pd.DataFrame = observed_cell,
        ) -> tuple[float, int, int, float]:
            total = int(full_cell[name].sum())
            selected = observed_rows.loc[observed_rows[name], "target"]
            count = len(selected)
            mean = float(selected.mean()) if count else math.nan
            coverage = count / total if total else math.nan
            return mean, total, count, coverage

        top10, top10_total, top10_observed, top10_coverage = bucket("top10")
        top20, top20_total, top20_observed, top20_coverage = bucket("top20")
        middle, middle_total, middle_observed, middle_coverage = bucket("middle")
        rows.append(
            {
                "calendar_index": int(signal),
                "date": str(cell["date"].iloc[0]),
                "rank_ic": float(rank_ic.get(signal, np.nan)),
                "top10_target": top10,
                "top20_target": top20,
                "middle_target": middle,
                "top10_minus_middle": top10 - middle,
                "top20_minus_middle": top20 - middle,
                "top10_full_population_rows": top10_total,
                "top20_full_population_rows": top20_total,
                "middle_full_population_rows": middle_total,
                "top10_observed_rows": top10_observed,
                "top20_observed_rows": top20_observed,
                "middle_observed_rows": middle_observed,
                "top10_coverage": top10_coverage,
                "top20_coverage": top20_coverage,
                "middle_coverage": middle_coverage,
            }
        )
    signal_table = pd.DataFrame(rows)
    daily = signal_table.groupby("date", sort=True).mean(numeric_only=True).reset_index()
    summary = {
        "rows": len(work),
        "observed_rows": int(observed_mask.sum()),
        "signal_timestamps": len(signal_table),
        "official_sessions": len(daily),
        "daily_rank_ic": float(daily["rank_ic"].mean()),
        "top10_minus_middle": float(daily["top10_minus_middle"].mean()),
        "top20_minus_middle": float(daily["top20_minus_middle"].mean()),
        "top10_coverage": float(daily["top10_coverage"].mean()),
        "top20_coverage": float(daily["top20_coverage"].mean()),
        "middle_coverage": float(daily["middle_coverage"].mean()),
        "bucket_identity": "full_PIT_population_score_percentile_before_observed_mask",
        "rank_ic_identity": "observed_outcome_Spearman_within_signal_then_daily_mean",
    }
    return summary, daily


def moving_block_draws(
    values: np.ndarray, *, block_length: int, replicates: int, seed: int
) -> np.ndarray:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    require(len(finite) > 0, "bootstrap has no finite observations")
    require(block_length > 0 and replicates > 0, "invalid bootstrap size")
    effective = min(int(block_length), len(finite))
    blocks = math.ceil(len(finite) / effective)
    maximum_start = len(finite) - effective
    rng = np.random.default_rng(seed)
    starts = rng.integers(
        0, maximum_start + 1, size=(replicates, blocks), endpoint=False
    )
    offsets = np.arange(effective, dtype=np.int64)[None, None, :]
    indices = (starts[:, :, None] + offsets).reshape(replicates, -1)[:, : len(finite)]
    return finite[indices].mean(axis=1)


def bootstrap_summary(
    values: np.ndarray, *, bootstrap: Mapping[str, Any], seed: int
) -> dict[str, Any]:
    draws = moving_block_draws(
        values,
        block_length=int(bootstrap["block_length_sessions"]),
        replicates=int(bootstrap["replicates"]),
        seed=seed,
    )
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    interval = bootstrap["interval_quantiles"]
    lower = float(bootstrap["lower_quantile"])
    return {
        "dates": len(finite),
        "mean": float(finite.mean()),
        "one_sided_lower_95": float(np.quantile(draws, lower)),
        "one_sided_upper_95": float(np.quantile(draws, 1.0 - lower)),
        "two_sided_lower_95": float(np.quantile(draws, float(interval[0]))),
        "two_sided_upper_95": float(np.quantile(draws, float(interval[1]))),
        "bootstrap_probability_positive": float((draws > 0).mean()),
        "identity": "ordinary_noncircular_moving_block",
    }


def select_best(
    curve: Sequence[Mapping[str, Any]], spec: Mapping[str, Any]
) -> dict[str, Any]:
    primary = str(spec["primary_field"])
    rank_field = str(spec["rank_ic_constraint_field"])
    top10 = str(spec["top10_tiebreak_field"])
    step_field = str(spec["step_field"])
    threshold = float(spec["minimum_rank_ic"])
    operator = str(spec["constraint_operator"])
    require(operator in {"gt", "ge"}, "unsupported selection operator")
    eligible: list[tuple[tuple[float, float, float], Mapping[str, Any]]] = []
    for row in curve:
        if row.get("selectable", True) is False or int(row.get(step_field, 0)) <= 0:
            continue
        values = [row.get(name) for name in (primary, rank_field, top10, step_field)]
        if any(value is None or not np.isfinite(float(value)) for value in values):
            continue
        rank_value = float(row[rank_field])
        if (operator == "gt" and rank_value <= threshold) or (
            operator == "ge" and rank_value < threshold
        ):
            continue
        key = (float(row[primary]), float(row[top10]), -float(row[step_field]))
        eligible.append((key, row))
    require(bool(eligible), "no selectable checkpoint")
    key, selected = max(eligible, key=lambda value: value[0])
    return {
        "best_step": int(selected[step_field]),
        "selection_key": list(key),
        "eligible_checkpoints": len(eligible),
        "selected_curve_row": dict(selected),
    }


def paired_metric(
    candidate: pd.DataFrame,
    ridge: pd.DataFrame,
    *,
    metric: str,
    bootstrap: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    left = candidate.set_index("date")
    right = ridge.set_index("date")
    require(left.index.is_unique and right.index.is_unique, "daily date is duplicated")
    require(left.index.equals(right.index), "candidate/Ridge daily dates differ")
    delta = left[metric].to_numpy(dtype=np.float64) - right[metric].to_numpy(
        dtype=np.float64
    )
    require(np.isfinite(delta).all(), f"paired {metric} delta is non-finite")
    result = bootstrap_summary(delta, bootstrap=bootstrap, seed=seed)
    return {
        "metric": metric,
        "candidate_mean": float(left[metric].mean()),
        "comparator_mean": float(right[metric].mean()),
        "mean_delta": result["mean"],
        "block_lower_95": result["one_sided_lower_95"],
        "block_two_sided_lower_95": result["two_sided_lower_95"],
        "block_two_sided_upper_95": result["two_sided_upper_95"],
        "bootstrap_probability_positive": result["bootstrap_probability_positive"],
        "dates": result["dates"],
        "bootstrap_identity": result["identity"],
    }


def compare(value: float, operator: str, threshold: float) -> bool:
    operations = {
        "gt": lambda left, right: left > right,
        "ge": lambda left, right: left >= right,
        "lt": lambda left, right: left < right,
        "le": lambda left, right: left <= right,
    }
    require(operator in operations, f"unsupported gate operator: {operator}")
    return bool(operations[operator](value, threshold))


def evaluate_terminal_gate(
    candidate: Mapping[str, Mapping[str, Any]],
    paired: Mapping[str, Mapping[str, Mapping[str, Any]]],
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    details: list[dict[str, Any]] = []
    for requirement in spec["requirements"]:
        name = str(requirement["name"])
        source = str(requirement["source"])
        field = str(requirement["field"])
        operator = str(requirement["operator"])
        threshold = float(requirement["threshold"])
        segments = [str(value) for value in requirement["segments"]]
        values: list[dict[str, Any]] = []
        for segment_name in segments:
            if source == "candidate":
                value = float(candidate[segment_name][field])
            elif source == "comparison":
                require(
                    requirement["comparator"] == "same_population_Ridge",
                    "clean-room gate accepts only same-population Ridge",
                )
                value = float(paired[segment_name][str(requirement["metric"])][field])
            else:
                raise CleanroomVerificationError(f"unknown gate source: {source}")
            values.append(
                {
                    "segment": segment_name,
                    "value": value,
                    "pass": compare(value, operator, threshold),
                }
            )
        minimum = int(requirement.get("minimum_passes", len(values)))
        actual = sum(bool(value["pass"]) for value in values)
        details.append(
            {
                "name": name,
                "source": source,
                "operator": operator,
                "threshold": threshold,
                "minimum_passes": minimum,
                "actual_passes": actual,
                "pass": actual >= minimum,
                "values": values,
            }
        )
    passed = all(bool(value["pass"]) for value in details)
    return {
        "pass": passed,
        "decision": spec["pass_decision"] if passed else spec["fail_decision"],
        "requirements": details,
    }


def metric_differences(
    recomputed_segments: Mapping[str, Mapping[str, Any]],
    recomputed_paired: Mapping[str, Mapping[str, Mapping[str, Any]]],
    recomputed_gate: Mapping[str, Any],
    training: Mapping[str, Any],
    *,
    tolerance: float,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []

    def add(label: str, recomputed: float, reported: float) -> None:
        difference = abs(float(recomputed) - float(reported))
        rows.append(
            {
                "metric": label,
                "recomputed": float(recomputed),
                "reported": float(reported),
                "absolute_difference": difference,
                "within_tolerance": difference <= tolerance,
            }
        )

    for segment_name in SEGMENTS:
        reported = training["segments"][segment_name]["global"]
        current = recomputed_segments[segment_name]
        for cleanroom_name, reported_name in (
            ("daily_rank_ic", "daily_rank_ic"),
            ("daily_rank_ic_block_lower_95", "daily_rank_ic_block_lower_95"),
            ("top10_minus_middle", "top10_minus_middle"),
            ("top20_minus_middle", "top20_minus_middle"),
            ("top20_coverage", "top20_coverage"),
        ):
            add(
                f"{segment_name}/candidate/{cleanroom_name}",
                current[cleanroom_name],
                reported[reported_name],
            )
        for metric in ("rank_ic", "top20_minus_middle"):
            reported_rows = [
                value
                for value in training["comparisons"]
                if value["comparator"] == "same_population_Ridge"
                and value["segment"] == segment_name
                and value["metric"] == metric
            ]
            require(len(reported_rows) == 1, f"reported paired metric missing: {segment_name}/{metric}")
            for field in ("candidate_mean", "comparator_mean", "mean_delta", "block_lower_95"):
                add(
                    f"{segment_name}/paired_{metric}/{field}",
                    recomputed_paired[segment_name][metric][field],
                    reported_rows[0][field],
                )
    maximum = max(value["absolute_difference"] for value in rows)
    require(all(bool(value["within_tolerance"]) for value in rows), "clean-room metric drift")
    require(recomputed_gate == training["gate"], "clean-room gate payload drift")
    require(recomputed_gate["decision"] == training["decision"], "clean-room decision drift")
    return {
        "metric_tolerance": tolerance,
        "maximum_absolute_difference": maximum,
        "all_metrics_within_tolerance": True,
        "gate_payload_exact": True,
        "formal_decision_exact": True,
        "details": rows,
    }


def verify_cleanroom(config_path: Path = DEFAULT_CONFIG, *, write: bool = True) -> dict[str, Any]:
    config_path = config_path.resolve()
    root = config_path.parents[2]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    require(
        config.get("schema_version") == "cross_sectional_alpha_v5_infra_clean_120m_config_v1"
        and config.get("experiment_id") == "cross_sectional_alpha_v5_infra_clean_120m",
        "unexpected V5 config identity",
    )
    authority = config["authority"]
    require(authority["april_or_later_read"] is False, "April boundary is open")
    require(
        authority["multi_horizon"] is False
        and authority["refit_strategy_backtest_trading_remote_push"] is False,
        "clean-room scope exceeds authorization",
    )
    evaluation = config["evaluation"]
    require(tuple(evaluation["segments"]) == SEGMENTS, "segment contract drift")
    unread_cutoff = str(evaluation["unread_cutoff"])
    require(unread_cutoff == "2026-04-01", "unexpected unread cutoff")
    artifact_root = resolve(root, config["roots"]["artifact_root"])
    training_root = artifact_root / str(evaluation["training_subdirectory"])
    training_path = training_root / str(evaluation["training_manifest"])
    curve_path = training_root / str(evaluation["loss_curve"])
    require(training_path.is_file() and curve_path.is_file(), "frozen training evidence absent")
    training = json.loads(training_path.read_text(encoding="utf-8"))
    curve = json.loads(curve_path.read_text(encoding="utf-8"))
    require(isinstance(curve, list) and curve, "loss curve is empty")

    selection = select_best(curve, config["training"]["selection"])
    require(selection["best_step"] == int(training["best_step"]), "best step drift")
    require(selection["selection_key"] == training["best_selection_key"], "selection key drift")

    bootstrap = evaluation["bootstrap"]
    base_seed = int(bootstrap["seed"])
    candidate_summaries: dict[str, dict[str, Any]] = {}
    ridge_summaries: dict[str, dict[str, Any]] = {}
    candidate_daily: dict[str, pd.DataFrame] = {}
    ridge_daily: dict[str, pd.DataFrame] = {}
    paired: dict[str, dict[str, dict[str, Any]]] = {}
    populations: dict[str, dict[str, Any]] = {}
    input_files: dict[str, dict[str, Any]] = {
        "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
        "training_manifest": {"path": str(training_path), "sha256": sha256_file(training_path)},
        "loss_curve": {"path": str(curve_path), "sha256": sha256_file(curve_path)},
    }
    ridge_spec = evaluation["comparators"]["same_population_Ridge"]
    require(
        ridge_spec["population_policy"] == "exact"
        and ridge_spec["gate_eligible"] is True,
        "same-population Ridge contract drift",
    )
    for number, segment in enumerate(SEGMENTS):
        start, end = segment_bounds(config, segment)
        reference_spec = evaluation["population_references"][segment]
        reference_path = resolve(root, reference_spec["path"])
        require(reference_path.is_file(), f"population reference absent: {segment}")
        expected_filters = [
            ["period", "==", PERIOD_NAMES[segment]],
            ["period_mature", "==", True],
        ]
        require(
            reference_spec.get("filters") == expected_filters,
            f"population reference filters drift: {segment}",
        )
        candidate_path = training_root / evaluation["prediction_files"][segment]
        ridge_path = resolve(root, ridge_spec["prediction_files"][segment])
        candidate = read_bounded_parquet(
            candidate_path, start=start, end=end, unread_cutoff=unread_cutoff
        )
        ridge = read_bounded_parquet(
            ridge_path, start=start, end=end, unread_cutoff=unread_cutoff
        )
        population = validate_candidate_population(
            candidate, reference_path, period=PERIOD_NAMES[segment]
        )
        ridge_audit = validate_ridge_population(
            candidate, ridge, score_column=str(ridge_spec["score_column"])
        )
        ridge_aligned = ridge_audit.pop("aligned")
        candidate_summary, candidate_day = metric_tables(candidate)
        ridge_summary, ridge_day = metric_tables(ridge_aligned)
        rank_bootstrap = bootstrap_summary(
            candidate_day["rank_ic"].to_numpy(dtype=np.float64),
            bootstrap=bootstrap,
            seed=base_seed + 1000 * number,
        )
        candidate_summary["daily_rank_ic_block_lower_95"] = rank_bootstrap[
            "one_sided_lower_95"
        ]
        ridge_rank_bootstrap = bootstrap_summary(
            ridge_day["rank_ic"].to_numpy(dtype=np.float64),
            bootstrap=bootstrap,
            seed=base_seed + 200_000 + 1000 * number + 100,
        )
        ridge_summary["daily_rank_ic_block_lower_95"] = ridge_rank_bootstrap[
            "one_sided_lower_95"
        ]
        comparison_seed = base_seed + 200_000 + 1000 * number + 200
        paired[segment] = {
            "rank_ic": paired_metric(
                candidate_day,
                ridge_day,
                metric="rank_ic",
                bootstrap=bootstrap,
                seed=comparison_seed,
            ),
            "top20_minus_middle": paired_metric(
                candidate_day,
                ridge_day,
                metric="top20_minus_middle",
                bootstrap=bootstrap,
                seed=comparison_seed + 2,
            ),
        }
        candidate_summaries[segment] = candidate_summary
        ridge_summaries[segment] = ridge_summary
        candidate_daily[segment] = candidate_day
        ridge_daily[segment] = ridge_day
        populations[segment] = population | {"ridge": ridge_audit}
        input_files[f"candidate_{segment}"] = {
            "path": str(candidate_path),
            "bytes": candidate_path.stat().st_size,
            "sha256": sha256_file(candidate_path),
            "minimum_date": str(candidate["date"].min()),
            "maximum_date": str(candidate["date"].max()),
        }
        input_files[f"ridge_{segment}"] = {
            "path": str(ridge_path),
            "bytes": ridge_path.stat().st_size,
            "sha256": sha256_file(ridge_path),
            "minimum_date": str(ridge["date"].min()),
            "maximum_date": str(ridge["date"].max()),
        }
        input_files[f"population_reference_{segment}"] = {
            "path": str(reference_path),
            "bytes": reference_path.stat().st_size,
            "sha256": sha256_file(reference_path),
            "filters": expected_filters,
        }

    gate_inputs = {
        segment: {
            **candidate_summaries[segment],
            "daily_rank_ic_block_lower_95": candidate_summaries[segment][
                "daily_rank_ic_block_lower_95"
            ],
        }
        for segment in SEGMENTS
    }
    gate = evaluate_terminal_gate(gate_inputs, paired, config["terminal_gate"])
    differences = metric_differences(
        candidate_summaries,
        paired,
        gate,
        training,
        tolerance=float(evaluation["metric_tolerance"]),
    )
    script_path = Path(__file__).resolve()
    latest_date = max(
        value["maximum_date"]
        for name, value in input_files.items()
        if name.startswith(("candidate_", "ridge_"))
    )
    require(latest_date < unread_cutoff, "clean-room read crossed April boundary")
    result = {
        "schema_version": "cross_sectional_alpha_v5_cleanroom_verification_v1",
        "decision": "PASS_V5_CLEANROOM_METRIC_GATE_AND_BOUNDARY_VERIFICATION",
        "formal_training_decision": gate["decision"],
        "cleanroom_code": {
            "path": str(script_path.relative_to(root)),
            "sha256": sha256_file(script_path),
            "import_audit": cleanroom_import_audit(script_path),
            "not_part_of_frozen_21_file_identity": True,
        },
        "input_files": input_files,
        "selection": {
            "best_step": selection["best_step"],
            "selection_key": selection["selection_key"],
            "eligible_checkpoints": selection["eligible_checkpoints"],
            "matches_frozen_training_manifest": True,
        },
        "populations": populations,
        "segments": {
            segment: {
                "candidate": candidate_summaries[segment],
                "ridge": ridge_summaries[segment],
                "paired_candidate_minus_ridge": paired[segment],
            }
            for segment in SEGMENTS
        },
        "gate": gate,
        "reported_result_comparison": differences,
        "boundary": {
            "unread_cutoff": unread_cutoff,
            "latest_input_date": latest_date,
            "april_or_later_read": False,
            "multi_horizon_executed": False,
            "refit_strategy_backtest_trading_remote_push_executed": False,
        },
    }
    if write:
        output = artifact_root / "cleanroom_verification" / "manifest.json"
        atomic_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--no-write", action="store_true")
    arguments = parser.parse_args()
    result = verify_cleanroom(arguments.config, write=not arguments.no_write)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=json_default))


if __name__ == "__main__":
    main()
