"""Fit and evaluate all pre-registered cross-sectional stage-1 baselines."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v1.dataset import (
    CrossSectionalRawDataset,
    DYNAMIC_FEATURES,
    POOL_DYNAMIC_FEATURES,
    SLOW_FEATURES,
)
from qlib.contrib.data.cross_sectional_alpha_v1.metrics import (
    cross_sectional_metrics,
    point_metrics,
)
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file


ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = ROOT / "examples/cross_sectional_alpha_v1/baseline_contract.json"
BASE_WIDTH = 1 + 2 * (len(DYNAMIC_FEATURES) + len(SLOW_FEATURES))


class CrossSectionalBaselineError(RuntimeError):
    pass


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_bytes(canonical_json(value))
    os.replace(temporary, path)


def _atomic_npz(path: Path, **values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as stream:
        np.savez(stream, **values)
    os.replace(temporary, path)


def _load_contract() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Path]:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    if (
        contract.get("schema_version") != "cross_sectional_alpha_v1_baseline_contract_v1"
        or contract["authority"].get("read_before_exclusive") != "2026-04-01"
        or contract["authority"].get("patchtst_training") is not False
        or contract["authority"].get("april_or_later_read") is not False
    ):
        raise CrossSectionalBaselineError("baseline contract drift")
    config_path = ROOT / contract["config"]
    preparation_path = ROOT / contract["preparation_manifest"]
    scaler_path = ROOT / contract["train_scalers"]
    if sha256_file(config_path) != contract["config_sha256"]:
        raise CrossSectionalBaselineError("config byte drift")
    if sha256_file(preparation_path) != contract["preparation_manifest_sha256"]:
        raise CrossSectionalBaselineError("preparation byte drift")
    if sha256_file(scaler_path) != contract["train_scalers_sha256"]:
        raise CrossSectionalBaselineError("scaler byte drift")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    scalers = json.loads(scaler_path.read_text(encoding="utf-8"))
    output = ROOT / config["roots"]["artifact_root"] / "baselines"
    return contract, config, scalers, output


def _segments(config: dict[str, Any]) -> dict[str, tuple[str, str]]:
    time = config["time_protocol"]
    return {
        "train": tuple(time["train"]),
        "select_valid": tuple(time["select_valid"]),
        "february": tuple(time["temporal_transfer"]["february"]),
        "march": tuple(time["temporal_transfer"]["march"]),
    }


def _groups(dataset: CrossSectionalRawDataset) -> Iterator[tuple[int, int, int]]:
    positions = dataset.symbol_positions
    boundaries = np.r_[0, np.flatnonzero(np.diff(positions)) + 1, len(positions)]
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        yield int(positions[left]), int(left), int(right)


def _scaled(raw: np.ndarray, usable: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    values = np.asarray(raw, dtype=np.float64).copy()
    values = np.clip(values, float(stats["lower"]), float(stats["upper"]))
    values = (values - float(stats["median"])) / float(stats["iqr"])
    values[~usable] = 0.0
    return values


def _endpoint_design(
    dataset: CrossSectionalRawDataset,
    scalers: dict[str, Any],
    *,
    position: int,
    ends: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    arrays = dataset._arrays(position)
    count = len(ends)
    dynamic_values = np.zeros((count, len(DYNAMIC_FEATURES)), dtype=np.float64)
    dynamic_usable = np.zeros_like(dynamic_values, dtype=bool)
    raw_ret5 = np.zeros(count, dtype=np.float64)
    for column, feature in enumerate(DYNAMIC_FEATURES):
        if feature in POOL_DYNAMIC_FEATURES:
            raw = np.asarray(getattr(dataset.overlay, feature)[ends], dtype=np.float64)
            usable = np.isfinite(raw)
        else:
            raw = np.asarray(arrays[feature][ends], dtype=np.float64)
            usable = (
                (arrays[f"{feature}__available"][ends] > 0.5)
                & (arrays[f"{feature}__data_missing"][ends] <= 0.5)
                & np.isfinite(raw)
            )
        dynamic_values[:, column] = _scaled(raw, usable, scalers["dynamic"][feature])
        dynamic_usable[:, column] = usable
        if feature == "stock_ret_5":
            raw_ret5 = np.where(usable, raw, 0.0)
    slow_values = np.zeros((count, len(SLOW_FEATURES)), dtype=np.float64)
    slow_usable = np.zeros_like(slow_values, dtype=bool)
    session_ordinals = dataset.overlay.session_ordinal[ends]
    raw_turnover = np.full(count, np.nan, dtype=np.float64)
    raw_market_cap = np.full(count, np.nan, dtype=np.float64)
    for column, feature in enumerate(SLOW_FEATURES):
        if feature == "turnover_t1":
            raw = np.asarray(dataset.overlay.turnover_t1[position, session_ordinals], dtype=np.float64)
            usable = np.asarray(dataset.overlay.turnover_t1_available[position, session_ordinals], dtype=bool) & np.isfinite(raw)
            raw_turnover = np.where(usable, raw, np.nan)
        else:
            raw = np.asarray(arrays[feature][ends], dtype=np.float64)
            usable = (
                (arrays[f"{feature}__available"][ends] > 0.5)
                & (arrays[f"{feature}__data_missing"][ends] <= 0.5)
                & np.isfinite(raw)
            )
            if feature == "market_cap_log":
                raw_market_cap = np.where(usable, raw, np.nan)
        slow_values[:, column] = _scaled(raw, usable, scalers["slow"][feature])
        slow_usable[:, column] = usable
    base = np.column_stack(
        (
            np.ones(count, dtype=np.float64),
            dynamic_values,
            dynamic_usable.astype(np.float64),
            slow_values,
            slow_usable.astype(np.float64),
        )
    )
    if base.shape != (count, BASE_WIDTH) or not np.isfinite(base).all():
        raise CrossSectionalBaselineError("endpoint design drift")
    industry = arrays["industry_id"][ends].astype(np.int64)
    absolute = np.asarray(arrays[f"label_return_{dataset.horizon}"][ends], dtype=np.float64)
    center = np.asarray(dataset.overlay.label_pool_median[dataset.horizon][ends], dtype=np.float64)
    target = absolute - center
    target_stats = scalers["target"]
    standardized = (target - float(target_stats["median"])) / float(target_stats["iqr"])
    metadata = {
        "target": target,
        "standardized_target": standardized,
        "raw_target": absolute,
        "calendar_index": ends.astype(np.int32),
        "symbol_position": np.full(count, position, dtype=np.int32),
        "industry_id": industry.astype(np.int16),
        "minute_slot": arrays["minute_slot"][ends].astype(np.int16),
        "turnover_t1": raw_turnover,
        "market_cap_log": raw_market_cap,
        "ret5": raw_ret5,
    }
    return base, industry, metadata


def _fit_sufficient_statistics(
    dataset: CrossSectionalRawDataset,
    scalers: dict[str, Any],
    *,
    industry_vocab_size: int,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    width = BASE_WIDTH + industry_vocab_size
    gram = np.zeros((width, width), dtype=np.float64)
    cross = np.zeros(width, dtype=np.float64)
    rows = 0
    target_sum = 0.0
    for position, left, right in _groups(dataset):
        ends = dataset.ends[left:right]
        base, industry, metadata = _endpoint_design(
            dataset, scalers, position=position, ends=ends
        )
        target = metadata["standardized_target"]
        gram[:BASE_WIDTH, :BASE_WIDTH] += base.T @ base
        cross[:BASE_WIDTH] += base.T @ target
        for code in np.unique(industry):
            if not 0 <= code < industry_vocab_size:
                raise CrossSectionalBaselineError("industry outside vocabulary")
            active = industry == code
            sums = base[active].sum(axis=0)
            gram[:BASE_WIDTH, BASE_WIDTH + code] += sums
            gram[BASE_WIDTH + code, :BASE_WIDTH] += sums
            gram[BASE_WIDTH + code, BASE_WIDTH + code] += int(active.sum())
            cross[BASE_WIDTH + code] += float(target[active].sum())
        rows += len(target)
        target_sum += float(metadata["target"].sum())
    if rows != len(dataset) or not np.isfinite(gram).all() or not np.isfinite(cross).all():
        raise CrossSectionalBaselineError("Ridge sufficient statistics drift")
    return gram, cross, rows, target_sum / rows


def _solve(gram: np.ndarray, cross: np.ndarray, rows: int, alpha: float) -> np.ndarray:
    penalty = np.eye(len(cross), dtype=np.float64)
    penalty[0, 0] = 0.0
    system = gram / rows + float(alpha) * penalty
    rhs = cross / rows
    try:
        result = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        result = np.linalg.lstsq(system, rhs, rcond=None)[0]
    if not np.isfinite(result).all():
        raise CrossSectionalBaselineError("Ridge solution is non-finite")
    return result


def _population(
    dataset: CrossSectionalRawDataset,
    scalers: dict[str, Any],
) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {
        "base": np.empty((len(dataset), BASE_WIDTH), dtype=np.float32),
        "industry_id": np.empty(len(dataset), dtype=np.int16),
    }
    fields = (
        "target",
        "raw_target",
        "calendar_index",
        "symbol_position",
        "minute_slot",
        "turnover_t1",
        "market_cap_log",
        "ret5",
    )
    for field in fields:
        dtype = np.int32 if field in {"calendar_index", "symbol_position"} else np.int16 if field == "minute_slot" else np.float64
        result[field] = np.empty(len(dataset), dtype=dtype)
    for position, left, right in _groups(dataset):
        base, industry, metadata = _endpoint_design(
            dataset, scalers, position=position, ends=dataset.ends[left:right]
        )
        result["base"][left:right] = base.astype(np.float32)
        result["industry_id"][left:right] = industry.astype(np.int16)
        for field in fields:
            result[field][left:right] = metadata[field]
    return result


def _ridge_prediction(population: dict[str, np.ndarray], coefficient: np.ndarray, scalers: dict[str, Any]) -> np.ndarray:
    standardized = (
        population["base"].astype(np.float64) @ coefficient[:BASE_WIDTH]
        + coefficient[BASE_WIDTH + population["industry_id"].astype(np.int64)]
    )
    stats = scalers["target"]
    return standardized * float(stats["iqr"]) + float(stats["median"])


def _frame(dataset: CrossSectionalRawDataset, population: dict[str, np.ndarray], prediction: np.ndarray) -> pd.DataFrame:
    indices = population["calendar_index"].astype(np.int64)
    dates = dataset.provider.calendar[indices].normalize().strftime("%Y-%m-%d")
    return pd.DataFrame(
        {
            "calendar_index": indices,
            "date": dates,
            "prediction": prediction,
            "target": population["target"],
            "raw_target": population["raw_target"],
        }
    )


def _evaluate(
    dataset: CrossSectionalRawDataset,
    population: dict[str, np.ndarray],
    prediction: np.ndarray,
    contract: dict[str, Any],
    *,
    seed_offset: int,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    point = point_metrics(population["target"], prediction)
    bootstrap = contract["bootstrap"]
    cross, signal, daily = cross_sectional_metrics(
        _frame(dataset, population, prediction),
        block_length=int(bootstrap["block_length_sessions"]),
        bootstrap_replicates=int(bootstrap["replicates"]),
        bootstrap_seed=int(bootstrap["seed"]) + seed_offset,
    )
    return {"point": point, "cross_sectional": cross}, signal, daily


def _write_report(path: Path, report: dict[str, Any]) -> None:
    selected = report["ridge_selection"]
    rows = report["metrics"]
    lines = [
        "# Cross-sectional Alpha V1 Baseline Report",
        "",
        f"Decision: `{report['decision']}`",
        "",
        f"Selected Ridge alpha: `{selected['selected_alpha']}` on January Valid daily Rank IC.",
        "",
        "| Segment | Estimator | Daily Rank IC | Top10-Middle | Top10 absolute | RMSE | BAcc |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        cross = row["metrics"]["cross_sectional"]
        point = row["metrics"]["point"]
        def fmt(value: Any) -> str:
            return "N/A" if value is None else f"{float(value):.6f}"
        lines.append(
            f"| {row['segment']} | {row['estimator']} | {fmt(cross['daily_rank_ic'])} | "
            f"{fmt(cross['top10_minus_middle'])} | {fmt(cross['top10_actual_absolute_return'])} | "
            f"{fmt(point['rmse'])} | {fmt(point['balanced_accuracy'])} |"
        )
    lines.extend(
        (
            "",
            "ACC/BAcc/MCC are diagnostics for pool-relative direction, not stock absolute direction.",
            "No data at or after 2026-04-01 were read.",
            "",
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temporary, path)


def run() -> Path:
    contract, config, scalers, output = _load_contract()
    report_path = output / "baseline_report.json"
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("contract_sha256") != sha256_file(CONTRACT_PATH):
            raise CrossSectionalBaselineError("existing baseline contract drift")
        for path, key in (
            (report_path, "baseline_report_sha256"),
            (output / "ridge_coefficients.npz", "ridge_coefficients_sha256"),
            (output / "metrics.csv", "metrics_csv_sha256"),
        ):
            if not path.is_file() or sha256_file(path) != manifest[key]:
                raise CrossSectionalBaselineError("existing baseline byte drift")
        return manifest_path
    specs = _segments(config)
    datasets = {
        name: CrossSectionalRawDataset(
            config_path=ROOT / contract["config"], start=start, end=end, horizon=120, cache_capacity=8
        )
        for name, (start, end) in specs.items()
    }
    vocab_size = int(datasets["train"].provider.catalog["coverage"]["industry_vocabulary"])
    gram, cross, rows, train_mean = _fit_sufficient_statistics(
        datasets["train"], scalers, industry_vocab_size=vocab_size
    )
    alphas = [float(value) for value in contract["ridge"]["alpha_on_average_gram_candidates"]]
    coefficients = {alpha: _solve(gram, cross, rows, alpha) for alpha in alphas}
    valid_population = _population(datasets["select_valid"], scalers)
    candidates: list[dict[str, Any]] = []
    for index, alpha in enumerate(alphas):
        prediction = _ridge_prediction(valid_population, coefficients[alpha], scalers)
        metrics, _, _ = _evaluate(
            datasets["select_valid"], valid_population, prediction, contract, seed_offset=index
        )
        candidates.append({"alpha": alpha, "metrics": metrics})
    selected = max(
        candidates,
        key=lambda item: (
            -np.inf if item["metrics"]["cross_sectional"]["daily_rank_ic"] is None else item["metrics"]["cross_sectional"]["daily_rank_ic"],
            -item["alpha"],
        ),
    )
    selected_alpha = float(selected["alpha"])
    coefficient = coefficients[selected_alpha]
    _atomic_npz(
        output / "ridge_coefficients.npz",
        coefficient=coefficient,
        alpha=np.asarray([selected_alpha], dtype=np.float64),
        gram=gram,
        cross=cross,
        rows=np.asarray([rows], dtype=np.int64),
    )
    estimators = (
        "zero_prediction",
        "train_mean",
        "train_median",
        "stock_ret_5_momentum",
        "stock_ret_5_reversal",
        "streaming_Ridge",
    )
    metrics_rows: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []
    prediction_files: list[dict[str, Any]] = []
    for segment_index, segment in enumerate(("select_valid", "february", "march")):
        dataset = datasets[segment]
        population = valid_population if segment == "select_valid" else _population(dataset, scalers)
        predictions = {
            "zero_prediction": np.zeros(len(dataset), dtype=np.float64),
            "train_mean": np.full(len(dataset), train_mean, dtype=np.float64),
            "train_median": np.full(len(dataset), float(scalers["target"]["median"]), dtype=np.float64),
            "stock_ret_5_momentum": population["ret5"].astype(np.float64),
            "stock_ret_5_reversal": -population["ret5"].astype(np.float64),
            "streaming_Ridge": _ridge_prediction(population, coefficient, scalers),
        }
        parquet = pd.DataFrame(
            {
                "calendar_index": population["calendar_index"],
                "symbol_position": population["symbol_position"],
                "industry_id": population["industry_id"],
                "minute_slot": population["minute_slot"],
                "turnover_t1": population["turnover_t1"],
                "market_cap_log": population["market_cap_log"],
                "target": population["target"],
                "raw_target": population["raw_target"],
                **predictions,
            }
        )
        prediction_path = output / f"{segment}_predictions.parquet"
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        parquet.to_parquet(prediction_path, index=False, compression="zstd")
        prediction_files.append(
            {"path": prediction_path.name, "sha256": sha256_file(prediction_path), "rows": len(parquet)}
        )
        for estimator_index, estimator in enumerate(estimators):
            metrics, signal, daily = _evaluate(
                dataset,
                population,
                predictions[estimator],
                contract,
                seed_offset=100 * segment_index + estimator_index,
            )
            signal.to_csv(output / f"{segment}_{estimator}_signal_metrics.csv", index=False)
            daily.to_csv(output / f"{segment}_{estimator}_daily_metrics.csv", index=False)
            row = {"segment": segment, "estimator": estimator, "metrics": metrics}
            metrics_rows.append(row)
            flat_rows.append(
                {
                    "segment": segment,
                    "estimator": estimator,
                    **{f"point_{key}": value for key, value in metrics["point"].items()},
                    **{f"cross_{key}": value for key, value in metrics["cross_sectional"].items()},
                }
            )
    for segment in ("select_valid", "february", "march"):
        subset = [row for row in metrics_rows if row["segment"] == segment]
        ridge = next(row for row in subset if row["estimator"] == "streaming_Ridge")
        simple = [row for row in subset if row["estimator"] != "streaming_Ridge"]
        best_rmse = min(float(row["metrics"]["point"]["rmse"]) for row in simple)
        ridge["metrics"]["point"]["rmse_skill_vs_best_simple"] = 1.0 - float(ridge["metrics"]["point"]["rmse"]) / best_rmse
    ridge_rows = [row for row in metrics_rows if row["estimator"] == "streaming_Ridge"]
    ridge_stable = all(
        row["metrics"]["cross_sectional"]["daily_rank_ic"] is not None
        and row["metrics"]["cross_sectional"]["daily_rank_ic"] > 0
        and row["metrics"]["cross_sectional"]["top10_minus_middle"] is not None
        and row["metrics"]["cross_sectional"]["top10_minus_middle"] > 0
        for row in ridge_rows
    )
    decision = "PASS_BASELINE_SIGNAL_DISCOVERY" if ridge_stable else "FAIL_BASELINE_SIGNAL_DISCOVERY"
    report = {
        "schema_version": "cross_sectional_alpha_v1_baseline_report_v1",
        "decision": decision,
        "contract_sha256": sha256_file(CONTRACT_PATH),
        "ridge_selection": {
            "candidates": candidates,
            "selected_alpha": selected_alpha,
            "selection_population": "select_valid",
        },
        "train_rows": rows,
        "train_target_mean": train_mean,
        "metrics": metrics_rows,
        "prediction_files": prediction_files,
        "eligible_for_stage1_patchtst": ridge_stable,
        "april_or_later_read": False,
    }
    _atomic_json(report_path, report)
    pd.DataFrame(flat_rows).to_csv(output / "metrics.csv", index=False)
    documentation = ROOT / config["roots"]["documentation_root"] / "BASELINE_REPORT.md"
    _write_report(documentation, report)
    manifest = {
        "schema_version": "cross_sectional_alpha_v1_baseline_manifest_v1",
        "decision": decision,
        "contract_sha256": sha256_file(CONTRACT_PATH),
        "baseline_report_sha256": sha256_file(report_path),
        "ridge_coefficients_sha256": sha256_file(output / "ridge_coefficients.npz"),
        "metrics_csv_sha256": sha256_file(output / "metrics.csv"),
        "documentation_path": str(documentation.relative_to(ROOT)),
        "documentation_sha256": sha256_file(documentation),
        "prediction_files": prediction_files,
        "patchtst_training_executed": False,
        "april_or_later_read": False,
    }
    _atomic_json(manifest_path, manifest)
    return manifest_path


if __name__ == "__main__":
    print(run())
