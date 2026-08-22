"""Test whether a missing causal market baseline explains frozen V1 failure."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from examples.absolute_return_continuous_v1.evaluate_baseline_closure_v1 import (
    BASELINES,
    FEATURES,
    _scaled_design,
    metric_row,
)
from examples.absolute_return_continuous_v1.evaluate_march_drift_closure_v1 import (
    _extract_population,
    _load_predictions,
)
from qlib.contrib.data.absolute_return_direct_v1.dataset import CourageStrictV1Dataset
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import HORIZONS_V1

ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = (
    ROOT
    / "examples/absolute_return_continuous_v1/state_baseline_hypothesis_contract_v1.json"
)
STATE_FEATURES = (
    "stock_ret_5",
    "stock_ret_20",
    "stock_realized_vol_20",
    "stock_amount_ratio_20",
    "daily_vol_20",
)
EVALUATION_SPLITS = ("january", "february", "march")
CANDIDATES = (
    "model_raw",
    "alpha_zero_market",
    "alpha_causal_global20",
    "alpha_causal_state20",
)


class StateBaselineError(RuntimeError):
    """Raised when the bounded causal diagnostic violates its contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _resolve(contract: dict[str, Any], key: str) -> Path:
    return ROOT / contract[key]


def validate_contract() -> dict[str, Any]:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    if (
        contract.get("schema_version")
        != "courage_strict_continuous_state_baseline_hypothesis_contract_v1"
        or contract.get("source_experiment_id") != "absolute_return_continuous_v1"
        or contract["scope"].get("read_before_exclusive") != "2026-04-01"
        or contract["scope"].get("april_or_later_read") is not False
    ):
        raise StateBaselineError("state-baseline contract identity/boundary drift")
    for key, hash_key in (
        ("checkpoint", "checkpoint_sha256"),
        ("provider_catalog", "provider_catalog_sha256"),
        ("train_scalers", "train_scalers_sha256"),
        ("ridge_coefficients", "ridge_coefficients_sha256"),
        ("january_predictions", "january_predictions_sha256"),
        ("february_predictions", "february_predictions_sha256"),
        ("march_predictions", "march_predictions_sha256"),
        ("evaluator", "evaluator_sha256"),
    ):
        path = _resolve(contract, key)
        if not path.is_file() or sha256_file(path) != contract[hash_key]:
            raise StateBaselineError(f"frozen input drift: {key}")
    forbidden = set(contract["authority"]) - {"read_existing_pre_april_data"}
    if contract["authority"].get("read_existing_pre_april_data") is not True or any(
        contract["authority"][key] is not False for key in forbidden
    ):
        raise StateBaselineError("forbidden authority drift")
    if int(contract["causal_baseline"]["minimum_session_lag"]) < 3:
        raise StateBaselineError("480-minute maturity embargo is too short")
    return contract


def _market_timeline(
    split: str,
    population: dict[str, np.ndarray],
    calendar: pd.DatetimeIndex,
) -> pd.DataFrame:
    calendar_index = population["calendar_index"].astype(np.int64)
    unique_index, inverse = np.unique(calendar_index, return_inverse=True)
    rows = len(unique_index)
    values: dict[str, np.ndarray] = {}
    for feature in STATE_FEATURES:
        index = FEATURES.index(feature)
        source = np.where(
            population["usable"][:, index],
            population["terminal"][:, index],
            np.nan,
        )
        values[feature] = (
            pd.DataFrame({"group": inverse, "value": source})
            .groupby("group", sort=True)["value"]
            .median()
            .reindex(np.arange(rows))
            .to_numpy(dtype=np.float64)
        )
    ret1_index = FEATURES.index("stock_ret_1")
    ret1_usable = population["usable"][:, ret1_index]
    breadth_count = np.bincount(inverse, weights=ret1_usable, minlength=rows)
    breadth_positive = np.bincount(
        inverse,
        weights=(ret1_usable & (population["terminal"][:, ret1_index] > 0)).astype(
            np.float64
        ),
        minlength=rows,
    )
    values["positive_breadth"] = np.divide(
        breadth_positive,
        breadth_count,
        out=np.full(rows, np.nan, dtype=np.float64),
        where=breadth_count > 0,
    )
    frame = pd.DataFrame(
        {
            "split": split,
            "calendar_index": unique_index,
            "timestamp": pd.to_datetime(calendar[unique_index]),
            **values,
        }
    )
    frame["date"] = frame["timestamp"].dt.strftime("%Y-%m-%d")
    for head, horizon in enumerate(HORIZONS_V1):
        active = population["masks"][:, head]
        count = np.bincount(inverse, weights=active, minlength=rows)
        total = np.bincount(
            inverse,
            weights=np.where(active, population["targets"][:, head], 0.0),
            minlength=rows,
        )
        frame[f"market_target_{horizon}"] = np.divide(
            total,
            count,
            out=np.full(rows, np.nan, dtype=np.float64),
            where=count > 0,
        )
        frame[f"market_target_rows_{horizon}"] = count.astype(np.int64)
    return frame


def _freeze_states(
    timeline: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:
    train = timeline.loc[timeline["split"].eq("train")]
    direction = train["stock_ret_20"].dropna().to_numpy(dtype=np.float64)
    volatility = train["stock_realized_vol_20"].dropna().to_numpy(dtype=np.float64)
    if not len(direction) or not len(volatility):
        raise StateBaselineError("Train state thresholds have no observations")
    lower, upper = np.quantile(direction, [1 / 3, 2 / 3])
    vol_median = float(np.median(volatility))
    thresholds = {
        "market_ret20_train_q33": float(lower),
        "market_ret20_train_q67": float(upper),
        "market_vol20_train_median": vol_median,
    }
    result = timeline.copy()
    direction_state = np.select(
        [result["stock_ret_20"] <= lower, result["stock_ret_20"] >= upper],
        ["down", "up"],
        default="neutral",
    )
    volatility_state = np.where(
        result["stock_realized_vol_20"] <= vol_median, "lowvol", "highvol"
    )
    missing = result[["stock_ret_20", "stock_realized_vol_20"]].isna().any(axis=1)
    result["state"] = np.where(
        missing,
        "unknown",
        np.char.add(np.char.add(direction_state, "__"), volatility_state),
    )
    return result, thresholds


def _causal_baselines(
    timeline: pd.DataFrame,
    *,
    lookback_sessions: int,
    minimum_session_lag: int,
    shrinkage_timestamps: float,
) -> pd.DataFrame:
    days = sorted(timeline["date"].unique())
    day_position = {day: position for position, day in enumerate(days)}
    records: list[dict[str, Any]] = []
    for split in EVALUATION_SPLITS:
        selected = timeline.loc[timeline["split"].eq(split)]
        for day, current in selected.groupby("date", sort=True):
            stop = day_position[day] - minimum_session_lag + 1
            start = max(0, stop - lookback_sessions)
            eligible_days = set(days[start:stop]) if stop > 0 else set()
            history = timeline.loc[timeline["date"].isin(eligible_days)]
            if history.empty:
                raise StateBaselineError(f"causal history absent for {day}")
            for horizon in HORIZONS_V1:
                column = f"market_target_{horizon}"
                usable = history.loc[np.isfinite(history[column])]
                global_mean = float(usable[column].mean())
                if not np.isfinite(global_mean):
                    raise StateBaselineError(f"global baseline absent: {day}/{horizon}")
                grouped = usable.groupby("state")[column].agg(["mean", "count"])
                for row in current.itertuples(index=False):
                    if row.state in grouped.index:
                        state_mean = float(grouped.loc[row.state, "mean"])
                        state_rows = int(grouped.loc[row.state, "count"])
                    else:
                        state_mean = global_mean
                        state_rows = 0
                    weight = state_rows / (state_rows + shrinkage_timestamps)
                    shrunk = weight * state_mean + (1.0 - weight) * global_mean
                    records.append(
                        {
                            "split": split,
                            "date": day,
                            "calendar_index": int(row.calendar_index),
                            "state": row.state,
                            "horizon": int(horizon),
                            "eligible_start_date": min(eligible_days),
                            "eligible_end_date": max(eligible_days),
                            "history_days": len(eligible_days),
                            "global_market_mean": global_mean,
                            "state_market_mean_raw": state_mean,
                            "state_history_timestamps": state_rows,
                            "state_shrinkage_weight": weight,
                            "state_market_mean_shrunk": shrunk,
                        }
                    )
    return pd.DataFrame(records)


def _ridge_coefficients(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("feature_order", [])[0] != "intercept":
        raise StateBaselineError("Ridge feature order drift")
    return np.column_stack(
        [
            np.asarray(payload["coefficients_by_horizon"][str(horizon)])
            for horizon in HORIZONS_V1
        ]
    )


def _timestamp_alpha(prediction: np.ndarray, calendar_index: np.ndarray) -> np.ndarray:
    _, inverse = np.unique(calendar_index, return_inverse=True)
    count = np.bincount(inverse)
    total = np.bincount(inverse, weights=prediction)
    mean = total / count
    return prediction - mean[inverse]


def _bootstrap_mean_ci(
    values: np.ndarray, *, block: int, draws: int, seed: int
) -> tuple[float, float, float]:
    source = np.asarray(values, dtype=np.float64)
    if len(source) < block or not np.isfinite(source).all():
        raise StateBaselineError("invalid daily bootstrap population")
    rng = np.random.default_rng(seed)
    blocks = math.ceil(len(source) / block)
    starts = rng.integers(0, len(source), size=(draws, blocks))
    offsets = np.arange(block)
    indices = (starts[..., None] + offsets) % len(source)
    sampled = source[indices.reshape(draws, -1)[:, : len(source)]]
    estimates = sampled.mean(axis=1)
    return (
        float(source.mean()),
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    )


def _evaluate_split(
    split: str,
    population: dict[str, np.ndarray],
    frozen: pd.DataFrame,
    causal: pd.DataFrame,
    *,
    scalers: dict[str, Any],
    ridge_coefficients: np.ndarray,
    train_mean: np.ndarray,
    train_median: np.ndarray,
    bootstrap_draws: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    design = _scaled_design(
        population["terminal"],
        population["usable"],
        population["minute_slot"],
        scalers,
    )
    ridge = design @ ridge_coefficients
    ret5_index = FEATURES.index("stock_ret_5")
    ret5 = np.where(
        population["usable"][:, ret5_index],
        population["terminal"][:, ret5_index],
        0.0,
    ).astype(np.float64)
    metric_records: list[dict[str, Any]] = []
    daily_records: list[dict[str, Any]] = []
    bootstrap_records: list[dict[str, Any]] = []
    for head, horizon in enumerate(HORIZONS_V1):
        active = population["masks"][:, head]
        target = population["targets"][active, head].astype(np.float64)
        calendar_index = population["calendar_index"][active].astype(np.int64)
        raw = frozen.loc[active, f"prediction_{horizon}"].to_numpy(dtype=np.float64)
        alpha = _timestamp_alpha(raw, calendar_index)
        baseline = causal.loc[
            causal["split"].eq(split) & causal["horizon"].eq(horizon)
        ].set_index("calendar_index")
        global_market = baseline.loc[calendar_index, "global_market_mean"].to_numpy()
        state_market = baseline.loc[
            calendar_index, "state_market_mean_shrunk"
        ].to_numpy()
        predictions = {
            "model_raw": raw,
            "alpha_zero_market": alpha,
            "alpha_causal_global20": alpha + global_market,
            "alpha_causal_state20": alpha + state_market,
            "zero": np.zeros(len(target), dtype=np.float64),
            "train_mean": np.full(len(target), train_mean[head]),
            "train_median": np.full(len(target), train_median[head]),
            "momentum_ret5": ret5[active],
            "reversal_ret5": -ret5[active],
            "ridge_terminal": ridge[active, head],
        }
        baseline_metrics = {
            name: metric_row(target, prediction)
            for name, prediction in predictions.items()
            if name in BASELINES
        }
        winner = min(baseline_metrics, key=lambda name: baseline_metrics[name]["rmse"])
        best_rmse = baseline_metrics[winner]["rmse"]
        for name, prediction in predictions.items():
            item = metric_row(target, prediction)
            metric_records.append(
                {
                    "split": split,
                    "horizon": int(horizon),
                    "estimator": name,
                    "best_baseline": winner,
                    "best_baseline_rmse": best_rmse,
                    "rmse_skill_vs_best_baseline": 1.0 - item["rmse"] / best_rmse,
                    **item,
                }
            )
        dates = pd.to_datetime(
            population["provider_calendar"][calendar_index]
        ).strftime("%Y-%m-%d")
        daily = pd.DataFrame(
            {
                "date": dates,
                "target": target,
                "model_raw": raw,
                "alpha_causal_global20": alpha + global_market,
                "alpha_causal_state20": alpha + state_market,
            }
        )
        skill_by_day = []
        for day, group in daily.groupby("date", sort=True):
            raw_rmse = float(
                np.sqrt(np.square(group["model_raw"] - group["target"]).mean())
            )
            global_rmse = float(
                np.sqrt(
                    np.square(group["alpha_causal_global20"] - group["target"]).mean()
                )
            )
            state_rmse = float(
                np.sqrt(
                    np.square(group["alpha_causal_state20"] - group["target"]).mean()
                )
            )
            skill = 1.0 - state_rmse / raw_rmse
            skill_by_day.append(skill)
            daily_records.append(
                {
                    "split": split,
                    "date": day,
                    "horizon": int(horizon),
                    "rows": len(group),
                    "model_raw_rmse": raw_rmse,
                    "alpha_causal_global20_rmse": global_rmse,
                    "alpha_causal_state20_rmse": state_rmse,
                    "state_rmse_skill_vs_raw": skill,
                }
            )
        mean, low, high = _bootstrap_mean_ci(
            np.asarray(skill_by_day),
            block=3,
            draws=bootstrap_draws,
            seed=20260822 + head + EVALUATION_SPLITS.index(split) * 100,
        )
        bootstrap_records.append(
            {
                "split": split,
                "horizon": int(horizon),
                "daily_state_skill_vs_raw_mean": mean,
                "block_bootstrap_ci_low": low,
                "block_bootstrap_ci_high": high,
                "days": len(skill_by_day),
                "block_days": 3,
                "draws": bootstrap_draws,
            }
        )
    return metric_records, daily_records, bootstrap_records


def _decision(metrics: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    supported = True
    state_better_than_global = 0
    for split in EVALUATION_SPLITS:
        raw = metrics.loc[
            metrics["split"].eq(split) & metrics["estimator"].eq("model_raw")
        ].set_index("horizon")
        state = metrics.loc[
            metrics["split"].eq(split) & metrics["estimator"].eq("alpha_causal_state20")
        ].set_index("horizon")
        global_ = metrics.loc[
            metrics["split"].eq(split)
            & metrics["estimator"].eq("alpha_causal_global20")
        ].set_index("horizon")
        improvements = 1.0 - state["rmse"] / raw["rmse"]
        positive = int((improvements > 0).sum())
        equal_head = float(improvements.mean())
        state_vs_global = float((1.0 - state["rmse"] / global_["rmse"]).mean())
        if state_vs_global > 0:
            state_better_than_global += 1
        passed = equal_head > 0 and positive >= 4
        supported &= passed
        summary[split] = {
            "equal_head_rmse_skill_vs_raw": equal_head,
            "positive_horizons_vs_raw": positive,
            "equal_head_rmse_skill_vs_causal_global": state_vs_global,
            "pass_raw_improvement_gate": passed,
        }
    supported &= state_better_than_global >= 2
    return {
        "decision": (
            "SUPPORT_STATE_BASELINE_HYPOTHESIS"
            if supported
            else "DO_NOT_SUPPORT_STATE_BASELINE_HYPOTHESIS"
        ),
        "authorize_state_conditioned_retraining": False,
        "state_better_than_causal_global_periods": state_better_than_global,
        "required_state_better_than_causal_global_periods": 2,
        "periods": summary,
    }


def _render_report(
    metrics: pd.DataFrame,
    bootstrap: pd.DataFrame,
    decision: dict[str, Any],
    thresholds: dict[str, float],
) -> str:
    lines = [
        "# Courage Strict Continuous V1 状态市场基准假设验证",
        "",
        "## 结论",
        "",
        f"- 机器判定：`{decision['decision']}`。",
        "- 固定原V1 step-2250预测；未训练、未改选checkpoint。",
        "- 每个时点先对模型预测做横截面去均值，再分别加回因果全局市场基准或六状态市场基准。",
        "- 所有市场基准只使用此前20个合格交易日，并保守跳过最近2个交易日，使480分钟Label在使用前已经成熟。",
        "",
        "## 状态冻结",
        "",
        f"- 市场20分钟收益Train q33/q67：`{thresholds['market_ret20_train_q33']:+.6%}` / `{thresholds['market_ret20_train_q67']:+.6%}`。",
        f"- 市场20分钟波动Train中位数：`{thresholds['market_vol20_train_median']:.6%}`。",
        "- 状态为方向（down/neutral/up）× 波动（low/high），共六类；阈值只由Train冻结。",
        "",
        "## 核心结果",
        "",
        "| Period | H | Raw RMSE | Global RMSE | State RMSE | State skill vs Raw | State skill vs best baseline | Daily block CI |",
        "|:--|---:|---:|---:|---:|---:|---:|:--|",
    ]
    for split in EVALUATION_SPLITS:
        for horizon in HORIZONS_V1:
            selected = metrics.loc[
                metrics["split"].eq(split) & metrics["horizon"].eq(horizon)
            ].set_index("estimator")
            raw = selected.loc["model_raw"]
            global_ = selected.loc["alpha_causal_global20"]
            state = selected.loc["alpha_causal_state20"]
            boot = bootstrap.loc[
                bootstrap["split"].eq(split) & bootstrap["horizon"].eq(horizon)
            ].iloc[0]
            lines.append(
                f"| {split} | {horizon} | {raw.rmse:.8f} | {global_.rmse:.8f} | "
                f"{state.rmse:.8f} | {1.0 - state.rmse / raw.rmse:+.3%} | "
                f"{state.rmse_skill_vs_best_baseline:+.3%} | "
                f"[{boot.block_bootstrap_ci_low:+.3%}, {boot.block_bootstrap_ci_high:+.3%}] |"
            )
    lines += [
        "",
        "## 有界门禁",
        "",
        "支持该假设必须同时满足：January、February、March各自平均RMSE优于raw且至少4/7 horizon改善；状态基准还必须在至少2/3时期优于普通因果全局基准。",
        "",
    ]
    for split in EVALUATION_SPLITS:
        item = decision["periods"][split]
        lines.append(
            f"- {split}: state vs raw `{item['equal_head_rmse_skill_vs_raw']:+.3%}`，"
            f"正向 `{item['positive_horizons_vs_raw']}/7`；state vs global "
            f"`{item['equal_head_rmse_skill_vs_causal_global']:+.3%}`；"
            f"门禁 `{'PASS' if item['pass_raw_improvement_gate'] else 'FAIL'}`。"
        )
    lines += [
        "",
        "## 解释边界",
        "",
        "- 这是共同市场收益基准的反事实诊断，不是新模型、概率校准或策略测试。",
        "- 状态变量全部由现有信号时点可见Feature做横截面聚合，没有接入新数据源。",
        "- `authorize_state_conditioned_retraining`固定为false；是否训练必须依据本结果另行决定。",
        "- 未读取2026-04-01及以后数据；未执行refit、策略、回测、交易或远端推送。",
        "",
    ]
    return "\n".join(lines)


def run() -> Path:
    started = time.time()
    contract = validate_contract()
    output = ROOT / contract["outputs"]["artifact_root"]
    report_path = ROOT / contract["outputs"]["documentation"]
    if output.exists():
        raise StateBaselineError(f"output already exists: {output}")
    output.mkdir(parents=True)
    dataset = CourageStrictV1Dataset(
        provider_root=ROOT / contract["provider_root"],
        segments={name: tuple(value) for name, value in contract["segments"].items()},
    )
    raw_by_split = {
        split: dataset.prepare(split, cache_capacity=8)
        for split in ("train", *EVALUATION_SPLITS)
    }
    populations: dict[str, dict[str, np.ndarray]] = {}
    timelines = []
    prediction_paths = {
        "january": _resolve(contract, "january_predictions"),
        "february": _resolve(contract, "february_predictions"),
        "march": _resolve(contract, "march_predictions"),
    }
    frozen_predictions: dict[str, pd.DataFrame] = {}
    for split, raw in raw_by_split.items():
        population = _extract_population(raw)
        population["provider_calendar"] = raw.provider.calendar
        populations[split] = population
        timelines.append(_market_timeline(split, population, raw.provider.calendar))
        if split in EVALUATION_SPLITS:
            frozen_predictions[split] = _load_predictions(
                prediction_paths[split], population
            )
    timeline, thresholds = _freeze_states(
        pd.concat(timelines, ignore_index=True).sort_values("calendar_index")
    )
    causal = _causal_baselines(
        timeline,
        lookback_sessions=int(contract["causal_baseline"]["lookback_sessions"]),
        minimum_session_lag=int(contract["causal_baseline"]["minimum_session_lag"]),
        shrinkage_timestamps=float(
            contract["causal_baseline"]["state_shrinkage_timestamps"]
        ),
    )
    causal.to_csv(output / "causal_market_baselines.csv", index=False)
    timeline.to_csv(output / "market_state_timeline.csv", index=False)
    atomic_json(output / "state_thresholds.json", thresholds)
    scalers = json.loads(
        _resolve(contract, "train_scalers").read_text(encoding="utf-8")
    )
    ridge_coefficients = _ridge_coefficients(_resolve(contract, "ridge_coefficients"))
    train = populations["train"]
    train_mean = np.array(
        [
            train["targets"][train["masks"][:, head], head].astype(np.float64).mean()
            for head in range(len(HORIZONS_V1))
        ]
    )
    train_median = np.array(
        [float(scalers["targets"][str(horizon)]["median"]) for horizon in HORIZONS_V1]
    )
    metric_records: list[dict[str, Any]] = []
    daily_records: list[dict[str, Any]] = []
    bootstrap_records: list[dict[str, Any]] = []
    for split in EVALUATION_SPLITS:
        metrics, daily, bootstrap = _evaluate_split(
            split,
            populations[split],
            frozen_predictions[split],
            causal,
            scalers=scalers,
            ridge_coefficients=ridge_coefficients,
            train_mean=train_mean,
            train_median=train_median,
            bootstrap_draws=int(contract["bootstrap"]["draws"]),
        )
        metric_records.extend(metrics)
        daily_records.extend(daily)
        bootstrap_records.extend(bootstrap)
    metrics = pd.DataFrame(metric_records)
    daily = pd.DataFrame(daily_records)
    bootstrap = pd.DataFrame(bootstrap_records)
    decision = _decision(metrics)
    metrics.to_csv(output / "candidate_metrics.csv", index=False)
    daily.to_csv(output / "daily_rmse_metrics.csv", index=False)
    bootstrap.to_csv(output / "day_block_bootstrap.csv", index=False)
    atomic_json(output / "decision.json", decision)
    report = _render_report(metrics, bootstrap, decision, thresholds)
    (output / "STATE_BASELINE_DIAGNOSTIC_V1.md").write_text(report, encoding="utf-8")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    outputs = {
        path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "_manifest.json"
    }
    manifest = {
        "schema_version": "courage_strict_continuous_state_baseline_hypothesis_manifest_v1",
        "decision": decision["decision"],
        "source_experiment_id": contract["source_experiment_id"],
        "contract_sha256": sha256_file(CONTRACT_PATH),
        "checkpoint_sha256": contract["checkpoint_sha256"],
        "population_rows": {split: len(raw) for split, raw in raw_by_split.items()},
        "runtime_seconds": time.time() - started,
        "patchtst_retrained": False,
        "checkpoint_reselected_or_promoted": False,
        "april_or_later_read": False,
        "refit_strategy_backtest_trading_remote_push": False,
        "outputs": outputs,
    }
    atomic_json(output / "_manifest.json", manifest)
    return report_path


if __name__ == "__main__":
    print(run())
