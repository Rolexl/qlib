"""Render the mandatory post-training metric report from frozen evaluation JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

HORIZONS = (5, 15, 30, 60, 120, 240, 480)
PERIODS = ("march", "april")
SCHEMA = "courage_strict_v2_multirate_evaluation_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prediction_baselines(
    path: Path, payload: dict[str, Any]
) -> dict[str, dict[str, float | int]]:
    columns = [
        name
        for horizon in HORIZONS
        for name in (
            f"raw_target_{horizon}",
            f"raw_prediction_{horizon}",
            f"valid_{horizon}",
        )
    ]
    accumulators = {
        str(horizon): {"rows": 0, "target_sq": 0.0, "error_sq": 0.0}
        for horizon in HORIZONS
    }
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=262_144, columns=columns):
        names = batch.schema.names
        for horizon in HORIZONS:
            target = batch.column(names.index(f"raw_target_{horizon}")).to_numpy(
                zero_copy_only=False
            )
            prediction = batch.column(
                names.index(f"raw_prediction_{horizon}")
            ).to_numpy(zero_copy_only=False)
            valid = batch.column(names.index(f"valid_{horizon}")).to_numpy(
                zero_copy_only=False
            )
            target = target[valid]
            prediction = prediction[valid]
            if not (np.isfinite(target).all() and np.isfinite(prediction).all()):
                raise RuntimeError("non-finite prediction evidence")
            item = accumulators[str(horizon)]
            item["rows"] += len(target)
            item["target_sq"] += float(
                np.square(target, dtype=np.float64).sum(dtype=np.float64)
            )
            item["error_sq"] += float(
                np.square(prediction - target, dtype=np.float64).sum(dtype=np.float64)
            )
    output: dict[str, dict[str, float | int]] = {}
    for horizon in HORIZONS:
        key = str(horizon)
        item = accumulators[key]
        rows = int(item["rows"])
        zero_rmse = float(np.sqrt(item["target_sq"] / rows))
        recomputed_rmse = float(np.sqrt(item["error_sq"] / rows))
        expected = payload["stock"][key]
        if rows != expected["cross_sectional"]["rows"]:
            raise RuntimeError(f"horizon {horizon} prediction row-count drift")
        if abs(recomputed_rmse - expected["raw_rmse"]) > 1e-12:
            raise RuntimeError(f"horizon {horizon} RMSE replay mismatch")
        output[key] = {
            "rows": rows,
            "zero_rmse": zero_rmse,
            "zero_skill": 1.0 - recomputed_rmse / zero_rmse,
        }
    return output


def _load_and_validate(
    root: Path,
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    evidence: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    baselines: dict[str, Any] = {}
    checkpoint_sha256: str | None = None
    for period in PERIODS:
        path = (
            root
            / "artifacts/absolute_return_market_residual_multirate_v1/evaluation"
            / period
            / "metrics.json"
        )
        payload = json.loads(path.read_text())
        if payload.get("schema_version") != SCHEMA or payload.get("role") != period:
            raise RuntimeError(f"unexpected {period} metric identity")
        if payload.get("decision") != "PASS_BOUNDED_MULTIRATE_DEVELOPMENT_EVALUATION":
            raise RuntimeError(f"{period} evaluation is not complete")
        if any(
            payload.get(key) is not False
            for key in (
                "training_executed",
                "checkpoint_selection_executed",
                "joint_finetune_executed",
                "may_read",
                "june_read",
            )
        ):
            raise RuntimeError(f"{period} evaluation boundary drift")
        if payload.get("market_frozen_during_stock") is not True:
            raise RuntimeError(
                "market parameters were not frozen during stock training"
            )
        actual_horizons = {int(value) for value in payload["stock"]}
        if actual_horizons != set(HORIZONS) or {
            int(value) for value in payload["market"]
        } != set(HORIZONS):
            raise RuntimeError(f"{period} horizon set drift")
        current_checkpoint = payload["checkpoint_sha256"]
        if checkpoint_sha256 is None:
            checkpoint_sha256 = current_checkpoint
        elif current_checkpoint != checkpoint_sha256:
            raise RuntimeError("March and April use different checkpoints")
        evidence[period] = payload
        hashes[str(path.relative_to(root))] = _sha256(path)
        prediction_path = path.with_name("stock_predictions.parquet")
        baselines[period] = _prediction_baselines(prediction_path, payload)
        hashes[str(prediction_path.relative_to(root))] = _sha256(prediction_path)
    return evidence, hashes, baselines


def _percent(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def _number(value: float) -> str:
    return f"{value:.6f}"


def _bps(value: float) -> str:
    return f"{10_000.0 * value:.2f}"


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _render_raw_table(
    payload: dict[str, Any], baselines: dict[str, dict[str, float | int]]
) -> list[str]:
    rows = [
        "| H | 有效行 | RMSE | 零预测RMSE | 零预测Skill | MAE | Bias(bps) | Pearson | ACC | 多数类ACC | ACC增量 | BAcc | MCC | 涨召回 | 跌召回 | 预测上涨率 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS:
        metric = payload["stock"][str(horizon)]
        direction = metric["raw_direction"]
        rows.append(
            "| "
            + " | ".join(
                (
                    str(horizon),
                    f"{direction['active_rows']:,}",
                    _number(metric["raw_rmse"]),
                    _number(float(baselines[str(horizon)]["zero_rmse"])),
                    _percent(float(baselines[str(horizon)]["zero_skill"])),
                    _number(metric["raw_mae"]),
                    _bps(metric["raw_bias"]),
                    _number(metric["raw_pooled_pearson"]),
                    _percent(direction["accuracy"]),
                    _percent(direction["majority_accuracy"]),
                    _percent(direction["accuracy"] - direction["majority_accuracy"]),
                    _percent(direction["balanced_accuracy"]),
                    _number(direction["mcc"]),
                    _percent(direction["recall_up"]),
                    _percent(direction["recall_down"]),
                    _percent(direction["prediction_up_rate"]),
                )
            )
            + " |"
        )
    macro = {
        name: _mean(
            [
                payload["stock"][str(horizon)]["raw_direction"][name]
                for horizon in HORIZONS
            ]
        )
        for name in (
            "accuracy",
            "majority_accuracy",
            "balanced_accuracy",
            "mcc",
            "recall_up",
            "recall_down",
            "prediction_up_rate",
        )
    }
    macro_rmse = _mean(
        [payload["stock"][str(horizon)]["raw_rmse"] for horizon in HORIZONS]
    )
    macro_zero_rmse = _mean(
        [float(baselines[str(horizon)]["zero_rmse"]) for horizon in HORIZONS]
    )
    rows.append(
        "| **7头等权** | — | "
        f"**{_number(macro_rmse)}** | "
        f"**{_number(macro_zero_rmse)}** | "
        f"**{_percent(1.0 - macro_rmse / macro_zero_rmse)}** | "
        f"**{_number(_mean([payload['stock'][str(h)]['raw_mae'] for h in HORIZONS]))}** | "
        f"**{_bps(_mean([payload['stock'][str(h)]['raw_bias'] for h in HORIZONS]))}** | "
        f"**{_number(_mean([payload['stock'][str(h)]['raw_pooled_pearson'] for h in HORIZONS]))}** | "
        f"**{_percent(macro['accuracy'])}** | **{_percent(macro['majority_accuracy'])}** | "
        f"**{_percent(macro['accuracy'] - macro['majority_accuracy'])}** | "
        f"**{_percent(macro['balanced_accuracy'])}** | **{_number(macro['mcc'])}** | "
        f"**{_percent(macro['recall_up'])}** | **{_percent(macro['recall_down'])}** | "
        f"**{_percent(macro['prediction_up_rate'])}** |"
    )
    return rows


def _render_cross_sectional_table(payload: dict[str, Any]) -> list[str]:
    rows = [
        "| H | Rank IC | ICIR | 正IC日占比 | D10-D1(bps) | 单调性 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS:
        metric = payload["stock"][str(horizon)]["cross_sectional"]
        rows.append(
            f"| {horizon} | {_number(metric['rank_ic_mean'])} | "
            f"{_number(metric['rank_ic_ir'])} | "
            f"{_percent(metric['positive_ic_day_ratio'])} | "
            f"{_bps(metric['alpha_d10_minus_d1'])} | "
            f"{_number(metric['decile_monotonicity'])} |"
        )
    return rows


def _render_market_table(payload: dict[str, Any]) -> list[str]:
    rows = [
        "| H | RMSE | MAE | Bias(bps) | Pearson | Spearman | ACC | BAcc | MCC |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS:
        metric = payload["market"][str(horizon)]
        direction = metric["direction"]
        rows.append(
            f"| {horizon} | {_number(metric['rmse'])} | {_number(metric['mae'])} | "
            f"{_bps(metric['bias'])} | {_number(metric['pearson'])} | "
            f"{_number(metric['spearman'])} | {_percent(direction['accuracy'])} | "
            f"{_percent(direction['balanced_accuracy'])} | {_number(direction['mcc'])} |"
        )
    return rows


def render_report(
    evidence: dict[str, Any], hashes: dict[str, str], baselines: dict[str, Any]
) -> str:
    lines = [
        "# Courage Strict V2 Multi-rate 完整训练后评测",
        "",
        "## 1. 口径与结论",
        "",
        "- March 是 checkpoint-selection Valid；April 是已授权的 Development replay；两者都不是未来盲测或可交易回测。",
        "- 最终输出为绝对毛收益 `market_prediction + alpha_prediction`；ACC 只判断其符号，不作为 checkpoint 选择门槛。",
        "- 最终结论仍为 `FAIL_MULTIRATE_STABILITY_GATE`：March 有弱正收益误差 skill 和较强排序，April 未胜零预测且中长周期排序翻负。",
        "- May/June 均未读取；没有 refit、策略、回测或交易。",
        "",
        "## 2. 每次训练后的固定评测清单",
        "",
        "训练只有在以下结果全部写入机器 JSON 与 Markdown 后才算评测完成：",
        "",
        "1. 收益回归：RMSE、MAE、Bias、Pearson，以及零预测 skill；",
        "2. 方向诊断：ACC、多数类 ACC、ACC 增量、Balanced ACC、MCC、涨/跌召回、预测上涨率；",
        "3. 横截面诊断：Rank IC、ICIR、正 IC 日占比、D10−D1、decile 单调性；",
        "4. 分量诊断：Market 与 stock residual 各自的误差、相关性和方向指标；",
        "5. 时间稳定性：Valid 与 Development replay 的符号、幅度和主要暴露是否翻转；",
        "6. 完整性：预测重构、样本数、checkpoint/metrics SHA、保留期未读与越界执行均为 false。",
        "",
    ]
    labels = {"march": "March Valid", "april": "April Development replay"}
    for index, period in enumerate(PERIODS, start=3):
        payload = evidence[period]
        lines.extend(
            [
                f"## {index}. {labels[period]}：绝对收益与方向",
                "",
                *_render_raw_table(payload, baselines[period]),
                "",
                "说明：ACC 增量 = 模型 ACC − 当期多数类 ACC；负值表示还不如始终预测多数方向。",
                "",
                f"### {labels[period]}：横截面诊断",
                "",
                *_render_cross_sectional_table(payload),
                "",
                f"### {labels[period]}：Market 分量",
                "",
                *_render_market_table(payload),
                "",
            ]
        )
    lines.extend(
        [
            "## 5. 如何解读",
            "",
            "- March 七头等权零预测 skill 约 +0.47%；ACC 约 51.81%，但低于七头等权多数类基准；Balanced ACC 约 51.26%，只显示很弱的双向能力。",
            "- April 七头等权零预测 skill 约 -1.72%；ACC 约 50.31%，Balanced ACC 约 47.94%；240/480m 的 MCC、Rank IC 和 spread 明显为负。",
            "- 不能用 April Market 480m 的 61.31% ACC 宣称方向有效：它只含约 504 个 timestamp，且多数类 ACC 已为 57.74%；最终 stock-level 480m ACC 只有 41.99%。",
            "- 因而本模型最重要的失败不是“平均 ACC 不够高”这一项，而是收益误差无稳定 skill、方向失衡和排序跨月翻转同时出现。",
            "",
            "## 6. 证据身份",
            "",
            f"- checkpoint SHA-256：`{evidence['march']['checkpoint_sha256']}`；",
            f"- Market checkpoint SHA-256：`{evidence['march']['market_checkpoint_sha256']}`；",
            *[f"- `{path}` SHA-256：`{sha}`；" for path, sha in sorted(hashes.items())],
            "- `market_frozen_during_stock=true`，`joint_finetune_executed=false`；",
            "- `may_read=false`，`june_read=false`。",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(root: Path) -> Path:
    evidence, hashes, baselines = _load_and_validate(root)
    report = render_report(evidence, hashes, baselines)
    output = root / "docs/absolute_return_market_residual_multirate_v1/EVALUATION_METRICS.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", dir=output.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w") as stream:
            stream.write(report)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(write_report(args.project_root.resolve()))


if __name__ == "__main__":
    main()
