"""Aggregate the three rolling-origin market gates and enforce the stop rule."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from qlib.contrib.data.absolute_return_market_state_v1 import ORIGINS_V1
from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import HORIZONS_V2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    root = Path.cwd().resolve()
    artifact = root / "artifacts/absolute_return_market_state_v1"
    document = root / "docs/absolute_return_market_state_v1"
    evaluations = {}
    stopped_after = None
    for origin in ORIGINS_V1:
        path = artifact / origin / "evaluation.json"
        if not path.is_file():
            if stopped_after is None:
                raise RuntimeError(f"missing origin evaluation before a terminal failure: {origin}")
            break
        evaluations[origin] = json.loads(path.read_text())
        if evaluations[origin]["origin_gate"] == "FAIL":
            stopped_after = origin
            break
    all_origins_complete = len(evaluations) == len(ORIGINS_V1)
    all_pass = all_origins_complete and all(
        value["origin_gate"] == "PASS" for value in evaluations.values()
    )
    bootstrap_pass = all(
        sum(
            value["by_horizon"][str(h)]["daily_bootstrap_vs_best_no_information"]["ci95_low"] > 0
            and value["by_horizon"][str(h)]["daily_bootstrap_vs_ridge"]["ci95_low"] > 0
            for h in HORIZONS_V2
        )
        >= 4
        for value in evaluations.values()
    )
    decision = (
        "PASS_MARKET_COMMON_RETURN_GATE"
        if all_pass and bootstrap_pass
        else "FAIL_MARKET_COMMON_RETURN_GATE"
    )
    rows = []
    for origin, value in evaluations.items():
        rows.append(
            f"| {origin} | {value['macro_rmse_skill_vs_best_no_information']:+.3%} | "
            f"{value['macro_rmse_skill_vs_ridge']:+.3%} | "
            f"{value['positive_horizons_vs_best_no_information']}/7 | "
            f"{value['positive_horizons_vs_ridge']}/7 | "
            f"{value['core_120_240_480_pearson_positive']} | {value['origin_gate']} |"
        )
    horizon_rows = []
    for origin, value in evaluations.items():
        for horizon in HORIZONS_V2:
            item = value["by_horizon"][str(horizon)]
            model = item["model"]
            horizon_rows.append(
                f"| {origin} | {horizon} | {model['rmse']:.8f} | "
                f"{item['rmse_skill_vs_best_no_information']:+.3%} | "
                f"{item['rmse_skill_vs_ridge']:+.3%} | {model['acc']:.3%} | "
                f"{model['balanced_acc']:.3%} | {model['mcc']:+.5f} | "
                f"{model['auc']:.3%} | {model['pearson']:+.5f} |"
            )
    documented_origin = next(iter(evaluations))
    documented_manifest = json.loads(
        (artifact / documented_origin / "manifest.json").read_text()
    )
    document.mkdir(parents=True, exist_ok=True)
    source_run = artifact / documented_origin
    copied_artifacts = {}
    for name in (
        "TRAIN_VALID_LOSS_CURVE.png",
        "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
        "BEST_CHECKPOINT_GROUPED_METRICS.csv",
    ):
        source = source_run / name
        if not source.is_file():
            raise RuntimeError(f"missing mandatory training artifact: {source}")
        target = document / name
        shutil.copyfile(source, target)
        if sha256(source) != sha256(target):
            raise RuntimeError(f"documentation artifact copy mismatch: {name}")
        copied_artifacts[name] = sha256(target)
    report = f"""# Absolute Return Market State V1

## 结论

最终判定：`{decision}`。

该实验只回答同一PIT池的未来共同收益能否由signal-time可见的六项市场聚合序列稳定预测。它没有训练个股模型，没有改变绝对收益Label，也没有读取April、May或June。

| Origin | Skill vs best no-info | Skill vs Ridge | Positive vs no-info | Positive vs Ridge | Core Pearson positive | Gate |
|:--|--:|--:|--:|--:|:--:|:--|
{chr(10).join(rows)}

日级bootstrap附加门（每个已执行origin至少4/7 horizon同时胜过最佳无信息基线与Ridge）为：`{'PASS' if bootstrap_pass else 'FAIL'}`。

执行完整度：`{len(evaluations)}/{len(ORIGINS_V1)}` origins。首个FAIL后按合同停止：`{stopped_after or '未触发'}`。

## 逐horizon结果

| Origin | H | RMSE | Skill vs no-info | Skill vs Ridge | ACC | BAcc | MCC | AUC | Pearson |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
{chr(10).join(horizon_rows)}

## 决策边界

若判定为FAIL，按预注册计划停止：不训练状态标准化个股残差，不读取April及以后数据，不调PatchTST层数、宽度、epoch或普通正则。下一次继续必须先取得真正新增且PIT可审计的指数、ETF或股指期货分钟信息源。

若判定为PASS，才允许另立`absolute_return_state_normalized_residual_v1`合同；最终输出仍须重构为绝对收益。

每个origin均保留`loss_curve.json`、最佳/恢复checkpoint、两张训练曲线、预测、逐日指标、Ridge系数、scaler和manifest。

## 训练可观测性

验证点为`5/10/15/30/60/120` steps，最佳checkpoint由完整固定Valid的七头标准化Huber严格最小值选择；本次最佳step为`{documented_manifest['best_step']}`，Valid loss为`{documented_manifest['best_valid_equal_head_standardized_huber']:.9f}`。

![Train/Valid loss](TRAIN_VALID_LOSS_CURVE.png)

![Per-head Train/Valid loss](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)

最佳checkpoint分组指标见[`BEST_CHECKPOINT_GROUPED_METRICS.csv`](BEST_CHECKPOINT_GROUPED_METRICS.csv)。市场模型没有股票身份，因此行业和换手率维度明确记为`NOT_APPLICABLE_MARKET_TIMESTAMP_MODEL`，没有伪造股票分组。

外部市场数据可得性见[`DATA_SOURCE_AVAILABILITY.md`](DATA_SOURCE_AVAILABILITY.md)。
"""
    report_path = document / "MARKET_STATE_GATE_REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    terminal = {
        "schema_version": "absolute_return_market_state_terminal_v1",
        "decision": decision,
        "origin_decisions": {key: value["origin_gate"] for key, value in evaluations.items()},
        "completed_origins": list(evaluations),
        "all_origins_complete": all_origins_complete,
        "early_stop_after": stopped_after,
        "bootstrap_gate": "PASS" if bootstrap_pass else "FAIL",
        "residual_training_authorized_by_gate": bool(decision == "PASS_MARKET_COMMON_RETURN_GATE"),
        "report": str(report_path.relative_to(root)),
        "report_sha256": sha256(report_path),
        "documented_training_artifact_sha256": copied_artifacts,
        "contract_sha256": sha256(
            root / "examples/absolute_return_market_state_v1/contract_v1.json"
        ),
        "data_module_sha256": sha256(
            root / "qlib/contrib/data/absolute_return_market_state_v1.py"
        ),
        "model_module_sha256": sha256(
            root / "qlib/contrib/model/patchtst_absolute_return_market_state_v1.py"
        ),
        "trainer_module_sha256": sha256(
            root / "qlib/contrib/model/absolute_return_market_state_v1.py"
        ),
        "origin_manifest_sha256": {
            origin: sha256(artifact / origin / "manifest.json") for origin in evaluations
        },
        "data_source_availability_sha256": sha256(
            document / "DATA_SOURCE_AVAILABILITY.md"
        ),
        "april_read": False,
        "may_read": False,
        "june_read": False,
    }
    (artifact / "_terminal_manifest.json").write_text(
        json.dumps(terminal, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(terminal, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
