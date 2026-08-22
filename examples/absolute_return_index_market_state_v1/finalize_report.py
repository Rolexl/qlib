"""Finalize the stopped external-index market-state experiment."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import HORIZONS_V2


EXPERIMENT = "absolute_return_index_market_state_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    root = Path.cwd().resolve()
    artifact = root / "artifacts" / EXPERIMENT
    origin = artifact / "origin_2026_01"
    evaluation = json.loads((origin / "evaluation.json").read_text())
    manifest = json.loads((origin / "manifest.json").read_text())
    source_manifest_path = root / "data" / EXPERIMENT / "index_overlay" / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text())
    if evaluation["origin_gate"] != "FAIL":
        raise RuntimeError("finalizer is only valid for the pre-registered first-origin stop")
    if any((artifact / name).exists() for name in ("origin_2026_02", "origin_2026_03")):
        raise RuntimeError("post-failure origin exists")

    document = root / "docs" / EXPERIMENT
    document.mkdir(parents=True, exist_ok=True)
    copied = {}
    for name in (
        "TRAIN_VALID_LOSS_CURVE.png",
        "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
        "BEST_CHECKPOINT_GROUPED_METRICS.csv",
    ):
        shutil.copyfile(origin / name, document / name)
        if sha256(origin / name) != sha256(document / name):
            raise RuntimeError(f"documentation copy mismatch: {name}")
        copied[name] = sha256(document / name)

    audit_rows = "\n".join(
        f"| {code} | {item['sessions']} | {item['raw_rows']:,} | {item['zero_1459_rows']} |"
        for code, item in source_manifest["raw_audit"].items()
    )
    source_report = f"""# Absolute Return Index Market State V1 — Source and Axis Audit

状态：`PASS_RESEARCH_INDEX_SOURCE_AND_AXIS / FORMAL_PRODUCTION_SOURCE_NOT_ADMITTED`。

本实验固定读取`2025-04-01—2026-03-31`，未读取April、May或June评测数据。五个原始文件由合同中的SHA-256逐文件锁定；供应商目录其余文件仍在上传，不进入本轮身份。

| 指数 | 交易日 | 原始行 | 14:59零成交占位 |
|:--|--:|--:|--:|
{audit_rows}

- 每日原始241行：09:30 auction + 240个窗口结束标签。
- 按`ACOT_MERGE_0930_INTO_0931_V2`合并09:30，再以`minute_window_end + 1 minute`暴露。
- 转换后五个指数均与既有58,080个provider `feature_ready_time`逐位一致。
- 无空值、重复时间、负成交量、非有限值或研究窗口内OHLC关系错误。
- 14:59价格保留；其零成交额只令当分钟成交额特征不可用，不污染后续滚动中位数。
- 每个指数构建`ret_1/5/20`、20分钟实现波动率和20分钟成交额对数偏离，共25项新增动态输入；叠加既有6项市场输入后共31通道。

边界：该供应商没有足够的provider-level provenance，因此只作为研究输入，不解释为正式生产行情源。
"""
    source_report_path = document / "SOURCE_AND_AXIS_AUDIT.md"
    source_report_path.write_text(source_report, encoding="utf-8")

    rows = []
    for horizon in HORIZONS_V2:
        item = evaluation["by_horizon"][str(horizon)]
        model = item["model"]
        rows.append(
            f"| {horizon} | {model['rmse']:.8f} | "
            f"{item['rmse_skill_vs_best_no_information']:+.3%} | "
            f"{item['rmse_skill_vs_ridge']:+.3%} | {model['acc']:.3%} | "
            f"{model['balanced_acc']:.3%} | {model['mcc']:+.5f} | "
            f"{model['auc']:.3%} | {model['pearson']:+.5f} |"
        )
    report = f"""# Absolute Return Index Market State V1

## 结论

最终判定：`FAIL_INDEX_MARKET_COMMON_RETURN_GATE / EARLY_STOP_AFTER_ORIGIN_2026_01`。

本轮保持原市场共同收益target、时间切分、PatchTST容量、seed、loss、baseline和门禁不变，唯一新增五个宽基指数的25项因果分钟输入。首个January origin失败后，未运行February/March，也未训练个股残差。

- 平均RMSE skill vs最强无信息基线：`{evaluation['macro_rmse_skill_vs_best_no_information']:+.4%}`；正skill为`{evaluation['positive_horizons_vs_best_no_information']}/7`。
- 平均RMSE skill vs同输入Ridge：`{evaluation['macro_rmse_skill_vs_ridge']:+.4%}`；正skill为`{evaluation['positive_horizons_vs_ridge']}/7`。
- 120/240/480分钟Pearson全部为正：`{evaluation['core_120_240_480_pearson_positive']}`。
- day-block bootstrap同时胜过无信息与Ridge的horizon：`0/7`。

| H | RMSE | Skill vs no-info | Skill vs Ridge | ACC | BAcc | MCC | AUC | Pearson |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
{chr(10).join(rows)}

## 解释

指数信息不是完全无效：240/480分钟AUC分别为`{evaluation['by_horizon']['240']['model']['auc']:.2%}`和`{evaluation['by_horizon']['480']['model']['auc']:.2%}`，Pearson分别为`{evaluation['by_horizon']['240']['model']['pearson']:+.4f}`和`{evaluation['by_horizon']['480']['model']['pearson']:+.4f}`。但120分钟Pearson仍为负，整体RMSE没有稳定胜过“不预测变化”的简单基线；480分钟ACC较高但BAcc等于50%，主要来自类别偏置，不能解释为双向判断能力。

因此现阶段只能说新增指数数据改善了中长周期排序/状态辨识，尚不能支持继续训练“状态标准化个股残差”。后续若继续，应另立单变量合同，优先研究中长horizon的target/状态条件化，或补充IF/IH/IC/IM期货信息；不能继续调层数、epoch或普通正则。

## 训练产物

最佳checkpoint：step `{manifest['best_step']}`，完整固定Valid七头Huber为`{manifest['best_valid_equal_head_standardized_huber']:.9f}`。

![Train/Valid loss](TRAIN_VALID_LOSS_CURVE.png)

![Per-head Train/Valid loss](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)

分组指标：[`BEST_CHECKPOINT_GROUPED_METRICS.csv`](BEST_CHECKPOINT_GROUPED_METRICS.csv)。源与分钟轴审计：[`SOURCE_AND_AXIS_AUDIT.md`](SOURCE_AND_AXIS_AUDIT.md)。
"""
    report_path = document / "MARKET_STATE_GATE_REPORT.md"
    report_path.write_text(report, encoding="utf-8")

    terminal = {
        "schema_version": "absolute_return_index_market_state_terminal_v1",
        "experiment_id": EXPERIMENT,
        "decision": "FAIL_INDEX_MARKET_COMMON_RETURN_GATE",
        "early_stop_after": "origin_2026_01",
        "origin_decisions": {"origin_2026_01": "FAIL"},
        "residual_training_authorized_by_gate": False,
        "report": str(report_path.relative_to(root)),
        "report_sha256": sha256(report_path),
        "source_report": str(source_report_path.relative_to(root)),
        "source_report_sha256": sha256(source_report_path),
        "source_manifest_sha256": sha256(source_manifest_path),
        "contract_sha256": sha256(root / "examples" / EXPERIMENT / "contract_v1.json"),
        "data_module_sha256": sha256(root / "qlib/contrib/data/absolute_return_index_market_state_v1.py"),
        "model_module_sha256": sha256(root / "qlib/contrib/model/patchtst_absolute_return_index_market_state_v1.py"),
        "trainer_module_sha256": sha256(root / "qlib/contrib/model/absolute_return_index_market_state_v1.py"),
        "origin_manifest_sha256": sha256(origin / "manifest.json"),
        "documented_training_artifact_sha256": copied,
        "april_read": False,
        "may_read": False,
        "june_read": False,
        "refit": False,
        "strategy": False,
        "backtest": False,
        "trading": False,
        "remote_push": False,
    }
    (artifact / "_terminal_manifest.json").write_text(
        json.dumps(terminal, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(terminal, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
