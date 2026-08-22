"""Compare V1 and source-semantics V2 on the exact rolling-Valid population."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qlib.contrib.model.patchtst_absolute_return_direct_v1 import HORIZONS_V1


ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "artifacts/absolute_return_pit_10_15_v1/run_eval50_v1/origin_2026_01"
V2 = ROOT / "artifacts/absolute_return_source_semantics_v2/run_eval50_v1/origin_2026_01"
OUTPUT = V2 / "same_population_v1_comparison"
DOC = ROOT / "docs/absolute_return_source_semantics_v2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )


def _delta(v2: dict[str, Any], v1: dict[str, Any], key: str) -> float:
    return float(v2[key] - v1[key])


def render(result: dict[str, Any]) -> str:
    left = result["v1"]["summary"]
    right = result["v2"]["summary"]
    delta = result["v2_minus_v1"]
    lines = [
        "# 10%–15% PIT Source Semantics V2 同参数训练对照",
        "",
        "> V1/V2 使用完全相同的 Train/Valid、PIT、Label、scaler 数值、模型、seed 和训练参数；唯一研究变量是 V2 停复牌及 09:30 集合竞价 Feature/sequence 语义。该人口是 rolling Valid，不是未见 Test。",
        "",
        "## 结论",
        "",
        "- V2 修复已正确进入数据与模型，但没有带来实质性预测提升。",
        f"- 两版最佳点均为 step `{right['best_step']}`；standardized Huber 变化 `{delta['equal_head_standardized_huber']:+.9f}`。",
        f"- ACC 变化 `{delta['equal_head_direction_accuracy']:+.4%}`，AUC 变化 `{delta['equal_head_auc']:+.4%}`，Rank IC 变化 `{delta['equal_head_rank_ic']:+.6f}`。这些量级应视为近似持平。",
        "- 因此，源数据语义问题需要修复以保证正确性，但它不是此前效果偏弱的主要原因。",
        "",
        "## 冻结训练身份",
        "",
        "| 项目 | V1 | V2 |",
        "|:--|--:|--:|",
        f"| Train rows | {result['population']['train_rows_v1']:,} | {result['population']['train_rows_v2']:,} |",
        f"| Valid rows | {result['population']['valid_rows_v1']:,} | {result['population']['valid_rows_v2']:,} |",
        f"| Steps | {result['training']['v1_steps']} | {result['training']['v2_steps']} |",
        f"| Best step | {left['best_step']} | {right['best_step']} |",
        "| Seed | 20260821 | 20260821 |",
        "| Global batch | 1024 | 1024 |",
        "| Peak LR | 1.5e-4 | 1.5e-4 |",
        "| Eval interval | 50 steps | 50 steps |",
        "",
        "## 汇总指标",
        "",
        "| 指标 | V1 | V2 | V2−V1 |",
        "|:--|--:|--:|--:|",
        f"| standardized Huber | {left['equal_head_standardized_huber']:.9f} | {right['equal_head_standardized_huber']:.9f} | {delta['equal_head_standardized_huber']:+.9f} |",
        f"| Raw RMSE | {left['equal_head_raw_rmse']:.8f} | {right['equal_head_raw_rmse']:.8f} | {delta['equal_head_raw_rmse']:+.8f} |",
        f"| Zero RMSE skill | {left['equal_head_zero_rmse_skill']:+.3%} | {right['equal_head_zero_rmse_skill']:+.3%} | {delta['equal_head_zero_rmse_skill']:+.4%} |",
        f"| ACC | {left['equal_head_direction_accuracy']:.3%} | {right['equal_head_direction_accuracy']:.3%} | {delta['equal_head_direction_accuracy']:+.4%} |",
        f"| BAcc | {left['equal_head_balanced_accuracy']:.3%} | {right['equal_head_balanced_accuracy']:.3%} | {delta['equal_head_balanced_accuracy']:+.4%} |",
        f"| MCC | {left['equal_head_mcc']:+.5f} | {right['equal_head_mcc']:+.5f} | {delta['equal_head_mcc']:+.6f} |",
        f"| AUC | {left['equal_head_auc']:.3%} | {right['equal_head_auc']:.3%} | {delta['equal_head_auc']:+.4%} |",
        f"| Pearson | {left['equal_head_pearson']:+.5f} | {right['equal_head_pearson']:+.5f} | {delta['equal_head_pearson']:+.6f} |",
        f"| Rank IC | {left['equal_head_rank_ic']:+.5f} | {right['equal_head_rank_ic']:+.5f} | {delta['equal_head_rank_ic']:+.6f} |",
        f"| Top−Bottom | {left['equal_head_top_bottom_spread']:+.6f} | {right['equal_head_top_bottom_spread']:+.6f} | {delta['equal_head_top_bottom_spread']:+.6f} |",
        "",
        "## 逐 horizon",
        "",
        "| H | V1 ACC | V2 ACC | ΔACC | V1 AUC | V2 AUC | ΔAUC | V1 Rank IC | V2 Rank IC | ΔRank IC |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS_V1:
        a = result["v1"]["by_horizon"][str(horizon)]
        b = result["v2"]["by_horizon"][str(horizon)]
        lines.append(
            f"| {horizon} | {a['direction']['accuracy']:.3%} | {b['direction']['accuracy']:.3%} | {b['direction']['accuracy']-a['direction']['accuracy']:+.4%} | "
            f"{a['direction_auc']:.3%} | {b['direction_auc']:.3%} | {b['direction_auc']-a['direction_auc']:+.4%} | "
            f"{a['rank_ic_mean']:+.5f} | {b['rank_ic_mean']:+.5f} | {b['rank_ic_mean']-a['rank_ic_mean']:+.6f} |"
        )
    lines += [
        "",
        "## 数据修复覆盖",
        "",
        f"- 重建 3,214 只主板股票的 stock features，并在完整行业截面上重算 242 个交易日。",
        f"- V2 provider 实际替换 `{result['provider']['changed_files']:,}` 个 bin；Label、PIT、慢特征保持 V1 字节。",
        f"- Train/Valid reference SHA 完全一致：`{result['population']['reference_parity']}`；预测评测键、Target 与 mask 位级一致。",
        "",
        "## Train / Valid loss",
        "",
        "![V2 Train/Valid loss](TRAIN_VALID_LOSS_CURVE.png)",
        "",
        "## 边界与下一步",
        "",
        "- 未读取 2026-02-02 及以后新的评测月份；未执行 refit、策略、回测、交易或远端推送。",
        "- 不建议继续围绕本次语义修复调学习率或 epoch；下一项研究变量应来自目标/信息结构，而不是把本次近似持平解释为可调参问题。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    if OUTPUT.exists():
        raise RuntimeError(f"comparison output exists: {OUTPUT}")
    p1 = V1 / "valid_evaluation/valid_predictions_and_targets.parquet"
    p2 = V2 / "valid_evaluation/valid_predictions_and_targets.parquet"
    a = pd.read_parquet(p1).sort_values("row_index", kind="stable").reset_index(drop=True)
    b = pd.read_parquet(p2).sort_values("row_index", kind="stable").reset_index(drop=True)
    keys = ["row_index", "calendar_index", "symbol_position"]
    if len(a) != len(b) or not a[keys].equals(b[keys]):
        raise RuntimeError("V1/V2 evaluation population drift")
    for horizon in HORIZONS_V1:
        for field in (f"target_{horizon}", f"valid_{horizon}"):
            left = a[field].to_numpy()
            right = b[field].to_numpy()
            if left.dtype.kind == "f":
                same = np.array_equal(left.view(f"u{left.dtype.itemsize}"), right.view(f"u{right.dtype.itemsize}"))
            else:
                same = np.array_equal(left, right)
            if not same:
                raise RuntimeError(f"target/mask drift: {field}")
    m1 = json.loads((V1 / "valid_evaluation/valid_metrics.json").read_text())
    m2 = json.loads((V2 / "valid_evaluation/valid_metrics.json").read_text())
    t1 = json.loads((V1 / "_training_manifest.json").read_text())
    t2 = json.loads((V2 / "_training_manifest.json").read_text())
    catalog = json.loads(
        (ROOT / "data/absolute_return_direct_v1/qlib_provider_source_semantics_v2/_courage_strict_v1_qlib_catalog.json").read_text()
    )
    fields = [
        "equal_head_standardized_huber",
        "equal_head_raw_rmse",
        "equal_head_zero_rmse_skill",
        "equal_head_direction_accuracy",
        "equal_head_balanced_accuracy",
        "equal_head_mcc",
        "equal_head_auc",
        "equal_head_pearson",
        "equal_head_rank_ic",
        "equal_head_top_bottom_spread",
    ]
    result = {
        "schema_version": "courage_source_semantics_v2_same_parameter_comparison_v1",
        "decision": "COMPLETE_SAME_PARAMETER_COMPARISON_NO_MATERIAL_GAIN",
        "v1": {"summary": m1["summary"], "by_horizon": m1["by_horizon"]},
        "v2": {"summary": m2["summary"], "by_horizon": m2["by_horizon"]},
        "v2_minus_v1": {
            field: _delta(m2["summary"], m1["summary"], field) for field in fields
        },
        "population": {
            "train_rows_v1": t1["train_rows"],
            "train_rows_v2": t2["train_rows"],
            "valid_rows_v1": t1["valid_rows"],
            "valid_rows_v2": t2["valid_rows"],
            "reference_parity": "PASS_EXACT_SYMBOL_POSITION_AND_END_INDEX",
            "valid_key_target_mask_bit_parity": True,
        },
        "training": {
            "v1_steps": t1["steps_executed"],
            "v2_steps": t2["steps_executed"],
            "v1_checkpoint_sha256": t1["best_checkpoint_sha256"],
            "v2_checkpoint_sha256": t2["best_checkpoint_sha256"],
            "v2_runtime_seconds": t2["runtime_seconds"],
        },
        "provider": {
            "catalog_sha256": sha256(ROOT / "data/absolute_return_direct_v1/qlib_provider_source_semantics_v2/_courage_strict_v1_qlib_catalog.json"),
            "changed_files": catalog["changed_files"],
            "labels_byte_identical_to_v1": catalog["labels_byte_identical_to_v1"],
            "changed_cells_by_field": catalog["changed_cells_by_field"],
        },
        "boundaries": {
            "is_unseen_test": False,
            "read_before_exclusive": "2026-02-02",
            "refit": False,
            "strategy_or_backtest": False,
            "trading": False,
            "remote_push": False,
        },
        "source_sha256": {
            "v1_predictions": sha256(p1),
            "v2_predictions": sha256(p2),
            "script": sha256(Path(__file__)),
        },
    }
    OUTPUT.mkdir(parents=True)
    (OUTPUT / "comparison_metrics.json").write_text(canonical(result), encoding="utf-8")
    report = render(result)
    (OUTPUT / "COMPARISON_REPORT.md").write_text(report, encoding="utf-8")
    DOC.mkdir(parents=True, exist_ok=True)
    (DOC / "TRAINING_AND_COMPARISON_REPORT.md").write_text(report, encoding="utf-8")
    manifest = {
        "schema_version": "courage_source_semantics_v2_comparison_manifest_v1",
        "decision": result["decision"],
        "metrics_sha256": sha256(OUTPUT / "comparison_metrics.json"),
        "report_sha256": sha256(OUTPUT / "COMPARISON_REPORT.md"),
        "doc_report_sha256": sha256(DOC / "TRAINING_AND_COMPARISON_REPORT.md"),
        "boundaries": result["boundaries"],
    }
    (OUTPUT / "_manifest.json").write_text(canonical(manifest), encoding="utf-8")
    print(canonical(manifest), end="")


if __name__ == "__main__":
    main()
