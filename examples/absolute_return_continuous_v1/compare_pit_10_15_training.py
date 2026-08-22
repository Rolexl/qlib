"""Compare base-pool and candidate-pool models on the exact same 10%-15% Valid rows."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from evaluate_origin import _metrics

from qlib.contrib.data.absolute_return_direct_v1.dataset import _Provider
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import HORIZONS_V1

ROOT = Path(__file__).resolve().parents[2]
BASE_ROOT = ROOT / "artifacts/absolute_return_continuous_v1/run_v1/origin_2026_01"
CANDIDATE_ROOT = ROOT / (
    "artifacts/absolute_return_pit_10_15_v1/run_eval50_v1/origin_2026_01"
)
PROVIDER_ROOT = ROOT / "data/absolute_return_direct_v1/qlib_provider"
OUTPUT = CANDIDATE_ROOT / "same_population_comparison"
DOC = ROOT / (
    "docs/absolute_return_pit_10_15_v1/"
    "BASE_5_15_VS_10_15_TRAINING_COMPARISON.md"
)


class PitTrainingComparisonError(RuntimeError):
    """Raised when the two-model comparison population drifts."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def standardized_huber(frame: pd.DataFrame, scalers: dict[str, Any]) -> float:
    values: list[float] = []
    for horizon in HORIZONS_V1:
        valid = frame[f"valid_{horizon}"].to_numpy(dtype=bool)
        error = (
            frame.loc[valid, f"prediction_{horizon}"].to_numpy(dtype=np.float64)
            - frame.loc[valid, f"target_{horizon}"].to_numpy(dtype=np.float64)
        ) / float(scalers["targets"][str(horizon)]["iqr"])
        absolute = np.abs(error)
        loss = np.where(absolute <= 1.0, 0.5 * np.square(error), absolute - 0.5)
        values.append(float(loss.mean()))
    return float(np.mean(values))


def delta(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float]:
    fields = (
        "equal_head_raw_rmse",
        "equal_head_zero_rmse_skill",
        "equal_head_direction_accuracy",
        "equal_head_accuracy_excess_vs_majority",
        "equal_head_balanced_accuracy",
        "equal_head_mcc",
        "equal_head_auc",
        "equal_head_pearson",
        "equal_head_rank_ic",
        "equal_head_top_bottom_spread",
    )
    return {field: float(candidate[field] - baseline[field]) for field in fields}


def render(result: dict[str, Any]) -> str:
    base = result["baseline_5_15_model_on_10_15_rows"]["summary"]
    candidate = result["candidate_10_15_model_on_10_15_rows"]["summary"]
    change = result["candidate_minus_baseline"]
    lines = [
        "# `[5%,15%]` 与 `[10%,15%]` 训练模型同人口比较",
        "",
        "> 两个模型均在完全相同的一月 `[10%,15%]` Valid 行上评测。这是 Development/选池已消费人口，不是独立 Test。",
        "",
        "## 汇总",
        "",
        "| 指标 | 旧 `[5,15]` 模型 | 新 `[10,15]` 模型 | 新−旧 |",
        "|:--|--:|--:|--:|",
        f"| 同人口 standardized Huber | {result['baseline_same_population_standardized_huber']:.9f} | {result['candidate_same_population_standardized_huber']:.9f} | {result['candidate_minus_baseline_standardized_huber']:+.9f} |",
        f"| Raw RMSE | {base['equal_head_raw_rmse']:.8f} | {candidate['equal_head_raw_rmse']:.8f} | {change['equal_head_raw_rmse']:+.8f} |",
        f"| Zero RMSE skill | {base['equal_head_zero_rmse_skill']:+.3%} | {candidate['equal_head_zero_rmse_skill']:+.3%} | {change['equal_head_zero_rmse_skill']:+.3%} |",
        f"| ACC | {base['equal_head_direction_accuracy']:.3%} | {candidate['equal_head_direction_accuracy']:.3%} | {change['equal_head_direction_accuracy']:+.3%} |",
        f"| BAcc | {base['equal_head_balanced_accuracy']:.3%} | {candidate['equal_head_balanced_accuracy']:.3%} | {change['equal_head_balanced_accuracy']:+.3%} |",
        f"| AUC | {base['equal_head_auc']:.3%} | {candidate['equal_head_auc']:.3%} | {change['equal_head_auc']:+.3%} |",
        f"| Pearson | {base['equal_head_pearson']:+.5f} | {candidate['equal_head_pearson']:+.5f} | {change['equal_head_pearson']:+.5f} |",
        f"| Rank IC | {base['equal_head_rank_ic']:+.5f} | {candidate['equal_head_rank_ic']:+.5f} | {change['equal_head_rank_ic']:+.5f} |",
        f"| Top−Bottom | {base['equal_head_top_bottom_spread']:+.6f} | {candidate['equal_head_top_bottom_spread']:+.6f} | {change['equal_head_top_bottom_spread']:+.6f} |",
        "",
        "## 逐 horizon",
        "",
        "| H | Base RMSE skill | Candidate RMSE skill | Base AUC | Candidate AUC | Base Rank IC | Candidate Rank IC |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS_V1:
        left = result["baseline_5_15_model_on_10_15_rows"]["by_horizon"][str(horizon)]
        right = result["candidate_10_15_model_on_10_15_rows"]["by_horizon"][
            str(horizon)
        ]
        lines.append(
            f"| {horizon} | {left['zero_rmse_skill']:+.3%} | {right['zero_rmse_skill']:+.3%} | "
            f"{left['direction_auc']:.3%} | {right['direction_auc']:.3%} | "
            f"{left['rank_ic_mean']:+.5f} | {right['rank_ic_mean']:+.5f} |"
        )
    lines += [
        "",
        "## 解释边界",
        "",
        "- 新模型的checkpoint由 `[10,15]` Valid选择，旧模型由完整 `[5,15]` Valid选择；因此比较反映整个训练/选择合同，不是纯粹的训练样本因果效应。",
        "- 一至三月数据已用于选择该PIT区间，结果只能判断是否值得进入新的独立时间块，不能作为最终通过结论。",
        "- 未读取2026-04-01及以后数据；未执行refit、策略、回测、交易或远端推送。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    if OUTPUT.exists():
        raise PitTrainingComparisonError(f"comparison output exists: {OUTPUT}")
    base_path = BASE_ROOT / "valid_evaluation/valid_predictions_and_targets.parquet"
    candidate_path = (
        CANDIDATE_ROOT / "valid_evaluation/valid_predictions_and_targets.parquet"
    )
    base = pd.read_parquet(base_path)
    candidate = pd.read_parquet(candidate_path)
    keys = ["calendar_index", "symbol_position"]
    if candidate.duplicated(keys).any() or base.duplicated(keys).any():
        raise PitTrainingComparisonError("prediction key duplication")
    candidate_keys = candidate[keys]
    base = base.merge(candidate_keys, on=keys, how="inner", validate="one_to_one")
    candidate = candidate.sort_values(keys, kind="stable").reset_index(drop=True)
    base = base.sort_values(keys, kind="stable").reset_index(drop=True)
    if len(base) != len(candidate) or len(base) != 236_736:
        raise PitTrainingComparisonError("same-population row drift")
    for horizon in HORIZONS_V1:
        if not np.array_equal(base[f"valid_{horizon}"], candidate[f"valid_{horizon}"]):
            raise PitTrainingComparisonError(f"mask drift at {horizon}")
        if not np.allclose(
            base[f"target_{horizon}"], candidate[f"target_{horizon}"], atol=0, rtol=0
        ):
            raise PitTrainingComparisonError(f"target drift at {horizon}")

    provider = _Provider(PROVIDER_ROOT)
    base_checkpoint = torch.load(
        BASE_ROOT / "best.pt", map_location="cpu", weights_only=False
    )
    candidate_checkpoint = torch.load(
        CANDIDATE_ROOT / "best.pt", map_location="cpu", weights_only=False
    )
    base_best = json.loads((BASE_ROOT / "best.json").read_text())
    candidate_best = json.loads((CANDIDATE_ROOT / "best.json").read_text())
    base_metrics = _metrics(
        base,
        scalers=base_checkpoint["scalers"],
        best=base_best,
        calendar=provider.calendar,
    )
    candidate_metrics = _metrics(
        candidate,
        scalers=candidate_checkpoint["scalers"],
        best=candidate_best,
        calendar=provider.calendar,
    )
    base_huber = standardized_huber(base, base_checkpoint["scalers"])
    candidate_huber = standardized_huber(candidate, candidate_checkpoint["scalers"])
    result = {
        "schema_version": "courage_strict_continuous_pit_10_15_same_population_comparison_v1",
        "decision": "COMPLETE_DEVELOPMENT_SAME_POPULATION_COMPARISON",
        "population_rows": len(candidate),
        "valid_segment": ["2026-01-05", "2026-02-02"],
        "baseline_5_15_model_on_10_15_rows": base_metrics,
        "candidate_10_15_model_on_10_15_rows": candidate_metrics,
        "baseline_same_population_standardized_huber": base_huber,
        "candidate_same_population_standardized_huber": candidate_huber,
        "candidate_minus_baseline_standardized_huber": candidate_huber - base_huber,
        "candidate_minus_baseline": delta(
            candidate_metrics["summary"], base_metrics["summary"]
        ),
        "boundaries": {
            "is_independent_test": False,
            "april_or_later_read": False,
            "refit_executed": False,
            "strategy_or_backtest_executed": False,
            "trading_executed": False,
            "remote_push_executed": False,
        },
        "source_sha256": {
            "base_predictions": sha256(base_path),
            "candidate_predictions": sha256(candidate_path),
            "base_checkpoint": sha256(BASE_ROOT / "best.pt"),
            "candidate_checkpoint": sha256(CANDIDATE_ROOT / "best.pt"),
        },
    }
    OUTPUT.mkdir(parents=True)
    atomic_json(OUTPUT / "comparison_metrics.json", result)
    report = render(result)
    (OUTPUT / "COMPARISON_REPORT.md").write_text(report, encoding="utf-8")
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(report, encoding="utf-8")
    manifest = {
        "schema_version": "courage_strict_continuous_pit_10_15_comparison_manifest_v1",
        "decision": result["decision"],
        "metrics_sha256": sha256(OUTPUT / "comparison_metrics.json"),
        "report_sha256": sha256(OUTPUT / "COMPARISON_REPORT.md"),
        "report_copy_sha256": sha256(DOC),
        "script_sha256": sha256(Path(__file__)),
        "boundaries": result["boundaries"],
    }
    atomic_json(OUTPUT / "_manifest.json", manifest)


if __name__ == "__main__":
    main()
