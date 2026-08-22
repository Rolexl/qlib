"""Compare the loss-only MSE ablation against the frozen V2 Huber run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from qlib.contrib.model.patchtst_absolute_return_direct_v1 import HORIZONS_V1


ROOT = Path(__file__).resolve().parents[2]
HUBER = ROOT / "artifacts/absolute_return_source_semantics_v2/run_eval50_v1/origin_2026_01"
MSE = ROOT / "artifacts/absolute_return_mse_v1/run_eval50_v1/origin_2026_01"
OUTPUT = MSE / "same_population_huber_comparison"
DOC = ROOT / "docs/absolute_return_mse_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    ) + "\n"


def cross_losses(frame: pd.DataFrame, scalers: dict[str, Any]) -> dict[str, Any]:
    huber: dict[str, float] = {}
    mse: dict[str, float] = {}
    for horizon in HORIZONS_V1:
        valid = frame[f"valid_{horizon}"].to_numpy(dtype=bool)
        error = (
            frame.loc[valid, f"prediction_{horizon}"].to_numpy(dtype=np.float64)
            - frame.loc[valid, f"target_{horizon}"].to_numpy(dtype=np.float64)
        ) / float(scalers["targets"][str(horizon)]["iqr"])
        absolute = np.abs(error)
        huber[str(horizon)] = float(
            np.where(absolute <= 1.0, 0.5 * np.square(error), absolute - 0.5).mean()
        )
        mse[str(horizon)] = float(np.square(error).mean())
    return {
        "equal_head_standardized_huber": float(np.mean(list(huber.values()))),
        "equal_head_standardized_mse": float(np.mean(list(mse.values()))),
        "per_head_standardized_huber": huber,
        "per_head_standardized_mse": mse,
    }


def render(result: dict[str, Any]) -> str:
    h = result["huber"]["summary"]
    m = result["mse"]["summary"]
    d = result["mse_minus_huber"]
    lines = [
        "# Source Semantics V2：MSE 与 Huber 同参数损失函数对照",
        "",
        "> 两组使用完全相同的数据、PIT、Label、scaler、PatchTST、seed、batch、LR、1590 steps 和每 50-step 完整 Valid；唯一变量是训练与 checkpoint 选择 loss。该人口是 rolling Valid，不是未见 Test。",
        "",
        "## 结论",
        "",
        "- MSE 明确改善了回归 RMSE，但没有形成有意义的正向 zero-baseline skill。",
        "- MSE 同时降低 ACC、AUC、Pearson、Rank IC 与 Top−Bottom；它更接近条件均值，但方向和截面区分能力更弱。",
        "- 如果当前首要目标是方向/排序诊断，保留 Huber 更合适；如果只按 RMSE 选，MSE 是较优候选，但改善幅度不足以宣告路线通过。",
        "",
        "## 汇总",
        "",
        "| 指标 | Huber | MSE | MSE−Huber |",
        "|:--|--:|--:|--:|",
        f"| Best step | {h['best_step']} | {m['best_step']} | {m['best_step']-h['best_step']:+d} |",
        f"| Raw RMSE | {h['equal_head_raw_rmse']:.8f} | {m['equal_head_raw_rmse']:.8f} | {d['equal_head_raw_rmse']:+.8f} |",
        f"| Zero RMSE skill | {h['equal_head_zero_rmse_skill']:+.3%} | {m['equal_head_zero_rmse_skill']:+.3%} | {d['equal_head_zero_rmse_skill']:+.3%} |",
        f"| Train-median RMSE skill | {h['equal_head_train_median_rmse_skill']:+.3%} | {m['equal_head_train_median_rmse_skill']:+.3%} | {d['equal_head_train_median_rmse_skill']:+.3%} |",
        f"| ACC | {h['equal_head_direction_accuracy']:.3%} | {m['equal_head_direction_accuracy']:.3%} | {d['equal_head_direction_accuracy']:+.3%} |",
        f"| BAcc | {h['equal_head_balanced_accuracy']:.3%} | {m['equal_head_balanced_accuracy']:.3%} | {d['equal_head_balanced_accuracy']:+.3%} |",
        f"| MCC | {h['equal_head_mcc']:+.5f} | {m['equal_head_mcc']:+.5f} | {d['equal_head_mcc']:+.5f} |",
        f"| AUC | {h['equal_head_auc']:.3%} | {m['equal_head_auc']:.3%} | {d['equal_head_auc']:+.3%} |",
        f"| Pearson | {h['equal_head_pearson']:+.5f} | {m['equal_head_pearson']:+.5f} | {d['equal_head_pearson']:+.5f} |",
        f"| Rank IC | {h['equal_head_rank_ic']:+.5f} | {m['equal_head_rank_ic']:+.5f} | {d['equal_head_rank_ic']:+.5f} |",
        f"| Top−Bottom | {h['equal_head_top_bottom_spread']:+.6f} | {m['equal_head_top_bottom_spread']:+.6f} | {d['equal_head_top_bottom_spread']:+.6f} |",
        "",
        "## 同人口 cross-loss",
        "",
        "| 模型 | standardized Huber | standardized MSE |",
        "|:--|--:|--:|",
        f"| Huber checkpoint | {result['huber']['cross_loss']['equal_head_standardized_huber']:.9f} | {result['huber']['cross_loss']['equal_head_standardized_mse']:.9f} |",
        f"| MSE checkpoint | {result['mse']['cross_loss']['equal_head_standardized_huber']:.9f} | {result['mse']['cross_loss']['equal_head_standardized_mse']:.9f} |",
        "",
        "## 逐 horizon",
        "",
        "| H | Huber RMSE skill | MSE RMSE skill | Huber ACC | MSE ACC | Huber AUC | MSE AUC | Huber Rank IC | MSE Rank IC |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS_V1:
        left = result["huber"]["by_horizon"][str(horizon)]
        right = result["mse"]["by_horizon"][str(horizon)]
        lines.append(
            f"| {horizon} | {left['zero_rmse_skill']:+.3%} | {right['zero_rmse_skill']:+.3%} | "
            f"{left['direction']['accuracy']:.3%} | {right['direction']['accuracy']:.3%} | "
            f"{left['direction_auc']:.3%} | {right['direction_auc']:.3%} | "
            f"{left['rank_ic_mean']:+.5f} | {right['rank_ic_mean']:+.5f} |"
        )
    lines += [
        "",
        "## MSE Train / Valid loss",
        "",
        "![MSE Train/Valid loss](TRAIN_VALID_LOSS_CURVE.png)",
        "",
        "## 边界",
        "",
        "- checkpoint 分别按各自 Valid loss 选择，二者最佳均为 step 650。",
        "- 未读取 2026-02-02 及以后新的月份；未执行 refit、策略、回测、交易或远端推送。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    if OUTPUT.exists():
        existing = json.loads((OUTPUT / "_manifest.json").read_text())
        if existing.get("decision") != (
            "COMPLETE_MSE_IMPROVES_RMSE_BUT_DEGRADES_DIRECTION_AND_RANK"
        ):
            raise RuntimeError(f"comparison output identity drift: {OUTPUT}")
    paths = {
        "huber": HUBER / "valid_evaluation/valid_predictions_and_targets.parquet",
        "mse": MSE / "valid_evaluation/valid_predictions_and_targets.parquet",
    }
    frames = {
        name: pd.read_parquet(path).sort_values("row_index", kind="stable").reset_index(drop=True)
        for name, path in paths.items()
    }
    left, right = frames["huber"], frames["mse"]
    keys = ["row_index", "calendar_index", "symbol_position"]
    if len(left) != len(right) or not left[keys].equals(right[keys]):
        raise RuntimeError("evaluation population drift")
    for horizon in HORIZONS_V1:
        for field in (f"target_{horizon}", f"valid_{horizon}"):
            a, b = left[field].to_numpy(), right[field].to_numpy()
            same = (
                np.array_equal(a.view(f"u{a.dtype.itemsize}"), b.view(f"u{b.dtype.itemsize}"))
                if a.dtype.kind == "f"
                else np.array_equal(a, b)
            )
            if not same:
                raise RuntimeError(f"target/mask drift: {field}")
    metrics = {
        "huber": json.loads((HUBER / "valid_evaluation/valid_metrics.json").read_text()),
        "mse": json.loads((MSE / "valid_evaluation/valid_metrics.json").read_text()),
    }
    checkpoints = {
        "huber": torch.load(HUBER / "best.pt", map_location="cpu", weights_only=False),
        "mse": torch.load(MSE / "best.pt", map_location="cpu", weights_only=False),
    }
    fields = (
        "equal_head_raw_rmse",
        "equal_head_zero_rmse_skill",
        "equal_head_train_median_rmse_skill",
        "equal_head_direction_accuracy",
        "equal_head_balanced_accuracy",
        "equal_head_mcc",
        "equal_head_auc",
        "equal_head_pearson",
        "equal_head_rank_ic",
        "equal_head_top_bottom_spread",
    )
    hs, ms = metrics["huber"]["summary"], metrics["mse"]["summary"]
    result = {
        "schema_version": "courage_source_semantics_v2_mse_vs_huber_v1",
        "decision": "COMPLETE_MSE_IMPROVES_RMSE_BUT_DEGRADES_DIRECTION_AND_RANK",
        "population_rows": len(left),
        "population_key_target_mask_bit_parity": True,
        "huber": {
            "summary": hs,
            "by_horizon": metrics["huber"]["by_horizon"],
            "cross_loss": cross_losses(left, checkpoints["huber"]["scalers"]),
        },
        "mse": {
            "summary": ms,
            "by_horizon": metrics["mse"]["by_horizon"],
            "cross_loss": cross_losses(right, checkpoints["mse"]["scalers"]),
        },
        "mse_minus_huber": {field: float(ms[field] - hs[field]) for field in fields},
        "boundaries": {
            "is_unseen_test": False,
            "read_before_exclusive": "2026-02-02",
            "refit": False,
            "strategy_or_backtest": False,
            "trading": False,
            "remote_push": False,
        },
        "source_sha256": {
            "huber_predictions": sha256(paths["huber"]),
            "mse_predictions": sha256(paths["mse"]),
            "huber_checkpoint": sha256(HUBER / "best.pt"),
            "mse_checkpoint": sha256(MSE / "best.pt"),
            "script": sha256(Path(__file__)),
        },
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "comparison_metrics.json").write_text(canonical(result), encoding="utf-8")
    report = render(result)
    (OUTPUT / "COMPARISON_REPORT.md").write_text(report, encoding="utf-8")
    DOC.mkdir(parents=True, exist_ok=True)
    (DOC / "TRAINING_AND_HUBER_COMPARISON_REPORT.md").write_text(report, encoding="utf-8")
    artifact_curve = MSE / "TRAIN_VALID_LOSS_CURVE.png"
    doc_curve = DOC / "TRAIN_VALID_LOSS_CURVE.png"
    if not artifact_curve.is_file() or not doc_curve.is_file():
        raise RuntimeError("mandatory Train/Valid curve is absent")
    if artifact_curve.read_bytes() != doc_curve.read_bytes():
        raise RuntimeError("artifact/documentation curve mismatch")
    manifest = {
        "schema_version": "courage_source_semantics_v2_mse_comparison_manifest_v1",
        "decision": result["decision"],
        "metrics_sha256": sha256(OUTPUT / "comparison_metrics.json"),
        "report_sha256": sha256(OUTPUT / "COMPARISON_REPORT.md"),
        "doc_report_sha256": sha256(DOC / "TRAINING_AND_HUBER_COMPARISON_REPORT.md"),
        "artifact_curve_sha256": sha256(artifact_curve),
        "doc_curve_sha256": sha256(doc_curve),
        "boundaries": result["boundaries"],
    }
    (OUTPUT / "_manifest.json").write_text(canonical(manifest), encoding="utf-8")
    print(canonical(manifest), end="")


if __name__ == "__main__":
    main()
