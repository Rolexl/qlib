"""Evaluate the diagnostic step-2000 checkpoint on complete March Valid."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from qlib.contrib.data.absolute_return_direct_v1.dataset import CourageStrictV1Dataset
from qlib.contrib.data.absolute_return_direct_v1.evaluate import (
    evaluate_predictions,
    load_targets,
)
from qlib.contrib.model.absolute_return_direct_v1 import _forward, _move
from qlib.contrib.model.absolute_return_step_curve_v1 import (
    load_step_curve_config,
    validate_frozen_v1_identity,
)
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import (
    HORIZONS_V1,
    PatchTSTCourageStrictV1,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/absolute_return_step_curve_v1/config.json"
CHECKPOINT = ROOT / (
    "artifacts/absolute_return_step_curve_v1/run_v1/checkpoints/step-000002000.pt"
)
OUTPUT = ROOT / (
    "artifacts/absolute_return_step_curve_v1/run_v1/step_2000_valid_evaluation"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _auc(target_up: np.ndarray, score: np.ndarray) -> float:
    positive = int(target_up.sum())
    negative = int(len(target_up) - positive)
    if positive == 0 or negative == 0:
        return math.nan
    ranks = pd.Series(score).rank(method="average").to_numpy(dtype=np.float64)
    return float(
        (ranks[target_up].sum() - positive * (positive + 1) / 2) / (positive * negative)
    )


def _render(metrics: dict[str, Any]) -> str:
    summary = metrics["summary"]
    lines = [
        "# Courage Strict V1 step 2000 March Valid 推理评测",
        "",
        "> March Valid 参与了 step 选择，因此这是选择集诊断，不是新的未见 Test。",
        "",
        "## 总结",
        "",
        f"- equal-head standardized Huber：`{summary['equal_head_standardized_huber']:.9f}`。",
        (
            f"- 7-head 等权 raw RMSE：`{summary['equal_head_raw_rmse']:.8f}`；"
            f"零预测 RMSE skill：`{summary['equal_head_zero_rmse_skill']:.4%}`。"
        ),
        (
            f"- 7-head 等权方向 ACC：`{summary['equal_head_direction_accuracy']:.4%}`；"
            f"balanced ACC：`{summary['equal_head_balanced_accuracy']:.4%}`；"
            f"AUC：`{summary['equal_head_auc']:.4%}`。"
        ),
        (
            f"- 相对原 epoch-1 checkpoint，7-head 等权 RMSE 变化："
            f"`{summary['equal_head_rmse_delta_vs_epoch1']:+.8f}`；"
            f"ACC 变化：`{summary['equal_head_acc_delta_vs_epoch1']:+.4%}`。"
        ),
        "",
        "## 逐 horizon",
        "",
        "| H | Rows | RMSE | Zero RMSE skill | MAE | Bias | Pearson | Rank IC | ACC | Majority | BAcc | MCC | AUC | Up recall | Down recall |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS_V1:
        item = metrics["by_horizon"][str(horizon)]
        direction = item["direction"]
        lines.append(
            "| {h} | {rows:,} | {rmse:.8f} | {skill:+.3%} | {mae:.8f} | "
            "{bias:+.8f} | {pearson:+.5f} | {rank:+.5f} | {acc:.3%} | "
            "{majority:.3%} | {bacc:.3%} | {mcc:+.5f} | {auc:.3%} | "
            "{up:.3%} | {down:.3%} |".format(
                h=horizon,
                rows=item["rows"],
                rmse=item["rmse"],
                skill=item["zero_rmse_skill"],
                mae=item["mae"],
                bias=item["bias"],
                pearson=item["pearson"],
                rank=item["rank_ic_mean"],
                acc=direction["accuracy"],
                majority=direction["majority_accuracy"],
                bacc=direction["balanced_accuracy"],
                mcc=direction["mcc"],
                auc=item["direction_auc"],
                up=direction["recall_up"],
                down=direction["recall_down"],
            )
        )
    lines += [
        "",
        "## 解释边界",
        "",
        "- RMSE skill 使用同一人口的恒等于 0 收益预测作为无信息基线。",
        "- ACC 排除真实收益恰好为 0 的样本；Majority 是同一 horizon 的多数方向基线。",
        "- 模型输出是收益回归值，AUC 只把该连续分数作为方向排序分数，不代表概率校准。",
        "- Rank IC/Top-Bottom 仅作诊断，不改变 V1 的收益回归目标或 checkpoint 合同。",
        "- 未读取 April/May/June；未执行模型晋升、refit、策略、回测或交易。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != 8 or not torch.cuda.is_available():
        raise RuntimeError("formal step-2000 inference requires exact 8-GPU torchrun")
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    device = torch.device("cuda", local_rank)
    config = load_step_curve_config(CONFIG)
    frozen_identity = validate_frozen_v1_identity(config)
    checkpoint_sha = _sha256(CHECKPOINT)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if (
        checkpoint.get("schema_version") != "courage_strict_v1_step_curve_checkpoint_v1"
        or checkpoint.get("global_step") != 2000
        or checkpoint.get("diagnostic_only") is not True
        or checkpoint.get("frozen_v1_identity") != frozen_identity
    ):
        raise RuntimeError("step-2000 checkpoint identity drift")
    dataset = CourageStrictV1Dataset(
        provider_root=config.provider_root,
        segments={"valid": ("2026-03-02", "2026-04-01")},
    )
    scaled = dataset.prepare("valid", scalers=checkpoint["scalers"], cache_capacity=8)
    row_indices = np.arange(rank, len(scaled), world_size, dtype=np.int64)
    loader = DataLoader(
        Subset(scaled, row_indices.tolist()),
        batch_size=256,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    vocabulary = json.loads(
        (config.provider_root / "industry_vocabulary.json").read_text(encoding="utf-8")
    )
    model = PatchTSTCourageStrictV1(industry_vocab_size=len(vocabulary)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            moved = _move(batch, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = _forward(model, moved).float().cpu().numpy()
            for position, horizon in enumerate(HORIZONS_V1):
                stats = checkpoint["scalers"]["targets"][str(horizon)]
                prediction[:, position] = (
                    prediction[:, position] * stats["iqr"] + stats["median"]
                )
            chunks.append(prediction)
    values = np.concatenate(chunks)
    if len(values) != len(row_indices) or not np.isfinite(values).all():
        raise RuntimeError("rank prediction population drift")
    if rank == 0:
        if OUTPUT.exists():
            raise RuntimeError(f"evaluation output already exists: {OUTPUT}")
        OUTPUT.mkdir(parents=True)
        (OUTPUT / "fragments").mkdir()
    dist.barrier()
    fragment = pd.DataFrame({"row_index": row_indices})
    for position, horizon in enumerate(HORIZONS_V1):
        fragment[f"prediction_{horizon}"] = values[:, position]
    fragment_path = OUTPUT / "fragments" / f"rank-{rank:02d}.parquet"
    fragment.to_parquet(fragment_path, index=False, compression="zstd")
    dist.barrier()

    if rank == 0:
        merged = pd.concat(
            [
                pd.read_parquet(OUTPUT / "fragments" / f"rank-{item:02d}.parquet")
                for item in range(world_size)
            ],
            ignore_index=True,
        ).sort_values("row_index")
        expected_rows = np.arange(len(scaled), dtype=np.int64)
        if not np.array_equal(merged.row_index.to_numpy(), expected_rows):
            raise RuntimeError("merged prediction row identity drift")
        raw = dataset.prepare("valid", cache_capacity=8)
        index = pd.MultiIndex.from_arrays(
            [
                raw.provider.calendar[raw.ends],
                np.asarray(raw.provider.qlib_symbols)[raw.symbol_positions],
            ],
            names=["datetime", "instrument"],
        )
        columns = [f"prediction_{horizon}" for horizon in HORIZONS_V1]
        predictions = pd.DataFrame(
            merged[columns].to_numpy(dtype=np.float64), index=index, columns=columns
        )
        metrics = evaluate_predictions(raw=raw, predictions=predictions)
        targets, masks, _ = load_targets(raw)
        predicted = predictions.to_numpy(dtype=np.float64)
        old_metrics = json.loads(
            (
                ROOT / "artifacts/absolute_return_direct_v1/training/valid_metrics.json"
            ).read_text(encoding="utf-8")
        )
        for head, horizon in enumerate(HORIZONS_V1):
            valid = masks[:, head]
            target = targets[valid, head].astype(np.float64)
            prediction = predicted[valid, head]
            active = target != 0
            item = metrics["by_horizon"][str(horizon)]
            zero_rmse = float(np.sqrt(np.square(target).mean()))
            centered_prediction = prediction - prediction.mean()
            variance = float(np.square(centered_prediction).sum())
            slope = (
                float((centered_prediction * (target - target.mean())).sum() / variance)
                if variance
                else 0.0
            )
            item.update(
                {
                    "zero_rmse": zero_rmse,
                    "zero_rmse_skill": 1.0 - item["rmse"] / zero_rmse,
                    "direction_auc": _auc(target[active] > 0, prediction[active]),
                    "prediction_mean": float(prediction.mean()),
                    "prediction_std": float(prediction.std(ddof=0)),
                    "target_mean": float(target.mean()),
                    "target_std": float(target.std(ddof=0)),
                    "calibration_slope_target_on_prediction": slope,
                    "calibration_intercept_target_on_prediction": float(
                        target.mean() - slope * prediction.mean()
                    ),
                    "rmse_delta_vs_epoch1": item["rmse"]
                    - old_metrics["by_horizon"][str(horizon)]["rmse"],
                    "acc_delta_vs_epoch1": item["direction"]["accuracy"]
                    - old_metrics["by_horizon"][str(horizon)]["direction"]["accuracy"],
                }
            )
        items = [metrics["by_horizon"][str(h)] for h in HORIZONS_V1]
        step_curve = json.loads(
            (OUTPUT.parent / "_step_curve_manifest.json").read_text(encoding="utf-8")
        )
        metrics["summary"] = {
            "equal_head_standardized_huber": step_curve[
                "best_valid_equal_head_standardized_huber"
            ],
            "equal_head_raw_rmse": float(np.mean([item["rmse"] for item in items])),
            "equal_head_zero_rmse_skill": float(
                np.mean([item["zero_rmse_skill"] for item in items])
            ),
            "equal_head_direction_accuracy": float(
                np.mean([item["direction"]["accuracy"] for item in items])
            ),
            "equal_head_balanced_accuracy": float(
                np.mean([item["direction"]["balanced_accuracy"] for item in items])
            ),
            "equal_head_auc": float(np.mean([item["direction_auc"] for item in items])),
            "equal_head_rmse_delta_vs_epoch1": float(
                np.mean([item["rmse_delta_vs_epoch1"] for item in items])
            ),
            "equal_head_acc_delta_vs_epoch1": float(
                np.mean([item["acc_delta_vs_epoch1"] for item in items])
            ),
        }
        metrics.update(
            {
                "schema_version": "courage_strict_v1_step_2000_valid_metrics_v1",
                "role": "march_valid_checkpoint_selection_population",
                "is_unseen_test": False,
                "checkpoint_path": str(CHECKPOINT.relative_to(ROOT)),
                "checkpoint_sha256": checkpoint_sha,
                "frozen_v1_identity": frozen_identity,
                "read_before_exclusive": "2026-04-01",
            }
        )
        predictions.to_parquet(OUTPUT / "valid_predictions.parquet", compression="zstd")
        _atomic_json(OUTPUT / "valid_metrics.json", metrics)
        (OUTPUT / "VALID_EVALUATION_REPORT.md").write_text(
            _render(metrics), encoding="utf-8"
        )
        manifest = {
            "schema_version": "courage_strict_v1_step_2000_evaluation_manifest_v1",
            "decision": "PASS_BOUNDED_STEP_2000_MARCH_VALID_INFERENCE",
            "checkpoint_sha256": checkpoint_sha,
            "rows": len(predictions),
            "metrics_sha256": _sha256(OUTPUT / "valid_metrics.json"),
            "predictions_sha256": _sha256(OUTPUT / "valid_predictions.parquet"),
            "report_sha256": _sha256(OUTPUT / "VALID_EVALUATION_REPORT.md"),
            "fragments": [
                {
                    "rank": item,
                    "path": str(
                        (OUTPUT / "fragments" / f"rank-{item:02d}.parquet").relative_to(
                            ROOT
                        )
                    ),
                    "sha256": _sha256(
                        OUTPUT / "fragments" / f"rank-{item:02d}.parquet"
                    ),
                }
                for item in range(world_size)
            ],
            "authority": {
                "april_read_executed": False,
                "may_read_executed": False,
                "june_read_executed": False,
                "model_promotion_executed": False,
                "refit_executed": False,
                "strategy_executed": False,
                "backtest_executed": False,
                "trading_executed": False,
            },
        }
        _atomic_json(OUTPUT / "_evaluation_manifest.json", manifest)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
