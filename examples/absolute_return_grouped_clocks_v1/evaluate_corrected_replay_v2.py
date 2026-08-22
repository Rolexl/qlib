"""Frozen grouped-clock inference on corrected stride-1 April/May providers."""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from qlib.contrib.data.absolute_return_direct_v1.dataset import CourageStrictV1Dataset
from qlib.contrib.data.absolute_return_direct_v1.evaluate import evaluate_predictions
from qlib.contrib.model.absolute_return_grouped_clocks_v1 import enrich_metrics
from qlib.contrib.model.absolute_return_direct_v1 import _forward, _move
from qlib.contrib.model.patchtst_absolute_return_grouped_clocks_v1 import (
    PatchTSTCourageStrictGroupedClocksV1,
)
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import HORIZONS_V1

ROOT = Path(__file__).resolve().parents[2]
PROVIDERS = ROOT / "data/absolute_return_direct_v1/corrected_replay_provider_v2"
OUTPUT = ROOT / "artifacts/absolute_return_grouped_clocks_v1/replay_repair_v2"
CHECKPOINT = (
    ROOT / "artifacts/absolute_return_grouped_clocks_v1/run_v1/assembled_model.pt"
)


class CorrectedReplayEvaluationError(RuntimeError):
    """Raised on any frozen-inference identity or runtime drift."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _raw_view(raw: object, selected: np.ndarray) -> object:
    view = copy.copy(raw)
    view.symbol_positions = raw.symbol_positions[selected]
    view.ends = raw.ends[selected]
    view._cache = collections.OrderedDict()
    return view


def _metrics(raw: object, frame: pd.DataFrame) -> dict[str, object]:
    return enrich_metrics(
        metrics=evaluate_predictions(raw=raw, predictions=frame),
        raw=raw,
        predicted=frame.to_numpy(dtype=np.float64),
    )


def _render(period: str, metrics: dict[str, object]) -> str:
    overall = metrics["overall"]
    lines = [
        f"# Corrected {period.title()} Frozen Replay Metrics",
        "",
        "> 冻结 checkpoint/scaler、Development stride=1；未训练、未选 checkpoint。",
        "",
        "| Slice | RMSE | Zero skill | ACC | BAcc | MCC | AUC | Pearson | Rank IC | Spread |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for name in ("overall", "AM", "PM"):
        summary = metrics[name]["summary"]
        lines.append(
            f"| {name} | {summary['equal_head_raw_rmse']:.8f} | {summary['equal_head_zero_rmse_skill']:+.3%} | "
            f"{summary['equal_head_direction_accuracy']:.3%} | {summary['equal_head_balanced_accuracy']:.3%} | "
            f"{summary['equal_head_mcc']:+.5f} | {summary['equal_head_auc']:.3%} | "
            f"{summary['equal_head_pearson']:+.5f} | {summary['equal_head_rank_ic']:+.5f} | "
            f"{summary['equal_head_top_bottom_spread']:+.6f} |"
        )
    lines += [
        "",
        "## Overall by horizon",
        "",
        "| H | Rows | RMSE | Skill | ACC | BAcc | MCC | AUC | Pearson | Rank IC | Spread |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS_V1:
        item = overall["by_horizon"][str(horizon)]
        direction = item["direction"]
        lines.append(
            f"| {horizon} | {item['rows']:,} | {item['rmse']:.8f} | {item['zero_rmse_skill']:+.3%} | "
            f"{direction['accuracy']:.3%} | {direction['balanced_accuracy']:.3%} | {direction['mcc']:+.5f} | "
            f"{item['direction_auc']:.3%} | {item['pearson']:+.5f} | {item['rank_ic_mean']:+.5f} | "
            f"{item['top_bottom_spread_mean']:+.6f} |"
        )
    lines += [
        "",
        "June 及以后未读取；训练、checkpoint 选择、scaler fit、refit、策略、回测、交易和远端推送均未执行。",
        "",
    ]
    return "\n".join(lines)


def evaluate(period: str) -> None:
    bounds = {
        "april": ("2026-04-01", "2026-05-01"),
        "may": ("2026-05-01", "2026-06-01"),
    }
    start, end = bounds[period]
    provider = PROVIDERS / period
    catalog = provider / "_courage_strict_v1_qlib_catalog.json"
    if not catalog.is_file():
        raise CorrectedReplayEvaluationError(f"corrected {period} provider absent")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    if world != 8 or torch.cuda.device_count() != 8:
        raise CorrectedReplayEvaluationError(
            "corrected replay requires exact 8-GPU DDP"
        )
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    scalers = copy.deepcopy(checkpoint["scalers"])
    scalers["provider_catalog_sha256"] = _sha256(catalog)
    dataset = CourageStrictV1Dataset(
        provider_root=provider,
        segments={period: (start, end)},
        signal_strides={period: 1},
    )
    scaled = dataset.prepare(period, scalers=scalers, cache_capacity=8)
    indices = np.arange(rank, len(scaled), world, dtype=np.int64)
    loader = DataLoader(
        Subset(scaled, indices.tolist()),
        batch_size=256,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    model = PatchTSTCourageStrictGroupedClocksV1(
        industry_vocab_size=int(checkpoint["industry_vocab_size"])
    ).to(torch.device("cuda", local))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            moved = _move(batch, torch.device("cuda", local))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = _forward(model, moved).float()
            for position, horizon in enumerate(HORIZONS_V1):
                stats = checkpoint["scalers"]["targets"][str(horizon)]
                prediction[:, position] = (
                    prediction[:, position] * stats["iqr"] + stats["median"]
                )
            chunks.append(prediction.cpu().numpy())
    values = np.concatenate(chunks)
    output = OUTPUT / f"{period}_corrected_evaluation"
    if rank == 0:
        if output.exists():
            raise CorrectedReplayEvaluationError(f"{period} corrected output exists")
        (output / "fragments").mkdir(parents=True)
    dist.barrier()
    fragment = pd.DataFrame({"row_index": indices})
    for position, horizon in enumerate(HORIZONS_V1):
        fragment[f"prediction_{horizon}"] = values[:, position]
    fragment.to_parquet(output / "fragments" / f"rank-{rank:02d}.parquet", index=False)
    dist.barrier()
    if rank == 0:
        merged = pd.concat(
            [
                pd.read_parquet(output / "fragments" / f"rank-{item:02d}.parquet")
                for item in range(world)
            ],
            ignore_index=True,
        ).sort_values("row_index")
        if not np.array_equal(merged["row_index"], np.arange(len(scaled))):
            raise CorrectedReplayEvaluationError("prediction row identity drift")
        raw = dataset.prepare(period, cache_capacity=8)
        columns = [f"prediction_{horizon}" for horizon in HORIZONS_V1]
        frame = pd.DataFrame(
            merged[columns].to_numpy(dtype=np.float64),
            index=pd.MultiIndex.from_arrays(
                [
                    raw.provider.calendar[raw.ends],
                    np.asarray(raw.provider.qlib_symbols)[raw.symbol_positions],
                ],
                names=["datetime", "instrument"],
            ),
            columns=columns,
        )
        local_time = raw.provider.calendar[raw.ends]
        masks = {
            "AM": np.flatnonzero(local_time.hour < 12),
            "PM": np.flatnonzero(local_time.hour >= 12),
        }
        metrics: dict[str, object] = {"overall": _metrics(raw, frame)}
        for name, selected in masks.items():
            metrics[name] = _metrics(
                _raw_view(raw, selected), frame.iloc[selected].reset_index(drop=True)
            )
        evidence = {
            "schema_version": "courage_strict_corrected_frozen_replay_metrics_v2",
            "period": period,
            "signal_stride": 1,
            "checkpoint_sha256": _sha256(CHECKPOINT),
            "provider_catalog_sha256": _sha256(catalog),
            "training_executed": False,
            "checkpoint_selection_executed": False,
            "june_read": False,
            **metrics,
        }
        frame.to_parquet(output / "predictions.parquet", compression="zstd")
        _atomic_json(output / "metrics.json", evidence)
        (output / "REPORT.md").write_text(_render(period, metrics), encoding="utf-8")
        _atomic_json(
            output / "_manifest.json",
            {
                "decision": "COMPLETE_CORRECTED_FROZEN_REPLAY_NO_SELECTION",
                "period": period,
                "checkpoint_sha256": _sha256(CHECKPOINT),
                "metrics_sha256": _sha256(output / "metrics.json"),
                "predictions_sha256": _sha256(output / "predictions.parquet"),
                "training_executed": False,
                "checkpoint_selection_executed": False,
                "june_read": False,
            },
        )
    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=("april", "may"))
    evaluate(parser.parse_args().period)


if __name__ == "__main__":
    main()
