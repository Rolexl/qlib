"""Train and evaluate the bounded Courage V1 grouped-clock experiment."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from qlib.contrib.data.absolute_return_direct_v1.dataset import CourageStrictV1Dataset
from qlib.contrib.data.absolute_return_direct_v1.evaluate import evaluate_predictions
from qlib.contrib.model.absolute_return_grouped_clocks_v1 import (
    GROUP_CANDIDATE_STEPS_V1,
    JOINT_WARMUP_STEPS_V1,
    ROLLING_ORIGINS_V1,
    RuntimeConfig,
    _masked_huber,
    assemble_final_checkpoint,
    enrich_metrics,
    train_origin,
)
from qlib.contrib.model.absolute_return_direct_v1 import _forward, _move
from qlib.contrib.model.patchtst_absolute_return_grouped_clocks_v1 import (
    HORIZON_GROUPS_V1,
    PatchTSTCourageStrictGroupedClocksV1,
)
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import HORIZONS_V1

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/absolute_return_grouped_clocks_v1/config.json"
RUN_ROOT = ROOT / "artifacts/absolute_return_grouped_clocks_v1/run_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _validate_config() -> dict[str, Any]:
    value = json.loads(CONFIG.read_text(encoding="utf-8"))
    if value.get("experiment_id") != "absolute_return_grouped_clocks_v1_v1":
        raise RuntimeError("experiment identity drift")
    design = value.get("design", {})
    if (
        design.get("market_residual_decomposition") is not False
        or design.get("joint_warmup_steps") != JOINT_WARMUP_STEPS_V1
        or design.get("groups")
        != {key: list(item) for key, item in HORIZON_GROUPS_V1.items()}
        or design.get("group_candidate_steps")
        != {key: list(item) for key, item in GROUP_CANDIDATE_STEPS_V1.items()}
        or value.get("rolling_origins")
        != {
            origin: {key: list(item) for key, item in split.items()}
            for origin, split in ROLLING_ORIGINS_V1.items()
        }
    ):
        raise RuntimeError("frozen grouped-clock design drift")
    authority = value.get("authority", {})
    for forbidden in (
        "may_read_authorized",
        "june_read_authorized",
        "refit_authorized",
        "strategy_authorized",
        "backtest_authorized",
        "trading_authorized",
        "remote_push_authorized",
    ):
        if authority.get(forbidden) is not False:
            raise RuntimeError(f"forbidden authority drift: {forbidden}")
    return value


def train() -> None:
    value = _validate_config()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    if world != 8 or not torch.cuda.is_available() or torch.cuda.device_count() != 8:
        raise RuntimeError("formal training requires exactly 8 visible GPUs")
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    runtime = RuntimeConfig(
        batch_size_per_rank=int(value["runtime"]["batch_size_per_rank"]),
        workers_per_rank=int(value["runtime"]["workers_per_rank"]),
        learning_rate=float(value["runtime"]["learning_rate"]),
        weight_decay=float(value["runtime"]["weight_decay"]),
        gradient_clip_norm=float(value["runtime"]["gradient_clip_norm"]),
    )
    if rank == 0:
        if RUN_ROOT.exists():
            raise RuntimeError(f"run output already exists: {RUN_ROOT}")
        RUN_ROOT.mkdir(parents=True)
        _atomic_json(
            RUN_ROOT / "_run_identity.json",
            {
                "schema_version": "courage_strict_grouped_clocks_identity_v1",
                "config_path": str(CONFIG.relative_to(ROOT)),
                "config_sha256": _sha256(CONFIG),
                "world_size": world,
                "may_read": False,
                "june_read": False,
            },
        )
    dist.barrier()
    for origin in ROLLING_ORIGINS_V1:
        train_origin(
            project_root=ROOT,
            origin=origin,
            run_root=RUN_ROOT,
            runtime=runtime,
        )
    dist.barrier()
    if rank == 0:
        print(
            json.dumps(assemble_final_checkpoint(project_root=ROOT, run_root=RUN_ROOT))
        )
    dist.barrier()
    dist.destroy_process_group()


def smoke() -> None:
    """Run one real BF16 joint step and one frozen-encoder grouped step."""

    value = _validate_config()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    if world != 8 or torch.cuda.device_count() != 8:
        raise RuntimeError("smoke requires exactly 8 visible GPUs")
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    device = torch.device("cuda", local)
    provider = ROOT / "data/absolute_return_direct_v1/qlib_provider"
    scalers = json.loads(
        (ROOT / "artifacts/absolute_return_direct_v1/training/train_scalers.json").read_text()
    )
    data = CourageStrictV1Dataset(
        provider_root=provider,
        segments={"smoke": ("2026-01-05", "2026-01-06")},
    ).prepare("smoke", scalers=scalers, cache_capacity=8)
    global_indices = np.linspace(
        0, len(data) - 1, num=min(len(data), world * 256), dtype=np.int64
    )
    local_indices = global_indices[rank::world]
    loader = DataLoader(
        Subset(data, local_indices.tolist()),
        batch_size=256,
        shuffle=False,
        num_workers=int(value["runtime"]["workers_per_rank"]),
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    batch = _move(next(iter(loader)), device)
    vocabulary = json.loads((provider / "industry_vocabulary.json").read_text())
    network = PatchTSTCourageStrictGroupedClocksV1(
        industry_vocab_size=len(vocabulary)
    ).to(device)
    model = torch.nn.parallel.DistributedDataParallel(
        network, device_ids=[local], output_device=local
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = _forward(model, batch)
        joint_loss = _masked_huber(
            prediction, batch["targets"], batch["target_mask"], world=world
        )
    joint_loss.backward()
    optimizer.step()
    dist.barrier()
    del optimizer, model
    for parameter in network.encoder.parameters():
        parameter.requires_grad_(False)
    model = torch.nn.parallel.DistributedDataParallel(
        network, device_ids=[local], output_device=local
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=3e-4,
    )
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = _forward(model, batch)
        grouped_losses = []
        for horizons in HORIZON_GROUPS_V1.values():
            positions = torch.tensor(
                [HORIZONS_V1.index(horizon) for horizon in horizons], device=device
            )
            grouped_losses.append(
                _masked_huber(
                    prediction.index_select(1, positions),
                    batch["targets"].index_select(1, positions),
                    batch["target_mask"].index_select(1, positions),
                    world=world,
                )
            )
        grouped_loss = torch.stack(grouped_losses).mean()
    grouped_loss.backward()
    optimizer.step()
    peak = torch.tensor(
        [torch.cuda.max_memory_reserved(device)], dtype=torch.float64, device=device
    )
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(
            json.dumps(
                {
                    "decision": "PASS_REAL_8GPU_BF16_GROUPED_CLOCK_SMOKE",
                    "joint_loss": float(joint_loss),
                    "grouped_loss": float(grouped_loss),
                    "peak_reserved_bytes": int(peak.item()),
                    "batch_size_per_rank": 256,
                    "workers_per_rank": value["runtime"]["workers_per_rank"],
                    "may_read": False,
                    "june_read": False,
                },
                sort_keys=True,
            )
        )
    dist.barrier()
    dist.destroy_process_group()


def _render_role(role: str, metrics: dict[str, Any]) -> str:
    summary = metrics["summary"]
    lines = [
        f"# Grouped-clock {role.title()} 评测",
        "",
        (
            "> 这是直接绝对收益预测；未使用 Market＋Residual 分解。"
            + (
                "March 参与滚动时钟选择。"
                if role == "march"
                else "April 是 Development replay，不是保留 Test。"
            )
        ),
        "",
        "## 汇总",
        "",
        f"- 7-head 等权 raw RMSE：`{summary['equal_head_raw_rmse']:.8f}`；zero skill：`{summary['equal_head_zero_rmse_skill']:+.3%}`。",
        f"- ACC：`{summary['equal_head_direction_accuracy']:.3%}`；balanced ACC：`{summary['equal_head_balanced_accuracy']:.3%}`；MCC：`{summary['equal_head_mcc']:+.5f}`；AUC：`{summary['equal_head_auc']:.3%}`。",
        f"- Pearson：`{summary['equal_head_pearson']:+.5f}`；Rank IC：`{summary['equal_head_rank_ic']:+.5f}`；Top−Bottom：`{summary['equal_head_top_bottom_spread']:+.6f}`。",
        "",
        "## 逐 horizon",
        "",
        "| H | Rows | RMSE | Zero skill | MAE | Bias | Pearson | Rank IC | Spread | ACC | Majority | BAcc | MCC | AUC | Up recall | Down recall |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS_V1:
        item = metrics["by_horizon"][str(horizon)]
        direction = item["direction"]
        lines.append(
            f"| {horizon} | {item['rows']:,} | {item['rmse']:.8f} | {item['zero_rmse_skill']:+.3%} | "
            f"{item['mae']:.8f} | {item['bias']:+.8f} | {item['pearson']:+.5f} | "
            f"{item['rank_ic_mean']:+.5f} | {item['top_bottom_spread_mean']:+.6f} | "
            f"{direction['accuracy']:.3%} | {direction['majority_accuracy']:.3%} | "
            f"{direction['balanced_accuracy']:.3%} | {direction['mcc']:+.5f} | "
            f"{item['direction_auc']:.3%} | {direction['recall_up']:.3%} | {direction['recall_down']:.3%} |"
        )
    lines += [
        "",
        "ACC 排除真实收益为 0 的行；它是诊断而非 checkpoint 选择指标。May/June 未读，未执行 refit、策略、回测或交易。",
        "",
    ]
    return "\n".join(lines)


def _render_final(
    march: dict[str, Any], april: dict[str, Any], checkpoint: dict[str, Any]
) -> str:
    lines = [
        "# Courage Strict V1 Grouped-clocks Training and Evaluation Report",
        "",
        "## 结论",
        "",
        "本实验保留 V1 的整体绝对收益预测、特征、Label 和共享 PatchTST；唯一模型改动是短/中/长三组轻量 adapter 与独立时钟。Market＋Residual 分解未使用。",
        "",
        f"- 选中时钟：`{json.dumps(checkpoint['selected_group_steps'], ensure_ascii=False, sort_keys=True)}`。",
        f"- March RMSE / zero skill：`{march['summary']['equal_head_raw_rmse']:.8f}` / `{march['summary']['equal_head_zero_rmse_skill']:+.3%}`。",
        f"- April RMSE / zero skill：`{april['summary']['equal_head_raw_rmse']:.8f}` / `{april['summary']['equal_head_zero_rmse_skill']:+.3%}`。",
        f"- March ACC / BAcc：`{march['summary']['equal_head_direction_accuracy']:.3%}` / `{march['summary']['equal_head_balanced_accuracy']:.3%}`。",
        f"- April ACC / BAcc：`{april['summary']['equal_head_direction_accuracy']:.3%}` / `{april['summary']['equal_head_balanced_accuracy']:.3%}`。",
        f"- March Rank IC：`{march['summary']['equal_head_rank_ic']:+.5f}`；April Rank IC：`{april['summary']['equal_head_rank_ic']:+.5f}`。",
        "",
        "## 稳定性判断",
        "",
        "若 April 仍未获得正 zero-RMSE skill，或关键长周期 Rank IC/spread 再次翻负，则 grouped clocks 只修复优化时钟，未解决状态不稳定，模型不应晋升。",
        "",
        "## 边界",
        "",
        "March 是滚动选择证据，April 是 Development replay；两者都不是未来 blind Test。May/June 未读。未执行 refit、策略、回测、交易或远端推送。",
        "",
    ]
    return "\n".join(lines)


def evaluate(role: str) -> None:
    _validate_config()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    if world != 8 or not torch.cuda.is_available():
        raise RuntimeError("formal evaluation requires 8 GPUs")
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    device = torch.device("cuda", local)
    checkpoint_path = RUN_ROOT / "assembled_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("market_residual_decomposition") is not False:
        raise RuntimeError("estimand drift")
    if role == "march":
        provider = ROOT / "data/absolute_return_direct_v1/qlib_provider"
        segment = ("2026-03-02", "2026-04-01")
    elif role == "april":
        provider = ROOT / "data/absolute_return_direct_v1/april_replay_provider"
        segment = ("2026-04-01", "2026-05-01")
    else:
        raise RuntimeError(f"unknown role: {role}")
    dataset = CourageStrictV1Dataset(provider_root=provider, segments={role: segment})
    evaluation_scalers = checkpoint["scalers"]
    if role == "april":
        catalog_path = provider / "_courage_strict_v1_qlib_catalog.json"
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        main_catalog = (
            ROOT
            / "data/absolute_return_direct_v1/qlib_provider/_courage_strict_v1_qlib_catalog.json"
        )
        if (
            catalog.get("decision") != "PASS_V1_APRIL_REPLAY_PROVIDER_MATERIALIZATION"
            or catalog.get("development_replay_scope") != ["2026-04-01", "2026-05-01"]
            or catalog.get("frozen_context_provider_catalog_sha256")
            != checkpoint["scalers"].get("provider_catalog_sha256")
            or checkpoint["scalers"].get("provider_catalog_sha256")
            != _sha256(main_catalog)
            or catalog.get("may_read") is not False
            or catalog.get("june_read") is not False
            or catalog.get("training_executed") is not False
            or catalog.get("checkpoint_selection_executed") is not False
        ):
            raise RuntimeError("April replay transfer identity drift")
        # This is the accepted V1 replay transfer: learned statistics stay
        # byte-identical; only the in-memory provider binding changes.
        evaluation_scalers = copy.deepcopy(checkpoint["scalers"])
        evaluation_scalers["provider_catalog_sha256"] = _sha256(catalog_path)
    scaled = dataset.prepare(role, scalers=evaluation_scalers, cache_capacity=8)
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
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    chunks = []
    with torch.no_grad():
        for batch in loader:
            moved = _move(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = _forward(model, moved)
            prediction = prediction.float()
            for position, horizon in enumerate(HORIZONS_V1):
                stats = checkpoint["scalers"]["targets"][str(horizon)]
                prediction[:, position] = (
                    prediction[:, position] * stats["iqr"] + stats["median"]
                )
            chunks.append(prediction.cpu().numpy())
    values = np.concatenate(chunks)
    output = RUN_ROOT / "evaluation" / role
    if rank == 0:
        if output.exists():
            raise RuntimeError(f"evaluation exists: {output}")
        (output / "fragments").mkdir(parents=True)
    dist.barrier()
    fragment = pd.DataFrame({"row_index": indices})
    for position, horizon in enumerate(HORIZONS_V1):
        fragment[f"prediction_{horizon}"] = values[:, position]
    fragment_path = output / "fragments" / f"rank-{rank:02d}.parquet"
    fragment.to_parquet(fragment_path, index=False, compression="zstd")
    dist.barrier()
    if rank == 0:
        merged = pd.concat(
            [
                pd.read_parquet(output / "fragments" / f"rank-{item:02d}.parquet")
                for item in range(world)
            ],
            ignore_index=True,
        ).sort_values("row_index")
        if not np.array_equal(merged.row_index.to_numpy(), np.arange(len(scaled))):
            raise RuntimeError("prediction identity drift")
        raw = dataset.prepare(role, cache_capacity=8)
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
        metrics = enrich_metrics(
            metrics=evaluate_predictions(raw=raw, predictions=frame),
            raw=raw,
            predicted=frame.to_numpy(dtype=np.float64),
        )
        metrics.update(
            {
                "schema_version": "courage_strict_grouped_clocks_evaluation_v1",
                "role": role,
                "checkpoint_sha256": _sha256(checkpoint_path),
                "selected_group_steps": checkpoint["selected_group_steps"],
                "is_unseen_test": False,
                "may_read": False,
                "june_read": False,
            }
        )
        frame.to_parquet(output / "predictions.parquet", compression="zstd")
        _atomic_json(output / "metrics.json", metrics)
        (output / f"{role.upper()}_REPORT.md").write_text(_render_role(role, metrics))
        other = "april" if role == "march" else "march"
        other_path = output.parent / other / "metrics.json"
        if other_path.is_file():
            other_metrics = json.loads(other_path.read_text())
            march, april = (
                (metrics, other_metrics)
                if role == "march"
                else (other_metrics, metrics)
            )
            report = _render_final(march, april, checkpoint)
            (RUN_ROOT / "TRAINING_AND_EVALUATION_REPORT.md").write_text(report)
            stable_horizons = all(
                march["by_horizon"][str(horizon)]["rank_ic_mean"] > 0
                and april["by_horizon"][str(horizon)]["rank_ic_mean"] > 0
                and march["by_horizon"][str(horizon)]["top_bottom_spread_mean"] > 0
                and april["by_horizon"][str(horizon)]["top_bottom_spread_mean"] > 0
                for horizon in (120, 240, 480)
            )
            stability_pass = (
                april["summary"]["equal_head_zero_rmse_skill"] > 0 and stable_horizons
            )
            terminal = {
                "schema_version": "courage_strict_grouped_clocks_terminal_v1",
                "decision": (
                    "PASS_BOUNDED_GROUPED_CLOCKS_DEVELOPMENT_STABILITY"
                    if stability_pass
                    else "FAIL_GROUPED_CLOCKS_DEVELOPMENT_STABILITY_GATE"
                ),
                "stability_gate_pass": stability_pass,
                "stable_120_240_480_rank_ic_and_spread": stable_horizons,
                "checkpoint_sha256": _sha256(checkpoint_path),
                "march_metrics_sha256": _sha256(
                    output.parent / "march" / "metrics.json"
                ),
                "april_metrics_sha256": _sha256(
                    output.parent / "april" / "metrics.json"
                ),
                "may_read": False,
                "june_read": False,
                "refit_executed": False,
                "strategy_executed": False,
                "backtest_executed": False,
                "trading_executed": False,
                "remote_push_executed": False,
            }
            _atomic_json(RUN_ROOT / "_terminal_manifest.json", terminal)
    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("smoke", "train", "evaluate-march", "evaluate-april")
    )
    args = parser.parse_args()
    if args.command == "smoke":
        smoke()
    elif args.command == "train":
        train()
    else:
        evaluate(args.command.removeprefix("evaluate-"))


if __name__ == "__main__":
    main()
