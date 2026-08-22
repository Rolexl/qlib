"""Frozen March or April inference for Courage Strict V2 Two-Layer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from qlib.contrib.data.absolute_return_market_residual_v1.dataset import CourageStrictV2Dataset
from qlib.contrib.data.absolute_return_market_residual_v1.evaluate import (
    evaluate_market,
    evaluate_stock,
)
from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import HORIZONS_V2
from qlib.contrib.model.patchtst_absolute_return_market_residual_v1 import (
    PatchTSTCourageStrictV2TwoLayer,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _move(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _inverse(values: np.ndarray, scalers: dict, key: str) -> np.ndarray:
    output = values.astype(np.float64, copy=True)
    for position, horizon in enumerate(HORIZONS_V2):
        stats = scalers[key][str(horizon)]
        output[:, position] = output[:, position] * stats["iqr"] + stats["median"]
    return output


def _stock_inference(
    *, model, dataset, scalers, device, batch_size: int, workers: int
) -> pd.DataFrame:
    scaled = dataset
    loader = DataLoader(
        scaled,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )
    records = []
    with torch.no_grad():
        for batch in loader:
            moved = _move(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                market_scaled, alpha_scaled = model(moved, "stock")
            market = _inverse(
                market_scaled.float().cpu().numpy(), scalers, "market_targets"
            )
            alpha = _inverse(
                alpha_scaled.float().cpu().numpy(), scalers, "alpha_targets"
            )
            records.append(
                {
                    "market": market,
                    "alpha": alpha,
                    "raw_target": batch["raw_targets"].numpy(),
                    "alpha_target": batch["raw_alpha_targets"].numpy(),
                    "valid": batch["alpha_target_mask"].numpy(),
                    "symbol": batch["symbol_position"].numpy(),
                    "calendar": batch["calendar_index"].numpy(),
                }
            )
    values = {
        key: np.concatenate([item[key] for item in records]) for key in records[0]
    }
    raw_prediction = values["market"] + values["alpha"]
    raw = scaled.raw
    frame = pd.DataFrame(
        {
            "calendar_index": values["calendar"],
            "datetime": raw.provider.calendar[values["calendar"]].to_numpy(),
            "instrument": np.asarray(raw.provider.qlib_symbols)[values["symbol"]],
        }
    )
    for position, horizon in enumerate(HORIZONS_V2):
        frame[f"market_prediction_{horizon}"] = values["market"][:, position]
        frame[f"alpha_prediction_{horizon}"] = values["alpha"][:, position]
        frame[f"raw_prediction_{horizon}"] = raw_prediction[:, position]
        frame[f"raw_target_{horizon}"] = values["raw_target"][:, position]
        frame[f"alpha_target_{horizon}"] = values["alpha_target"][:, position]
        frame[f"valid_{horizon}"] = values["valid"][:, position]
    return frame


def _market_inference(
    *, model, dataset, scalers, device, batch_size: int, workers: int
) -> pd.DataFrame:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )
    predictions, targets, masks, ends = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            moved = _move(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scaled = model(moved, "market")
            predictions.append(
                _inverse(scaled.float().cpu().numpy(), scalers, "market_targets")
            )
            targets.append(batch["raw_market_targets"].numpy())
            masks.append(batch["market_target_mask"].numpy())
            ends.append(batch["calendar_index"].numpy())
    prediction = np.concatenate(predictions)
    target = np.concatenate(targets)
    valid = np.concatenate(masks)
    calendar = np.concatenate(ends)
    frame = pd.DataFrame(index=dataset.raw.calendar[calendar])
    frame.index.name = "datetime"
    for position, horizon in enumerate(HORIZONS_V2):
        frame[f"prediction_{horizon}"] = prediction[:, position]
        frame[f"target_{horizon}"] = target[:, position]
        frame[f"valid_{horizon}"] = valid[:, position]
    return frame


def _apply_canonical_market_prediction(
    stock: pd.DataFrame, market: pd.DataFrame
) -> None:
    """Use the unique timestamp-level market inference for every stock row."""
    for horizon in HORIZONS_V2:
        mapped = stock["datetime"].map(market[f"prediction_{horizon}"])
        valid = stock[f"valid_{horizon}"].to_numpy(dtype=bool)
        if mapped.loc[valid].isna().any():
            raise RuntimeError(
                f"canonical market prediction is absent for valid horizon {horizon}"
            )
        present = mapped.notna()
        stock.loc[present, f"market_prediction_{horizon}"] = mapped.loc[present]
        stock[f"raw_prediction_{horizon}"] = (
            stock[f"market_prediction_{horizon}"] + stock[f"alpha_prediction_{horizon}"]
        )


def _render(
    role: str,
    market: dict,
    stock: dict,
    outcome: str | None,
    comparison_lines: list[str],
) -> str:
    lines = [
        f"# Courage Strict V2 Two-Layer — {role.title()} Report",
        "",
        f"结论：`{outcome}`。"
        if outcome
        else "March 用于冻结 checkpoint 后的完整诊断。",
        "",
        "| H | Market Pearson | Market Weekly Pearson | Market ACC | Alpha Rank IC | Daily Rank IC | Positive IC days | Alpha D10-D1 | Raw RMSE | Raw ACC |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS_V2:
        m = market[str(horizon)]
        s = stock[str(horizon)]
        cross = s["cross_sectional"]
        lines.append(
            f"| {horizon} | {m['pearson']:.6f} | {m['weekly_pearson_mean']:.6f} | "
            f"{m['direction']['accuracy']:.4%} | {cross['rank_ic_mean']:.6f} | "
            f"{cross['daily_rank_ic_mean']:.6f} | {cross['positive_ic_day_ratio']:.2%} | "
            f"{cross['alpha_d10_minus_d1']:.8f} | {s['raw_rmse']:.8f} | "
            f"{s['raw_direction']['accuracy']:.4%} |"
        )
    lines += [
        "",
        "## 方向诊断（不参与选择）",
        "",
        "| H | Market ACC | Market Majority | Market BAcc | Market MCC | Raw ACC | Raw Majority | Raw BAcc | Raw MCC |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS_V2:
        market_direction = market[str(horizon)]["direction"]
        raw_direction = stock[str(horizon)]["raw_direction"]
        lines.append(
            f"| {horizon} | {market_direction['accuracy']:.4%} | "
            f"{market_direction['majority_accuracy']:.4%} | "
            f"{market_direction['balanced_accuracy']:.4%} | "
            f"{market_direction['mcc']:.6f} | {raw_direction['accuracy']:.4%} | "
            f"{raw_direction['majority_accuracy']:.4%} | "
            f"{raw_direction['balanced_accuracy']:.4%} | "
            f"{raw_direction['mcc']:.6f} |"
        )
    lines += [
        "",
        "## Market target / prediction distribution",
        "",
        "| H | Rows | Target mean | Target median | Target std | Pred mean | Pred median | Pred std |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS_V2:
        value = market[str(horizon)]
        lines.append(
            f"| {horizon} | {value['rows']:,} | {value['target_mean']:.8f} | "
            f"{value['target_median']:.8f} | {value['target_std']:.8f} | "
            f"{value['prediction_mean']:.8f} | {value['prediction_median']:.8f} | "
            f"{value['prediction_std']:.8f} |"
        )
    lines += [
        "",
        "## 三类输出误差",
        "",
        "| H | Market RMSE | Market MAE | Market Bias | Excess RMSE | Excess MAE | Excess Bias | Excess pooled Pearson | Raw RMSE | Raw MAE | Raw Bias | Raw Pearson |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS_V2:
        m = market[str(horizon)]
        s = stock[str(horizon)]
        lines.append(
            f"| {horizon} | {m['rmse']:.8f} | {m['mae']:.8f} | {m['bias']:.8f} | "
            f"{s['alpha_rmse']:.8f} | {s['alpha_mae']:.8f} | {s['alpha_bias']:.8f} | "
            f"{s['alpha_pooled_pearson']:.6f} | {s['raw_rmse']:.8f} | "
            f"{s['raw_mae']:.8f} | {s['raw_bias']:.8f} | "
            f"{s['raw_pooled_pearson']:.6f} |"
        )
    decile_header = "| H | " + " | ".join(f"D{i}" for i in range(1, 11)) + " |"
    decile_rule = "|---:|" + "---:|" * 10
    lines += [
        "",
        "## Excess score deciles：真实 excess return",
        "",
        decile_header,
        decile_rule,
    ]
    for horizon in HORIZONS_V2:
        deciles = stock[str(horizon)]["cross_sectional"]["alpha_deciles"]
        lines.append(
            f"| {horizon} | "
            + " | ".join(f"{deciles[str(index)]:.8f}" for index in range(1, 11))
            + " |"
        )
    lines += [
        "",
        "## 同一 excess score 排序：真实 raw return",
        "",
        decile_header,
        decile_rule,
    ]
    for horizon in HORIZONS_V2:
        deciles = stock[str(horizon)]["cross_sectional"]["raw_deciles_by_alpha_score"]
        lines.append(
            f"| {horizon} | "
            + " | ".join(f"{deciles[str(index)]:.8f}" for index in range(1, 11))
            + " |"
        )
    lines += [
        "",
        *comparison_lines,
        "",
        "ACC 是诊断项，不用于 checkpoint 或 replay outcome。",
        "May 未读取；June 未读取。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--role", choices=("march", "april"), required=True)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    root = args.project_root.resolve()
    checkpoint_path = root / "artifacts/absolute_return_market_residual_v1/training/best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("checkpoint_metric_uses_rank_ic") is not False:
        raise RuntimeError("checkpoint selection contract drift")
    if checkpoint.get("may_read") or checkpoint.get("june_read"):
        raise RuntimeError("checkpoint crossed reserved boundary")
    if args.role == "march":
        provider = root / "data/absolute_return_direct_v1/qlib_provider"
        overlay = root / "data/absolute_return_market_residual_v1/train_march_market_overlay"
        segment = ("2026-03-02", "2026-04-01")
    else:
        provider = root / "data/absolute_return_direct_v1/april_replay_provider"
        overlay = root / "data/absolute_return_market_residual_v1/april_market_overlay"
        segment = ("2026-04-01", "2026-05-01")
    data = CourageStrictV2Dataset(
        provider_root=provider,
        overlay_root=overlay,
        segments={args.role: segment},
    )
    scalers = checkpoint["scalers"]
    stock = data.prepare_stock(args.role, scalers=scalers)
    market = data.prepare_market(args.role, scalers=scalers, include_targetless=True)
    device = torch.device("cuda", 0)
    model = PatchTSTCourageStrictV2TwoLayer(
        industry_vocab_size=checkpoint["industry_vocab_size"]
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    stock_frame = _stock_inference(
        model=model,
        dataset=stock,
        scalers=scalers,
        device=device,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    market_frame = _market_inference(
        model=model,
        dataset=market,
        scalers=scalers,
        device=device,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    _apply_canonical_market_prediction(stock_frame, market_frame)
    stock_metrics = evaluate_stock(stock_frame)
    market_metrics = evaluate_market(market_frame)
    v1_march = json.loads(
        (root / "artifacts/absolute_return_direct_v1/training/valid_metrics.json").read_text()
    )["by_horizon"]
    comparison_lines = [
        "## V1 / V2 同期对照",
        "",
        "| H | V1 March Rank IC | V2 March Excess Rank IC | V1 March D10-D1 | V2 March Excess D10-D1 |",
        "|---:|---:|---:|---:|---:|",
    ]
    if args.role == "march":
        for horizon in HORIZONS_V2:
            key = str(horizon)
            comparison_lines.append(
                f"| {horizon} | {v1_march[key]['rank_ic_mean']:.6f} | "
                f"{stock_metrics[key]['cross_sectional']['rank_ic_mean']:.6f} | "
                f"{v1_march[key]['top_bottom_spread_mean']:.8f} | "
                f"{stock_metrics[key]['cross_sectional']['alpha_d10_minus_d1']:.8f} |"
            )
    else:
        v1_april = json.loads(
            (
                root
                / "artifacts/absolute_return_direct_v1/april_development_replay/april_metrics.json"
            ).read_text()
        )["by_horizon"]
        v2_march = json.loads(
            (
                root / "artifacts/absolute_return_market_residual_v1/march/metrics.json"
            ).read_text()
        )["stock"]
        comparison_lines = [
            "## March → April 核心 horizon 对照",
            "",
            "| H | V1 March Rank IC | V1 April Rank IC | V2 March Excess Rank IC | V2 April Excess Rank IC | V2 April Daily Rank IC | V2 April Positive IC Days | V2 April D10-D1 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for horizon in (120, 240, 480):
            key = str(horizon)
            v2a = stock_metrics[key]["cross_sectional"]
            v2m = v2_march[key]["cross_sectional"]
            comparison_lines.append(
                f"| {horizon} | {v1_march[key]['rank_ic_mean']:.6f} | "
                f"{v1_april[key]['rank_ic_mean']:.6f} | {v2m['rank_ic_mean']:.6f} | "
                f"{v2a['rank_ic_mean']:.6f} | {v2a['daily_rank_ic_mean']:.6f} | "
                f"{v2a['positive_ic_day_ratio']:.2%} | {v2a['alpha_d10_minus_d1']:.8f} |"
            )
    outcome = None
    if args.role == "april":
        checks = []
        positive_day = []
        non_reversed = []
        for horizon in (120, 240, 480):
            cross = stock_metrics[str(horizon)]["cross_sectional"]
            checks.append(
                cross["daily_rank_ic_mean"] > 0 and cross["alpha_d10_minus_d1"] > 0
            )
            positive_day.append(cross["positive_ic_day_ratio"] >= 0.5)
            non_reversed.append(cross["decile_monotonicity"] >= 0)
        if all(checks) and sum(positive_day) >= 2 and all(non_reversed):
            outcome = "TWO_LAYER_REPLAY_PASS"
        elif any(checks) or sum(positive_day) >= 2:
            outcome = "TWO_LAYER_REPLAY_MIXED"
        else:
            outcome = "TWO_LAYER_REPLAY_FAIL"
    output = root / f"artifacts/absolute_return_market_residual_v1/{args.role}"
    output.mkdir(parents=True, exist_ok=False)
    stock_frame.to_parquet(output / "stock_predictions.parquet", compression="zstd")
    market_frame.to_parquet(output / "market_predictions.parquet", compression="zstd")
    evidence = {
        "schema_version": "courage_strict_v2_two_layer_evaluation_v1",
        "role": args.role,
        "outcome": outcome,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "checkpoint_epoch": checkpoint["epoch"],
        "market": market_metrics,
        "stock": stock_metrics,
        "training_executed": False,
        "scaler_fit_executed": False,
        "checkpoint_selection_executed": False,
        "canonical_market_prediction_population": "unique_timestamp_horizon",
        "may_read": False,
        "june_read": False,
    }
    (output / "metrics.json").write_text(
        json.dumps(evidence, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    report_name = (
        "MARCH_VALID_REPORT.md" if args.role == "march" else "APRIL_REPLAY_REPORT.md"
    )
    report = _render(
        args.role,
        market_metrics,
        stock_metrics,
        outcome,
        comparison_lines,
    )
    (output / report_name).write_text(report, encoding="utf-8")
    docs = root / "docs/absolute_return_market_residual_v1" / report_name
    docs.write_text(report, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
