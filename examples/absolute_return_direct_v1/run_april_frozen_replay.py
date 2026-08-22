"""Run the preregistered April replay with the frozen epoch-1 V1 model only."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from qlib.contrib.data.absolute_return_direct_v1.dataset import (
    CourageStrictV1ScaledDataset,
    CourageStrictV1TorchDataset,
    _sha256_file,
)
from qlib.contrib.data.absolute_return_direct_v1.evaluate import (
    evaluate_predictions,
)
from qlib.contrib.data.absolute_return_direct_v1.frozen_diagnostics import (
    frozen_cross_sectional_diagnostics,
)
from qlib.contrib.model.absolute_return_direct_v1 import _forward, _move
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import (
    HORIZONS_V1,
    PatchTSTCourageStrictV1,
)


class AprilFrozenReplayError(RuntimeError):
    """Raised when frozen replay identity or no-training invariants drift."""


def _canonical_sha(value: dict[str, Any]) -> str:
    encoded = (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _assert_provider(provider_root: Path) -> dict[str, Any]:
    catalog_path = provider_root / "_courage_strict_v1_qlib_catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if (
        catalog.get("decision") != "PASS_V1_APRIL_REPLAY_PROVIDER_MATERIALIZATION"
        or catalog.get("development_replay_scope") != ["2026-04-01", "2026-05-01"]
        or catalog.get("may_read") is not False
        or catalog.get("june_read") is not False
        or catalog.get("training_executed") is not False
        or catalog.get("checkpoint_selection_executed") is not False
    ):
        raise AprilFrozenReplayError(
            "April provider is not the frozen no-May/no-June replay identity"
        )
    return catalog


def _load_frozen_checkpoint(
    root: Path, provider_catalog: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    training = root / "artifacts/absolute_return_direct_v1/training"
    checkpoint_path = training / "best.pt"
    scaler_path = training / "train_scalers.json"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    scalers = json.loads(scaler_path.read_text(encoding="utf-8"))
    if (
        checkpoint.get("schema_version") != "courage_strict_v1_checkpoint_v1"
        or checkpoint.get("epoch") != 1
        or float(checkpoint.get("valid_equal_head_standardized_huber"))
        != 0.6272580532539022
        or checkpoint.get("scalers") != scalers
        or scalers.get("fit_role") != "train_only"
        or scalers.get("scaler_sha256")
        != _canonical_sha(
            {key: value for key, value in scalers.items() if key != "scaler_sha256"}
        )
    ):
        raise AprilFrozenReplayError("frozen checkpoint/scaler identity drift")
    frozen_provider = (
        root
        / "data/absolute_return_direct_v1/qlib_provider/_courage_strict_v1_qlib_catalog.json"
    )
    if scalers.get("provider_catalog_sha256") != _sha256_file(frozen_provider):
        raise AprilFrozenReplayError(
            "train scaler no longer binds to the frozen V1 provider"
        )
    if provider_catalog.get("frozen_context_provider_catalog_sha256") != scalers.get(
        "provider_catalog_sha256"
    ):
        raise AprilFrozenReplayError(
            "April context provider does not bind to frozen train scaler provider"
        )
    if checkpoint.get("industry_vocab_size") != 150:
        raise AprilFrozenReplayError("frozen industry vocabulary geometry drift")
    return checkpoint, scalers


def _write_report(
    path: Path, metrics: dict[str, Any], diagnostics: dict[str, Any]
) -> None:
    core = (120, 240, 480)
    core_positive = [
        diagnostics["horizons"][str(h)]["daily_rank_ic"]["mean"] > 0
        and diagnostics["horizons"][str(h)]["deciles"]["D10_minus_D1"] > 0
        for h in core
    ]
    if all(core_positive):
        conclusion = "REPLAY_PASS"
    elif any(core_positive):
        conclusion = "REPLAY_MIXED"
    else:
        conclusion = "REPLAY_FAIL"
    lines = [
        "# Courage Strict V1 April Development Replay",
        "",
        f"结论：`{conclusion}`。April 是已消费的 Development replay，不改变模型、checkpoint 或 V1 决策。",
        "",
        "- 仅使用 frozen epoch 1 checkpoint 与 Train-only scaler。",
        "- 无训练、无 scaler fit、无 checkpoint selection。",
        "- provider/data source closure 为 `[2026-04-01, 2026-05-01)`；May、June 均未读取。",
        "- April status 使用官方 CNInfo 4 月终止上市公告快照并复用 V1 status kernel；ST / unknown risk 均 fail-closed。",
        "- April industry 采用截至 2026-03-31 的严格已知有效分类；不使用任何后续行业快照。",
        "",
        "## 指标",
        "",
        "| H | Rows | RMSE | MAE | Bias | Pearson | Rank IC | D10-D1 | ACC | Majority | BAcc | MCC |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS_V1:
        item = metrics["by_horizon"][str(horizon)]
        d = item["direction"]
        decile = diagnostics["horizons"][str(horizon)]["deciles"]
        lines.append(
            f"| {horizon} | {item['rows']:,} | {item['rmse']:.8f} | {item['mae']:.8f} | {item['bias']:.8f} | {item['pearson']:.6f} | {item['rank_ic_mean']:.6f} | {decile['D10_minus_D1']:.8f} | {d['accuracy']:.4%} | {d['majority_accuracy']:.4%} | {d['balanced_accuracy']:.4%} | {d['mcc']:.6f} |"
        )
    lines += ["", "## 核心 horizon 的时间稳定性", ""]
    lines += [
        "| H | daily Rank IC mean | median | positive ratio | D10-D1 | decile monotonicity |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in core:
        item = diagnostics["horizons"][str(horizon)]
        ic, decile = item["daily_rank_ic"], item["deciles"]
        lines.append(
            f"| {horizon} | {ic['mean']:.6f} | {ic['median']:.6f} | {ic['positive_ratio']:.2%} | {decile['D10_minus_D1']:.8f} | {decile['monotonicity_spearman']:.3f} |"
        )
    lines += ["", "ACC 保留为诊断项，绝不作为 checkpoint 或模型选择门槛。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()
    root = args.project_root.resolve()
    provider_root = root / "data/absolute_return_direct_v1/april_replay_provider"
    output = root / "artifacts/absolute_return_direct_v1/april_development_replay"
    if output.exists():
        raise AprilFrozenReplayError("replay artifact directory already exists")
    provider_catalog = _assert_provider(provider_root)
    checkpoint, frozen_scalers = _load_frozen_checkpoint(root, provider_catalog)
    raw = CourageStrictV1TorchDataset(
        provider_root=provider_root,
        start="2026-04-01",
        end="2026-05-01",
        cache_capacity=8,
    )
    # The source scaler is verified above; only an in-memory binding is switched
    # so the generic scaled dataset may read the isolated provider.  No statistic
    # is fitted, changed, persisted, or selected.
    replay_scalers = copy.deepcopy(frozen_scalers)
    replay_scalers["provider_catalog_sha256"] = _sha256_file(
        provider_root / "_courage_strict_v1_qlib_catalog.json"
    )
    scaled = CourageStrictV1ScaledDataset(raw=raw, scalers=replay_scalers)
    device = (
        torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    )
    model = PatchTSTCourageStrictV1(
        industry_vocab_size=int(checkpoint["industry_vocab_size"])
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    loader = DataLoader(
        scaled,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    pieces: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            moved = _move(batch, device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                prediction = _forward(model, moved).float().cpu().numpy()
            for position, horizon in enumerate(HORIZONS_V1):
                stats = frozen_scalers["targets"][str(horizon)]
                prediction[:, position] = (
                    prediction[:, position] * stats["iqr"] + stats["median"]
                )
            pieces.append(prediction)
            positions.append(batch["symbol_position"].numpy())
            ends.append(batch["calendar_index"].numpy())
    values = np.concatenate(pieces)
    position = np.concatenate(positions)
    end = np.concatenate(ends)
    index = pd.MultiIndex.from_arrays(
        [raw.provider.calendar[end], np.asarray(raw.provider.qlib_symbols)[position]],
        names=["datetime", "instrument"],
    )
    predictions = pd.DataFrame(
        values,
        index=index,
        columns=[f"prediction_{horizon}" for horizon in HORIZONS_V1],
    )
    metrics = evaluate_predictions(raw=raw, predictions=predictions)
    metrics["role"] = "development_replay"
    diagnostics = frozen_cross_sectional_diagnostics(
        raw=raw, predictions=predictions, role="development_replay"
    )
    output.mkdir(parents=True)
    predictions.to_parquet(output / "april_predictions.parquet")
    (output / "april_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    (output / "april_frozen_diagnostics.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_report(
        output / "APRIL_DEVELOPMENT_REPLAY_REPORT_20260820.md", metrics, diagnostics
    )
    print(
        json.dumps(
            {
                "rows": len(predictions),
                "output": output.as_posix(),
                "device": str(device),
                "training_executed": False,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
