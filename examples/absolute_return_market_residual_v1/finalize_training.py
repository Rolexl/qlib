"""Freeze the D2 report and Qlib Recorder identity after formal training."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import qlib
from qlib.constant import REG_CN
from qlib.workflow import R


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = root / "artifacts/absolute_return_market_residual_v1/training"
    checkpoint_path = output / "best.pt"
    history_path = output / "training_history.json"
    scaler_path = output / "train_scalers.json"
    if not all(path.is_file() for path in (checkpoint_path, history_path, scaler_path)):
        raise RuntimeError("formal D2 artifacts are incomplete")
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    history = json.loads(history_path.read_text(encoding="utf-8"))
    scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
    post_scaler_runtime_seconds = max(
        0.0, history_path.stat().st_mtime - scaler_path.stat().st_mtime
    )
    selected = min(history, key=lambda item: item["valid_compound_huber"])
    if selected["epoch"] != checkpoint["epoch"]:
        raise RuntimeError("selected epoch/checkpoint mismatch")
    if checkpoint.get("checkpoint_metric_uses_rank_ic") is not False:
        raise RuntimeError("Rank IC entered checkpoint selection")
    records = root / "artifacts/absolute_return_market_residual_v1/qlib_records"
    artifact_root = records / "artifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)
    os.environ["_MLFLOW_SERVER_ARTIFACT_ROOT"] = artifact_root.as_uri()
    uri = f"sqlite:///{records / 'mlflow.db'}"
    qlib.init(
        provider_uri={"1min": str(root / "data/absolute_return_direct_v1/qlib_provider")},
        region=REG_CN,
    )
    with R.start(experiment_name="absolute_return_market_residual_v1", uri=uri):
        recorder = R.get_recorder()
        R.log_params(
            run_id="absolute_return_market_residual_v1",
            model="Market32_StockPatchTST128_7heads",
            parameter_count=checkpoint["parameter_count"],
            train="[2025-07-01,2026-03-02)",
            valid="[2026-03-02,2026-04-01)",
            checkpoint_metric="0.5_market_Huber+0.5_alpha_Huber",
            checkpoint_metric_uses_rank_ic=False,
            ddp_world_size=8,
            precision="BF16",
        )
        R.log_metrics(
            valid_compound_huber=checkpoint["valid_compound_huber"],
            valid_market_huber=checkpoint["valid_market_huber"],
            valid_alpha_huber=checkpoint["valid_alpha_huber"],
        )
        R.save_objects(
            **{
                "training_history.json": history,
                "scaler_identity.json": {
                    "sha256": _sha256(scaler_path),
                    "scaler_sha256": scaler["scaler_sha256"],
                },
                "checkpoint_identity.json": {
                    "sha256": _sha256(checkpoint_path),
                    "epoch": checkpoint["epoch"],
                },
            }
        )
        recorder_id = recorder.id
    identity = {
        "schema_version": "courage_strict_v2_two_layer_training_terminal_v1",
        "decision": "PASS_V2_D2_FORMAL_TRAINING",
        "recorder_id": recorder_id,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "scaler_file_sha256": _sha256(scaler_path),
        "selected_epoch": checkpoint["epoch"],
        "selected_valid_compound_huber": checkpoint["valid_compound_huber"],
        "post_scaler_runtime_seconds": post_scaler_runtime_seconds,
        "checkpoint_metric_uses_rank_ic": False,
        "may_read": False,
        "june_read": False,
    }
    (output / "terminal_manifest.json").write_text(
        json.dumps(identity, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Courage Strict V2 Two-Layer — Training Report",
        "",
        "决策：`PASS_V2_D2_FORMAL_TRAINING`。",
        "",
        "- Train：`[2025-07-01, 2026-03-02)`；March Valid：`[2026-03-02, 2026-04-01)`。",
        "- Stock backbone：V1 1200/patch30/stride15/d_model128/3 layers；Market encoder：d_model32/1 layer。",
        f"- 参数量：`{checkpoint['parameter_count']:,}`；8 GPU DDP、BF16、global batch 2,048。",
        "- loss：`0.5 × standardized Market Huber + 0.5 × standardized Excess Huber`；七 heads 层内等权。",
        "- Market loss 使用独立 timestamp-level loader；每个全局 permutation cycle 内每个 timestamp 恰好一次，循环次数不依赖单个 timestamp 的股票数，因此不会按股票数量重复计权。",
        f"- scaler 完成后的正式 epoch/validation 墙钟时间：约 `{post_scaler_runtime_seconds / 60:.2f}` 分钟。",
        f"- selected epoch：`{checkpoint['epoch']}`；Valid compound Huber：`{checkpoint['valid_compound_huber']:.9f}`。",
        f"- Market Huber：`{checkpoint['valid_market_huber']:.9f}`；Excess Huber：`{checkpoint['valid_alpha_huber']:.9f}`。",
        f"- checkpoint SHA-256：`{_sha256(checkpoint_path)}`。",
        f"- scaler SHA-256：`{_sha256(scaler_path)}`；仅由 Train 拟合。",
        f"- Qlib Recorder：`{recorder_id}`。",
        "- Rank IC/ACC 均未参与 checkpoint selection；May 未读取，June 未读取。",
        "",
        "## Loss history",
        "",
        "| Epoch | Train Market | Train Excess | Valid Market | Valid Excess | Valid Compound |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for item in history:
        lines.append(
            f"| {item['epoch']} | {item['train_market_equal_head_standardized_huber']:.8f} | "
            f"{item['train_alpha_equal_head_standardized_huber']:.8f} | "
            f"{item['valid_market_equal_head_standardized_huber']:.8f} | "
            f"{item['valid_alpha_equal_head_standardized_huber']:.8f} | "
            f"{item['valid_compound_huber']:.8f} |"
        )
    report = "\n".join(lines) + "\n"
    (output / "TRAINING_REPORT.md").write_text(report, encoding="utf-8")
    docs = root / "docs/absolute_return_market_residual_v1/TRAINING_REPORT.md"
    docs.write_text(report, encoding="utf-8")
    print(docs)


if __name__ == "__main__":
    main()
