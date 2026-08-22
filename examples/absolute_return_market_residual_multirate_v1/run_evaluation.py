"""March/April inference for the frozen V2 multi-rate checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from examples.absolute_return_market_residual_v1.run_evaluation import (
    _apply_canonical_market_prediction,
    _market_inference,
    _render,
    _stock_inference,
)
from qlib.contrib.data.absolute_return_market_residual_v1.dataset import CourageStrictV2Dataset
from qlib.contrib.data.absolute_return_market_residual_v1.evaluate import (
    evaluate_market,
    evaluate_stock,
)
from qlib.contrib.model.patchtst_absolute_return_market_residual_v1 import (
    PatchTSTCourageStrictV2TwoLayer,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--role", choices=("march", "april"), required=True)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    root = args.project_root.resolve()
    checkpoint_path = (
        root / "artifacts/absolute_return_market_residual_multirate_v1/training/stock/best.pt"
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if (
        checkpoint.get("schema_version") != "courage_strict_v2_multirate_stock_v1"
        or checkpoint.get("market_frozen_during_stock") is not True
        or checkpoint.get("joint_finetune_executed") is not False
        or checkpoint.get("may_read")
        or checkpoint.get("june_read")
    ):
        raise RuntimeError("multi-rate checkpoint boundary drift")
    if args.role == "march":
        provider = root / "data/absolute_return_direct_v1/qlib_provider"
        overlay = root / "data/absolute_return_market_residual_v1/train_march_market_overlay"
        segment = ("2026-03-02", "2026-04-01")
    else:
        provider = root / "data/absolute_return_direct_v1/april_replay_provider"
        overlay = root / "data/absolute_return_market_residual_v1/april_market_overlay"
        segment = ("2026-04-01", "2026-05-01")
    dataset = CourageStrictV2Dataset(
        provider_root=provider,
        overlay_root=overlay,
        segments={args.role: segment},
    )
    scalers = checkpoint["scalers"]
    stock = dataset.prepare_stock(args.role, scalers=scalers)
    market = dataset.prepare_market(args.role, scalers=scalers, include_targetless=True)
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
    output = root / "artifacts/absolute_return_market_residual_multirate_v1/evaluation" / args.role
    output.mkdir(parents=True, exist_ok=False)
    stock_frame.to_parquet(output / "stock_predictions.parquet", compression="zstd")
    market_frame.to_parquet(output / "market_predictions.parquet", compression="zstd")
    evidence = {
        "schema_version": "courage_strict_v2_multirate_evaluation_v1",
        "role": args.role,
        "decision": "PASS_BOUNDED_MULTIRATE_DEVELOPMENT_EVALUATION",
        "checkpoint_sha256": _sha256(checkpoint_path),
        "checkpoint_step": checkpoint["step"],
        "market_checkpoint_sha256": checkpoint["market_checkpoint_sha256"],
        "market": market_metrics,
        "stock": stock_metrics,
        "training_executed": False,
        "checkpoint_selection_executed": False,
        "market_frozen_during_stock": True,
        "joint_finetune_executed": False,
        "may_read": False,
        "june_read": False,
    }
    (output / "metrics.json").write_text(
        json.dumps(evidence, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )
    report = _render(
        args.role,
        market_metrics,
        stock_metrics,
        "PASS_BOUNDED_MULTIRATE_DEVELOPMENT_EVALUATION",
        [
            "## Multi-rate identity",
            "",
            "- Market frozen before Stock training: `true`.",
            f"- Selected Stock step: `{checkpoint['step']}`.",
            "- Joint fine-tune executed: `false`.",
        ],
    )
    (output / f"{args.role.upper()}_REPORT.md").write_text(report)
    sibling = "april" if args.role == "march" else "march"
    sibling_metrics = output.parent / sibling / "metrics.json"
    if sibling_metrics.is_file():
        from examples.absolute_return_market_residual_multirate_v1.render_evaluation_metrics import (
            write_report,
        )

        write_report(root)
    print(output)


if __name__ == "__main__":
    main()
