"""Train Courage Strict V2 under the frozen March-selection protocol."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from qlib.contrib.data.absolute_return_market_residual_v1.dataset import CourageStrictV2Dataset
from qlib.contrib.model.absolute_return_market_residual_v1 import CourageStrictV2Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("formal V2 training requires CUDA")
    root = args.project_root.resolve()
    dataset = CourageStrictV2Dataset(
        provider_root=root / "data/absolute_return_direct_v1/qlib_provider",
        overlay_root=root
        / "data/absolute_return_market_residual_v1/train_march_market_overlay",
        segments={
            "train": ("2025-07-01", "2026-03-02"),
            "valid": ("2026-03-02", "2026-04-01"),
        },
    )
    trainer = CourageStrictV2Trainer(
        output_dir=root / "artifacts/absolute_return_market_residual_v1/training",
        batch_size=args.batch_size,
        workers=args.workers,
    )
    trainer.fit(dataset)


if __name__ == "__main__":
    main()
