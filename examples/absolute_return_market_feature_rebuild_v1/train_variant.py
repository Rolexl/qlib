"""Train one paired market feature variant on exactly eight GPUs."""

import argparse
from pathlib import Path

import torch

from qlib.contrib.data.absolute_return_market_feature_rebuild_dataset_v1 import VARIANT_FEATURES
from qlib.contrib.model.absolute_return_market_feature_rebuild_v1 import train_variant


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=tuple(VARIANT_FEATURES), required=True)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("formal training requires CUDA")
    root = args.project_root.resolve()
    train_variant(root, args.variant, root / "artifacts/absolute_return_market_feature_rebuild_v1" / args.variant)
