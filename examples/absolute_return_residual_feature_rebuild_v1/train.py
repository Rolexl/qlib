"""Run the independent residual feature rebuild on exactly eight GPUs."""

from pathlib import Path
import torch

from qlib.contrib.model.absolute_return_residual_feature_rebuild_v1 import train


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("formal training requires CUDA")
    root = Path(__file__).resolve().parents[2]
    train(root, root / "artifacts/absolute_return_residual_feature_rebuild_v1/run_v1")
