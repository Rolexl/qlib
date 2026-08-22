"""Run one bounded time-safe 240/480-minute origin on exactly eight GPUs."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from qlib.contrib.data.absolute_return_index_calibrated_240_480_v1 import (
    EXPERIMENT_ID,
    ORIGINS,
)
from qlib.contrib.model.absolute_return_index_calibrated_240_480_v1 import train_origin


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--origin", choices=tuple(ORIGINS), required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("formal training requires CUDA")
    root = args.project_root.resolve()
    train_origin(root, args.origin, root / "artifacts" / EXPERIMENT_ID / args.origin)


if __name__ == "__main__":
    main()
