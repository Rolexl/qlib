"""Run one formal stage of the bounded V2 independent-clock experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from qlib.contrib.model.absolute_return_market_residual_multirate_v1 import train_market, train_stock


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--stage", choices=("market", "stock"), required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("formal multi-rate training requires CUDA")
    root = args.project_root.resolve()
    output = root / "artifacts/absolute_return_market_residual_multirate_v1/training" / args.stage
    if args.stage == "market":
        train_market(root, output)
    else:
        train_stock(root, output)


if __name__ == "__main__":
    main()
