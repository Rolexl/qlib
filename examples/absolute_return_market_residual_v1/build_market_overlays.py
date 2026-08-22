"""Build D0/D1 timestamp-level market overlays without training."""

from __future__ import annotations

import argparse
from pathlib import Path

from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import (
    build_market_overlay,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()
    base = root / "data/absolute_return_market_residual_v1"
    outputs = (
        build_market_overlay(
            provider_root=root / "data/absolute_return_direct_v1/qlib_provider",
            output_root=base / "train_march_market_overlay",
            role="train_march",
        ),
        build_market_overlay(
            provider_root=root / "data/absolute_return_direct_v1/april_replay_provider",
            output_root=base / "april_market_overlay",
            role="april_replay",
        ),
    )
    print("\n".join(str(path) for path in outputs), flush=True)


if __name__ == "__main__":
    main()
