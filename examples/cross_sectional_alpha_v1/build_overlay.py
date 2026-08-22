from __future__ import annotations

import argparse
from pathlib import Path

from qlib.contrib.data.cross_sectional_alpha_v1.overlay import build_overlay


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "examples/cross_sectional_alpha_v1/config.json",
    )
    args = parser.parse_args()
    print(build_overlay(args.config))


if __name__ == "__main__":
    main()
