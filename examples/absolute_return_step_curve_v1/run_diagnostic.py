"""Run the bounded Courage Strict V1 step-granular diagnostic under torchrun."""

from __future__ import annotations

import argparse
from pathlib import Path

from qlib.contrib.model.absolute_return_step_curve_v1 import run_step_curve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.json"),
    )
    args = parser.parse_args()
    run_step_curve(args.config)


if __name__ == "__main__":
    main()
