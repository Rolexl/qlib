"""Run the continuous V1 training control on the accepted 10%-15% PIT pool."""

from __future__ import annotations

import argparse
from pathlib import Path

from qlib.contrib.model.absolute_return_continuous_v1 import train_origin

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/absolute_return_continuous_v1/config_pit_10_15_v1.json"
OUTPUT = (
    ROOT
    / "artifacts/absolute_return_pit_10_15_v1/run_eval50_v1/origin_2026_01"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "smoke50", "train", "resume"))
    args = parser.parse_args()
    if args.command == "smoke":
        train_origin(
            CONFIG,
            origin="origin_2026_01",
            output_override=ROOT
            / "artifacts/absolute_return_pit_10_15_v1/smoke_eval50_v1",
            maximum_steps=2,
        )
    elif args.command == "smoke50":
        train_origin(
            CONFIG,
            origin="origin_2026_01",
            output_override=ROOT
            / "artifacts/absolute_return_pit_10_15_v1/smoke_eval50_v1",
            maximum_steps=50,
        )
    elif args.command == "train":
        train_origin(CONFIG, origin="origin_2026_01")
    else:
        train_origin(CONFIG, origin="origin_2026_01", resume_from=OUTPUT / "last.pt")


if __name__ == "__main__":
    main()
