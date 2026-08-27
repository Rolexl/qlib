#!/usr/bin/env python3
"""Run the config-driven independent V5 evaluator/verifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.verifier import verify_run

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--no-write", action="store_true")
    arguments = parser.parse_args()
    result = verify_run(arguments.config, write_manifest=not arguments.no_write)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
