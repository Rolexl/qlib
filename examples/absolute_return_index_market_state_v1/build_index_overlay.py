"""Build the immutable five-index market-state overlay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qlib.contrib.data.absolute_return_index_market_state_v1 import (
    EXPERIMENT_ID,
    build_index_market_overlay,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/data1/lxl/workspace/datasets/.tmp/dataset/base_data/822"),
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    contract = json.loads(
        (root / "examples" / EXPERIMENT_ID / "contract_v1.json").read_text(
            encoding="utf-8"
        )
    )
    manifest = build_index_market_overlay(
        project_root=root,
        source_root=args.source_root,
        output_root=root / "data" / EXPERIMENT_ID / "index_overlay",
        expected_source_sha256=contract["source"]["sha256"],
    )
    print(manifest)


if __name__ == "__main__":
    main()
