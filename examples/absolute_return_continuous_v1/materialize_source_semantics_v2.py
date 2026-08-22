"""Materialize the bounded 10%-15% V2 feature/sequence provider."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qlib.contrib.data.absolute_return_direct_v1.feature_sequence_source_semantics_v2 import (
    build_source_semantics_v2_provider,
)


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "data/absolute_return_direct_v1/qlib_provider_source_semantics_v2",
    )
    args = parser.parse_args()
    result = build_source_semantics_v2_provider(
        project_root=ROOT,
        output_root=args.output,
        workers=args.workers,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
