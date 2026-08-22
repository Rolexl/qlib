"""Run read-only frozen diagnostics on a bounded Courage Strict V1 segment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from qlib.contrib.data.absolute_return_direct_v1.dataset import CourageStrictV1Dataset
from qlib.contrib.data.absolute_return_direct_v1.frozen_diagnostics import (
    frozen_cross_sectional_diagnostics,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qlib-root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument(
        "--role", required=True, choices=("valid", "development_replay")
    )
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.qlib_root.resolve()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if not start < end or end > pd.Timestamp("2026-05-01"):
        raise RuntimeError("diagnostic range must end on or before 2026-05-01")
    if args.role == "valid" and (start, end) != (
        pd.Timestamp("2026-03-02"),
        pd.Timestamp("2026-04-01"),
    ):
        raise RuntimeError("valid diagnostic range is frozen")
    if args.role == "development_replay" and (start, end) != (
        pd.Timestamp("2026-04-01"),
        pd.Timestamp("2026-05-01"),
    ):
        raise RuntimeError("development replay range is frozen")
    raw = CourageStrictV1Dataset(
        provider_root=root / "data/absolute_return_direct_v1/qlib_provider",
        segments={args.role: (args.start, args.end)},
    ).prepare(args.role, cache_capacity=8)
    predictions = pd.read_parquet(args.predictions)
    diagnostics = frozen_cross_sectional_diagnostics(
        raw=raw, predictions=predictions, role=args.role
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(diagnostics, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
