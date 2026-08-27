#!/usr/bin/env python3
"""Build the independent V5 full-population source-v2 data identity."""

from __future__ import annotations

import json
from pathlib import Path

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.materialization import (
    build_v5_materialization,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = (
    ROOT
    / "examples/cross_sectional_alpha_v5_infra_clean_120m/materialization_config.json"
)


def main() -> None:
    manifest = build_v5_materialization(CONFIG)
    value = json.loads(manifest.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "decision": value["decision"],
                "manifest": str(manifest),
                "population_rows": value["population_rows"],
                "observed_target_rows": value["observed_target_rows"],
                "signal_times": value["signal_times"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
