#!/usr/bin/env python3
"""Build V7-only source-semantics-v2 shards, including lookback support."""

from __future__ import annotations

import json
from pathlib import Path

from qlib.contrib.data.cross_sectional_alpha_v7_pit20_5_10_mid80_120m.provider import build_supplement


ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "artifacts/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/population_audit_v1"
OUTPUT = ROOT / "data/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/provider_supplement_v1"
BASE_CATALOG_SHA256 = "b1670f45e4edb9d5d777db61823d5c0d84387ebc1171377eb0cda3154ea56847"


def main() -> None:
    outcome = json.loads((AUDIT / "outcome_manifest.json").read_text(encoding="utf-8"))
    if outcome.get("decision") != "PASS_V7_STAGE2_OUTCOME_AND_PURGE_AUDIT_READY_FOR_FEATURE_MATERIALIZATION":
        raise RuntimeError("V7 outcome gate absent")
    support = json.loads((AUDIT / "feature_support_manifest.json").read_text(encoding="utf-8"))
    if support.get("decision") != "PASS_V7_CAUSAL_480M_FEATURE_SUPPORT_MEMBERSHIP":
        raise RuntimeError("V7 causal feature-support gate absent")
    path = build_supplement(root=ROOT, membership_path=AUDIT / "provider_membership_daily.parquet", output_root=OUTPUT, base_catalog_sha256=BASE_CATALOG_SHA256)
    print(path)


if __name__ == "__main__":
    main()
