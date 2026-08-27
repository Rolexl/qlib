#!/usr/bin/env python3
"""Build the two pre-Train PIT days needed by the 480-minute lookback."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd

from population_audit import _atomic_json, _atomic_parquet, _load, _sha, build_membership

CONFIG = Path(__file__).with_name("population_audit_contract.json")


def main() -> None:
    config, root, inputs = _load(CONFIG.resolve())
    support = copy.deepcopy(config)
    support["scope"]["start_inclusive"] = "2025-06-27"
    support["scope"]["end_exclusive"] = "2025-07-01"
    support["scope"]["periods"] = {"feature_support": ["2025-06-27", "2025-07-01"]}
    membership, daily = build_membership(support, inputs)
    expected = {"2025-06-27", "2025-06-30"}
    actual = set(membership["session_date"].dt.strftime("%Y-%m-%d"))
    if actual != expected or len(daily) != 2:
        raise RuntimeError("V7 feature-support exchange-day geometry drift")
    if not (
        membership["observations"].eq(20).all()
        and membership["valid_observations"].eq(20).all()
        and membership["turnover_mean_20_percent"].between(5, 10, inclusive="both").all()
        and membership["candidate_percentile"].between(.1, .9, inclusive="both").all()
    ):
        raise RuntimeError("V7 feature-support PIT rule drift")
    output = root / config["outputs"]["root"]
    path = output / "feature_support_membership_daily.parquet"
    _atomic_parquet(path, membership)
    active = pd.read_parquet(output / "membership_daily.parquet")
    provider_membership = pd.concat([membership, active], ignore_index=True).sort_values(
        ["session_date", "instrument"], kind="mergesort"
    ).reset_index(drop=True)
    if provider_membership.duplicated(["session_date", "instrument"]).any():
        raise RuntimeError("V7 provider-support membership identity duplicated")
    provider_path = output / "provider_membership_daily.parquet"
    _atomic_parquet(provider_path, provider_membership)
    manifest = {
        "schema_version": "cross_sectional_alpha_v7_feature_support_membership_v1",
        "experiment_id": config["experiment_id"],
        "decision": "PASS_V7_CAUSAL_480M_FEATURE_SUPPORT_MEMBERSHIP",
        "dates": sorted(actual), "rows": len(membership),
        "symbols": int(membership["instrument"].nunique()),
        "population_contract_sha256": _sha(CONFIG),
        "membership_sha256": _sha(path),
        "provider_membership_sha256": _sha(provider_path),
        "provider_membership_rows": len(provider_membership),
        "lookback_only_not_training_population": True,
        "model_training_executed": False, "april_or_later_read": False,
    }
    _atomic_json(output / "feature_support_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
