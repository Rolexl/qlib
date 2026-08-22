#!/usr/bin/env python3
"""Fail-closed verifier for frozen-score conditional auction filtering."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file


ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "examples/cross_sectional_alpha_v2/auction_conditional_filter_contract.json"
OUTPUT = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/auction_conditional_filter"
DOC = ROOT / "docs/cross_sectional_alpha_v2/OPENING_AUCTION_CONDITIONAL_FILTER.md"


def atomic_json(path: Path, value: object) -> None:
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def qualifies(frame: pd.DataFrame, feature: str) -> bool:
    selected = frame.loc[frame["feature"].eq(feature)].set_index("segment")
    return bool(
        len(selected) == 3
        and (selected["conditional_top10_minus_middle"] > 0).all()
        and (selected["conditional_top10_minus_middle_block_lower"] > 0).all()
        and (selected["conditional_top20_minus_middle"] > 0).all()
        and (selected["conditional_top20_minus_middle_block_lower"] > 0).all()
        and (selected.loc[["select_valid", "march"], "conditional_minus_original_top10"] >= 0).all()
        and (selected.loc[["select_valid", "march"], "conditional_minus_original_top20"] >= 0).all()
        and selected.loc["february", "conditional_minus_original_top10"] > 0
        and selected.loc["february", "conditional_minus_original_top20"] > 0
    )


def main() -> None:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    manifest_path = OUTPUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["contract_sha256"] != sha256_file(CONTRACT) or manifest["report_sha256"] != sha256_file(DOC):
        raise RuntimeError("contract or report drift")
    for name in ("auction_probe_manifest", "auction_probe_verification"):
        if manifest[f"{name}_sha256"] != sha256_file(ROOT / contract["inputs"][name]):
            raise RuntimeError(f"upstream drift: {name}")
    if any(manifest[key] is not False for key in (
        "training_executed", "checkpoint_selection_or_promotion", "april_or_later_model_population_read",
        "multi_horizon_refit_strategy_backtest_trading_remote_push_executed",
    )):
        raise RuntimeError("boundary drift")
    expected = {"headline_metrics.csv"}
    for segment in contract["segments"]:
        for feature in contract["features"]:
            expected.add(f"{segment}_{feature}_signal_metrics.csv")
            expected.add(f"{segment}_{feature}_daily_metrics.csv")
    records = {item["path"]: item for item in manifest["outputs"]}
    if set(records) != expected:
        raise RuntimeError("output file-set drift")
    for name, item in records.items():
        path = OUTPUT / name
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"output drift: {name}")
    headline = pd.read_csv(OUTPUT / "headline_metrics.csv")
    if len(headline) != 6 or headline.duplicated(["segment", "feature"]).any():
        raise RuntimeError("headline population drift")
    if set(headline["segment"]) != set(contract["segments"]) or set(headline["feature"]) != set(contract["features"]):
        raise RuntimeError("headline identity drift")
    qualification = {feature: qualifies(headline, feature) for feature in contract["features"]}
    if qualification != manifest["qualification"]:
        raise RuntimeError("qualification drift")
    expected_decision = (
        "AUCTION_CONDITIONAL_BOUNDED_INCREMENTAL_EXPERIMENT_PROPOSAL_EARNED"
        if any(qualification.values()) else contract["qualification"]["failure_decision"]
    )
    if manifest["decision"] != expected_decision:
        raise RuntimeError("decision drift")
    result = {
        "schema_version": "cross_sectional_alpha_v2_auction_conditional_filter_verification_v1",
        "decision": "PASS_AUCTION_CONDITIONAL_FILTER_ARTIFACT_AND_BOUNDARY_VERIFICATION",
        "filter_decision": manifest["decision"],
        "qualification_recomputed": qualification,
        "manifest_sha256": sha256_file(manifest_path),
        "report_sha256": sha256_file(DOC),
        "training_executed": False,
        "april_or_later_model_population_read": False,
        "multi_horizon_refit_strategy_backtest_trading_remote_push_executed": False,
    }
    atomic_json(OUTPUT / "verification_manifest.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
