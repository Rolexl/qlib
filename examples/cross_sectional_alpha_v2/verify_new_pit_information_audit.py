#!/usr/bin/env python3
"""Fail-closed verifier for the new-PIT-information availability audit."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file


ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "examples/cross_sectional_alpha_v2/new_pit_information_audit_contract.json"
OUTPUT = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/new_pit_information_audit"
DOC = ROOT / "docs/cross_sectional_alpha_v2/NEW_PIT_INFORMATION_AVAILABILITY_AUDIT.md"


def atomic_json(path: Path, value: object) -> None:
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def main() -> None:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    manifest_path = OUTPUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["decision"] != "NO_GENUINELY_NEW_STOCK_LEVEL_PIT_FAMILY_READY_FOR_TRAINING":
        raise RuntimeError("audit decision drift")
    if manifest["contract_sha256"] != sha256_file(CONTRACT) or manifest["report_sha256"] != sha256_file(DOC):
        raise RuntimeError("contract or report hash drift")
    upstream = ROOT / contract["inputs"]["upstream_factor_verification"]
    if manifest["upstream_factor_verification_sha256"] != sha256_file(upstream):
        raise RuntimeError("upstream verification hash drift")
    if any(manifest[key] is not False for key in (
        "training_candidate_earned", "training_executed", "checkpoint_selection_or_promotion",
        "target_or_future_return_used", "april_or_later_model_population_read",
        "strategy_backtest_trading_remote_push_executed",
    )):
        raise RuntimeError("audit boundary drift")
    expected = {"source_inventory.json", "population_coverage.csv", "auction_distribution.csv",
                "corporate_action_coverage.csv", "candidate_decisions.csv"}
    records = {item["path"]: item for item in manifest["outputs"]}
    if set(records) != expected:
        raise RuntimeError("audit output file-set drift")
    for name, item in records.items():
        path = OUTPUT / name
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"audit output drift: {name}")
    coverage = pd.read_csv(OUTPUT / "population_coverage.csv")
    if set(coverage["segment"]) != set(contract["segments"]) or len(coverage) != 4:
        raise RuntimeError("population segment drift")
    gate = float(contract["opening_auction"]["coverage_gate"])
    recomputed_auction = bool((coverage["auction_valid_price_coverage"] >= gate).all())
    if recomputed_auction != manifest["auction_availability_probe_earned"]:
        raise RuntimeError("auction availability decision drift")
    candidates = pd.read_csv(OUTPUT / "candidate_decisions.csv")
    if set(candidates["family"]) != set(contract["candidate_families"]) or candidates["training_ready"].any():
        raise RuntimeError("candidate training readiness drift")
    inventory = json.loads((OUTPUT / "source_inventory.json").read_text(encoding="utf-8"))
    if inventory["transaction_and_orderbook_flow_matches"]:
        raise RuntimeError("unexpected local transaction/orderbook source")
    result = {
        "schema_version": "cross_sectional_alpha_v2_new_pit_information_audit_verification_v1",
        "decision": "PASS_NEW_PIT_INFORMATION_AVAILABILITY_AUDIT",
        "audit_decision": manifest["decision"],
        "auction_availability_probe_earned_recomputed": recomputed_auction,
        "training_candidate_earned": False,
        "manifest_sha256": sha256_file(manifest_path),
        "report_sha256": sha256_file(DOC),
        "training_executed": False,
        "target_or_future_return_used": False,
        "april_or_later_model_population_read": False,
        "strategy_backtest_trading_remote_push_executed": False,
    }
    atomic_json(OUTPUT / "verification_manifest.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
