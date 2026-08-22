#!/usr/bin/env python3
"""Fail-closed verifier for the bounded OHLCVA feature probe."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from examples.cross_sectional_alpha_v3.run_feature_reconstruction_probe import qualify
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file
from qlib.contrib.data.cross_sectional_alpha_v3.feature_reconstruction import RECONSTRUCTED_FEATURES


ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "examples/cross_sectional_alpha_v3/feature_reconstruction_probe_contract.json"
OUTPUT = ROOT / "artifacts/cross_sectional_alpha_v3/feature_reconstruction_probe_v1"
DOC = ROOT / "docs/cross_sectional_alpha_v3/FEATURE_RECONSTRUCTION_PROBE_REPORT.md"


def atomic_json(path: Path, value: object) -> None:
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def expected_files(contract: dict) -> set[str]:
    result = {
        "train_direction_selection.csv", "raw_feature_coverage.csv", "candidate_coverage.csv",
        "standalone_metrics.csv", "partial_metrics.csv", "conditional_tail_metrics.csv",
    }
    result |= {f"{segment}_features.parquet" for segment in contract["segments"]}
    for segment in contract["segments"]:
        for family in contract["feature_families"]:
            for kind in ("standalone", "partial", "conditional"):
                result.add(f"{segment}_{family}_{kind}_daily.csv")
    return result


def main() -> None:
    contract = json.loads(CONTRACT.read_text())
    manifest_path = OUTPUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["contract_sha256"] != sha256_file(CONTRACT):
        raise RuntimeError("probe contract drift")
    if manifest["report_sha256"] != sha256_file(DOC):
        raise RuntimeError("probe report drift")
    implementation = {
        "runner": ROOT / "examples/cross_sectional_alpha_v3/run_feature_reconstruction_probe.py",
        "kernels": ROOT / "qlib/contrib/data/cross_sectional_alpha_v3/feature_reconstruction.py",
    }
    for name, path in implementation.items():
        if manifest["implementation_sha256"].get(name) != sha256_file(path):
            raise RuntimeError(f"probe implementation drift: {name}")
    for name in ("v2_training_manifest", "v2_verification_manifest"):
        if manifest[f"{name}_sha256"] != sha256_file(ROOT / contract["inputs"][name]):
            raise RuntimeError(f"upstream identity drift: {name}")
    records = {item["path"]: item for item in manifest["outputs"]}
    if set(records) != expected_files(contract):
        raise RuntimeError("probe output file-set drift")
    for name, item in records.items():
        path = OUTPUT / name
        if (
            not path.is_file() or path.stat().st_size != item["bytes"]
            or sha256_file(path) != item["sha256"]
        ):
            raise RuntimeError(f"probe output byte drift: {name}")

    directions = pd.read_csv(OUTPUT / "train_direction_selection.csv")
    if set(directions["feature"]) != set(RECONSTRUCTED_FEATURES):
        raise RuntimeError("Train direction feature identity drift")
    if not set(directions["frozen_sign"]).issubset({-1, 1}):
        raise RuntimeError("Train direction sign drift")
    candidate_names = set(RECONSTRUCTED_FEATURES) | set(contract["feature_families"])
    coverage = pd.read_csv(OUTPUT / "candidate_coverage.csv")
    standalone = pd.read_csv(OUTPUT / "standalone_metrics.csv")
    partial = pd.read_csv(OUTPUT / "partial_metrics.csv")
    conditional = pd.read_csv(OUTPUT / "conditional_tail_metrics.csv")
    expected_rows = len(contract["segments"]) * len(candidate_names)
    for name, table in (
        ("coverage", coverage), ("standalone", standalone),
        ("partial", partial), ("conditional", conditional),
    ):
        if len(table) != expected_rows or table.duplicated(["segment", "candidate"]).any():
            raise RuntimeError(f"{name} population drift")
        if set(table["segment"]) != set(contract["segments"]) or set(table["candidate"]) != candidate_names:
            raise RuntimeError(f"{name} identity drift")
    if not np.isfinite(coverage["coverage"]).all() or not coverage["coverage"].between(0, 1).all():
        raise RuntimeError("candidate coverage is invalid")

    for segment in contract["segments"]:
        feature_path = OUTPUT / f"{segment}_features.parquet"
        feature = pd.read_parquet(feature_path)
        prediction_path = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/training_120m" / f"{segment}_predictions.parquet"
        if sha256_file(prediction_path) != contract["inputs"]["prediction_sha256"][segment]:
            raise RuntimeError(f"prediction hash drift: {segment}")
        prediction = pd.read_parquet(prediction_path, columns=["calendar_index", "symbol_position"])
        prediction.sort_values(["calendar_index", "symbol_position"], inplace=True, ignore_index=True)
        if not np.array_equal(
            feature[["calendar_index", "symbol_position"]].to_numpy(),
            prediction[["calendar_index", "symbol_position"]].to_numpy(),
        ):
            raise RuntimeError(f"exact row population drift: {segment}")
        if not (pd.to_datetime(feature["date"]) < pd.Timestamp("2026-04-01")).all():
            raise RuntimeError(f"post-March feature row: {segment}")
        for feature_name in RECONSTRUCTED_FEATURES:
            available = feature[f"{feature_name}__available"].astype(bool)
            if not np.isfinite(feature.loc[available, feature_name]).all():
                raise RuntimeError(f"available feature is nonfinite: {segment}/{feature_name}")

    qualification = {
        family: qualify(family, coverage, partial, conditional, contract)
        for family in contract["feature_families"]
    }
    if qualification != manifest["qualification"]:
        raise RuntimeError("qualification recomputation drift")
    passing = [family for family, value in qualification.items() if value]
    expected_decision = (
        "PASS_FEATURE_RECONSTRUCTION_PROBE_V3_SINGLE_FAMILY_TRAINING_EARNED"
        if passing else contract["qualification"]["failure_decision"]
    )
    if manifest["decision"] != expected_decision:
        raise RuntimeError("probe decision drift")
    if not passing and manifest["selected_family"] is not None:
        raise RuntimeError("failed probe selected a family")
    if any(manifest[name] is not False for name in (
        "training_executed", "checkpoint_selected_or_promoted",
        "april_or_later_model_population_read",
        "multi_horizon_refit_strategy_backtest_trading_remote_push_executed",
    )):
        raise RuntimeError("execution boundary drift")
    if any(path.suffix in {".pt", ".pth", ".ckpt"} for path in OUTPUT.rglob("*")):
        raise RuntimeError("probe unexpectedly contains a model checkpoint")

    result = {
        "schema_version": "cross_sectional_alpha_v3_feature_reconstruction_probe_verification_v1",
        "decision": "PASS_FEATURE_RECONSTRUCTION_PROBE_ARTIFACT_POPULATION_CAUSAL_BOUNDARY_VERIFICATION",
        "probe_decision": manifest["decision"],
        "qualification_recomputed": qualification,
        "manifest_sha256": sha256_file(manifest_path),
        "report_sha256": sha256_file(DOC),
        "exact_prediction_population_verified": True,
        "available_feature_finiteness_verified": True,
        "april_or_later_model_population_read": False,
        "training_executed": False,
    }
    atomic_json(OUTPUT / "verification_manifest.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
