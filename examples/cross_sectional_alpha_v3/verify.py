#!/usr/bin/env python3
"""Independent completion verifier for V3 feature materialization and training."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import torch

from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file
from qlib.contrib.data.cross_sectional_alpha_v3.feature_reconstruction import RECONSTRUCTED_FEATURES


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v3/config.json"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    run = ROOT / config["roots"]["artifact_root"]
    output = run / "training_120m"
    doc = ROOT / config["roots"]["documentation_root"]
    feature_root = ROOT / config["roots"]["feature_overlay_root"]

    feature_manifest_path = feature_root / "manifest.json"
    prep_path = run / "preparation/manifest.json"
    sanity_path = run / "sanity/manifest.json"
    runtime_path = run / "runtime_profile/manifest.json"
    contract_path = output / "training_contract.json"
    training_path = output / "manifest.json"
    feature = json.loads(feature_manifest_path.read_text(encoding="utf-8"))
    prep = json.loads(prep_path.read_text(encoding="utf-8"))
    sanity = json.loads(sanity_path.read_text(encoding="utf-8"))
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    training = json.loads(training_path.read_text(encoding="utf-8"))

    require(feature.get("decision") == "PASS_V3_FEATURE_SEQUENCE_MATERIALIZATION", "feature gate")
    require(tuple(feature.get("feature_order", ())) == RECONSTRUCTED_FEATURES, "feature order")
    require(feature.get("future_label_field_read_for_feature_construction") is False, "label-free features")
    require(feature.get("april_or_later_read") is False, "feature time boundary")
    feature_item = feature["files"][0]
    feature_path = feature_root / feature_item["path"]
    require(feature_path.stat().st_size == int(feature_item["bytes"]), "feature bytes")
    require(sha256_file(feature_path) == feature_item["sha256"], "feature sha")

    require(prep.get("decision") == "PASS_V3_PREPARATION", "preparation gate")
    require(sanity.get("decision") == "PASS_V3_SANITY", "sanity gate")
    require(runtime.get("decision") == "PASS_V3_RUNTIME_PROFILE", "runtime gate")
    require(runtime.get("world_size") == 8 and runtime.get("precision") == "BF16", "runtime geometry")
    require(runtime.get("workers_per_rank") == 8, "real worker count")
    require(runtime.get("checkpoint_resume_exact") is True, "runtime resume")
    require(contract.get("config_sha256") == sha256_file(CONFIG), "training config pin")
    require(contract.get("preparation_sha256") == sha256_file(prep_path), "preparation pin")
    require(contract.get("sanity_sha256") == sha256_file(sanity_path), "sanity pin")
    require(contract.get("runtime_sha256") == sha256_file(runtime_path), "runtime pin")

    allowed = {
        "PASS_V3_120M_INCREMENTAL_DEVELOPMENT",
        "FAIL_V3_120M_NO_INCREMENTAL_PROMOTION_NO_APRIL",
    }
    require(training.get("decision") in allowed, "formal terminal decision")
    require(training.get("training_contract_sha256") == sha256_file(contract_path), "contract pin")
    require(training.get("april_or_later_read") is False, "training time boundary")
    require(
        training.get("multi_horizon_refit_strategy_backtest_trading_push_executed") is False,
        "authority boundary",
    )

    best_path, latest_path = output / "best.pt", output / "latest.pt"
    require(training.get("best_checkpoint_sha256") == sha256_file(best_path), "best hash")
    require(training.get("latest_checkpoint_sha256") == sha256_file(latest_path), "latest hash")
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    latest = torch.load(latest_path, map_location="cpu", weights_only=False)
    require(best.get("schema_version") == "cross_sectional_alpha_v3_checkpoint_v1", "best schema")
    require(latest.get("schema_version") == "cross_sectional_alpha_v3_checkpoint_v1", "latest schema")
    require(int(best["global_step"]) == int(training["best_step"]), "best step")
    require(int(latest["global_step"]) == int(contract["steps"]), "latest step")
    require(best.get("training_contract_sha256") == sha256_file(contract_path), "best contract")
    require(latest.get("training_contract_sha256") == sha256_file(contract_path), "latest contract")

    curve_path = output / "loss_curve.json"
    curve = json.loads(curve_path.read_text(encoding="utf-8"))
    require(training.get("loss_curve_sha256") == sha256_file(curve_path), "curve hash")
    steps = [int(row["global_step"]) for row in curve]
    expected = [0, *range(250, int(contract["steps"]), 250), int(contract["steps"])]
    require(steps == expected, "step-level validation schedule")
    require(sum(bool(row.get("selected_best")) for row in curve) >= 1, "best events")
    require(int(training["best_step"]) in steps, "best represented in curve")
    numeric_fields = (
        "valid_total", "valid_final_huber", "valid_industry_huber",
        "valid_residual_huber", "valid_pairwise", "valid_daily_rank_ic",
    )
    for row in curve:
        for field in numeric_fields:
            require(field in row and math.isfinite(float(row[field])), f"finite curve {field}")

    curve_image = output / "TRAIN_VALID_LOSS_CURVE.png"
    component_image = output / "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png"
    require(training.get("train_valid_curve_sha256") == sha256_file(curve_image), "curve image hash")
    require(training.get("per_head_curve_sha256") == sha256_file(component_image), "component image hash")
    require(sha256_file(curve_image) == sha256_file(doc / curve_image.name), "document curve copy")
    require(sha256_file(component_image) == sha256_file(doc / component_image.name), "document component copy")

    segment_bounds = {
        "train": tuple(config["time_protocol"]["train"]),
        "select_valid": tuple(config["time_protocol"]["select_valid"]),
        **{name: tuple(value) for name, value in config["time_protocol"]["temporal_transfer"].items()},
    }
    prediction_evidence = {}
    for name, bounds in segment_bounds.items():
        path = output / f"{name}_predictions.parquet"
        metadata = pq.ParquetFile(path).metadata
        expected_rows = int(prep["samples"][name]["rows"])
        require(metadata.num_rows == expected_rows, f"{name} row count")
        dates = pq.read_table(path, columns=["date"]).column("date").to_pylist()
        minimum, maximum = min(dates), max(dates)
        require(minimum >= bounds[0] and maximum < bounds[1], f"{name} date bounds")
        require(maximum < "2026-04-01", f"{name} post-March read")
        point_rows = int(training["segments"][name]["point"]["rows"])
        require(point_rows == expected_rows, f"{name} metric population")
        prediction_evidence[name] = {
            "rows": expected_rows,
            "minimum_date": minimum,
            "maximum_date": maximum,
            "sha256": sha256_file(path),
        }

    gate_path = output / "continuation_gate.csv"
    gate = pd.read_csv(gate_path)
    require(gate["segment"].tolist() == ["select_valid", "february", "march"], "gate segments")
    require(len(training.get("gate_rows", ())) == 3, "gate manifest rows")
    report_path = doc / "TRAINING_REPORT.md"
    report = report_path.read_text(encoding="utf-8")
    require(training["decision"] in report and f"`{training['best_step']}`" in report, "report identity")
    require("TRAIN_VALID_LOSS_CURVE.png" in report, "report curve link")
    require("PER_HEAD_TRAIN_VALID_LOSS_CURVES.png" in report, "report component link")

    core_files = [
        feature_manifest_path, prep_path, sanity_path, runtime_path, contract_path,
        training_path, best_path, latest_path, curve_path, curve_image,
        component_image, gate_path, report_path,
    ]
    verification = {
        "schema_version": "cross_sectional_alpha_v3_verification_manifest_v1",
        "decision": "PASS_V3_FEATURE_TRAINING_AND_EVALUATION_VERIFICATION",
        "formal_training_decision": training["decision"],
        "best_step": training["best_step"],
        "feature_channels_added": list(RECONSTRUCTED_FEATURES),
        "dynamic_channels_total": 20,
        "prediction_evidence": prediction_evidence,
        "core_files": [
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in core_files
        ],
        "april_or_later_read": False,
        "multi_horizon_refit_strategy_backtest_trading_push_executed": False,
    }
    atomic_json(output / "verification_manifest.json", verification)
    print(json.dumps(verification, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
