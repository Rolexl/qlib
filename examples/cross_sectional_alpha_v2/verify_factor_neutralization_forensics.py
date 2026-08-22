#!/usr/bin/env python3
"""Fail-closed verification for frozen size/turnover score neutralization."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file


ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "examples/cross_sectional_alpha_v2/factor_neutralization_contract.json"
RUN = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/training_120m"
OUTPUT = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/factor_neutralization_forensics"
DOC = ROOT / "docs/cross_sectional_alpha_v2/FROZEN_FACTOR_NEUTRALIZATION_ATTRIBUTION.md"


def atomic_json(path: Path, value: object) -> None:
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def qualifies(frame: pd.DataFrame, score: str) -> bool:
    selected = frame.loc[frame["score"].eq(score)]
    return bool(
        len(selected) == 3
        and (selected["rank_ic_block_lower"] > 0).all()
        and (selected["top10_minus_middle"] > 0).all()
        and (selected["top20_minus_middle"] > 0).all()
        and (selected["top10_block_lower"] > 0).all()
        and (selected["top20_block_lower"] > 0).all()
    )


def main() -> None:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    manifest_path = OUTPUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["decision"] != "NO_V3_TRAINING_EXPOSURE_NEUTRALIZATION_NOT_SUFFICIENT":
        raise RuntimeError("unexpected factor-neutralization decision")
    if manifest["classification"] != "SIZE_TURNOVER_EXPOSURE_NOT_SUFFICIENT_FOR_TAIL_FAILURE":
        raise RuntimeError("unexpected factor-neutralization classification")
    if manifest["contract_sha256"] != sha256_file(CONTRACT):
        raise RuntimeError("contract hash drift")
    for name in ("upstream_forensics_manifest", "upstream_forensics_verification"):
        expected = sha256_file(ROOT / contract["inputs"][name])
        if manifest[f"{name}_sha256"] != expected:
            raise RuntimeError(f"{name} hash drift")
    if manifest["report_sha256"] != sha256_file(DOC):
        raise RuntimeError("report hash drift")
    if (
        manifest["checkpoint_selection_or_promotion"] is not False
        or manifest["training_executed"] is not False
        or manifest["april_or_later_read"] is not False
        or manifest["multi_horizon_refit_strategy_backtest_trading_push_executed"] is not False
    ):
        raise RuntimeError("research-only boundary drift")

    expected_files = {
        "headline_metrics.csv", "tail_concentration.csv", "top10_exposures.csv",
        "decile_payoffs.csv", "orthogonality_audit.csv",
    }
    scores = ["final_control", *contract["neutralization"]["variants"]]
    for segment in contract["segments"]:
        for score in scores:
            expected_files.update({
                f"{segment}_{score}_signal_metrics.csv",
                f"{segment}_{score}_daily_metrics.csv",
                f"{segment}_{score}_concentration_signal_metrics.csv",
            })
    output_records = {item["path"]: item for item in manifest["outputs"]}
    if set(output_records) != expected_files:
        raise RuntimeError("output file-set drift")
    for name, item in output_records.items():
        path = OUTPUT / name
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"output drift: {path}")

    headline = pd.read_csv(OUTPUT / "headline_metrics.csv")
    expected_rows = len(contract["segments"]) * len(scores)
    if (
        len(headline) != expected_rows
        or set(headline["segment"]) != set(contract["segments"])
        or set(headline["score"]) != set(scores)
        or headline.duplicated(["segment", "score"]).any()
    ):
        raise RuntimeError("headline population drift")
    eligible = contract["v3_training_qualification"]["eligible_scores"]
    qualification = {score: qualifies(headline, score) for score in eligible}
    february = headline.loc[headline["segment"].eq("february")].set_index("score")
    february_mean_fix = {
        score: bool(
            february.loc[score, "top10_minus_middle"] > 0
            and february.loc[score, "top20_minus_middle"] > 0
        )
        for score in eligible
    }
    if qualification != manifest["v3_training_qualification"] or any(qualification.values()):
        raise RuntimeError("V3 qualification drift")
    if february_mean_fix != manifest["february_mean_tail_fix"] or any(february_mean_fix.values()):
        raise RuntimeError("February mean-tail classification drift")

    orthogonality = pd.read_csv(OUTPUT / "orthogonality_audit.csv")
    if set(orthogonality["variant"]) != set(eligible):
        raise RuntimeError("neutralization variant drift")
    if orthogonality["maximum_absolute_residual_moment"].max() >= 1e-12:
        raise RuntimeError("neutralization orthogonality failed")
    signal_counts = {}
    prediction_hashes = {}
    for segment in contract["segments"]:
        prediction = RUN / f"{segment}_predictions.parquet"
        value = sha256_file(prediction)
        if value != contract["inputs"]["prediction_sha256"][segment]:
            raise RuntimeError(f"frozen prediction drift: {segment}")
        prediction_hashes[segment] = value
        expected_signals = pd.read_parquet(prediction, columns=["calendar_index"])["calendar_index"].nunique()
        signal_counts[segment] = int(expected_signals)
        for variant in eligible:
            count = len(orthogonality.loc[
                orthogonality["segment"].eq(segment) & orthogonality["variant"].eq(variant)
            ])
            if count != expected_signals:
                raise RuntimeError(f"orthogonality signal population drift: {segment}/{variant}")
    if abs(float(manifest["maximum_absolute_residual_moment"]) - float(
        orthogonality["maximum_absolute_residual_moment"].max()
    )) > 1e-24:
        raise RuntimeError("orthogonality manifest summary drift")
    if any(OUTPUT.glob("*.pt")) or (ROOT / "artifacts/cross_sectional_alpha_v3").exists():
        raise RuntimeError("unauthorized training artifact present")

    result = {
        "schema_version": "cross_sectional_alpha_v2_factor_neutralization_verification_v1",
        "decision": "PASS_FACTOR_NEUTRALIZATION_ARTIFACT_AND_BOUNDARY_VERIFICATION",
        "forensics_decision": manifest["decision"],
        "classification": manifest["classification"],
        "v3_training_qualification_recomputed": qualification,
        "february_mean_tail_fix_recomputed": february_mean_fix,
        "maximum_absolute_residual_moment": float(orthogonality["maximum_absolute_residual_moment"].max()),
        "signal_times": signal_counts,
        "prediction_sha256": prediction_hashes,
        "manifest_sha256": sha256_file(manifest_path),
        "report_sha256": sha256_file(DOC),
        "training_executed": False,
        "april_or_later_read": False,
        "multi_horizon_refit_strategy_backtest_trading_push_executed": False,
    }
    atomic_json(OUTPUT / "verification_manifest.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
