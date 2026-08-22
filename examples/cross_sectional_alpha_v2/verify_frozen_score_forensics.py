#!/usr/bin/env python3
"""Fail-closed verification for frozen V2 score-head attribution."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file


ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "examples/cross_sectional_alpha_v2/frozen_score_forensics_contract.json"
RUN = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/training_120m"
OUTPUT = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/frozen_score_forensics"
DOC = ROOT / "docs/cross_sectional_alpha_v2/FROZEN_SCORE_TAIL_ATTRIBUTION.md"


def atomic_json(path: Path, value: object) -> None:
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def main() -> None:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    if manifest["decision"] != "NO_V3_TRAINING_EARNED_COMMON_TAIL_UNDERLEARNING":
        raise RuntimeError("unexpected forensics decision")
    if manifest["classification"] != "COMMON_TAIL_UNDERLEARNING_NOT_INDUSTRY_SUM_CONTAMINATION":
        raise RuntimeError("unexpected root-cause classification")
    if manifest["contract_sha256"] != sha256_file(CONTRACT):
        raise RuntimeError("contract hash drift")
    if manifest["training_manifest_sha256"] != sha256_file(RUN / "manifest.json"):
        raise RuntimeError("training manifest hash drift")
    if manifest["verification_manifest_sha256"] != sha256_file(RUN / "verification_manifest.json"):
        raise RuntimeError("training verification hash drift")
    if manifest["report_sha256"] != sha256_file(DOC):
        raise RuntimeError("report hash drift")
    if (
        manifest["checkpoint_selection_or_promotion"] is not False
        or manifest["training_executed"] is not False
        or manifest["april_or_later_read"] is not False
        or manifest["multi_horizon_refit_strategy_backtest_trading_push_executed"] is not False
    ):
        raise RuntimeError("research-only boundary drift")

    for item in manifest["outputs"]:
        path = OUTPUT / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"output drift: {path}")
    if any(item["path"] in {"manifest.json", "verification_manifest.json"} for item in manifest["outputs"]):
        raise RuntimeError("recursive manifest identity")

    headline = pd.read_csv(OUTPUT / "headline_metrics.csv")
    expected_segments = set(contract["segments"])
    expected_scores = set(contract["scores"])
    if len(headline) != 12 or set(headline["segment"]) != expected_segments or set(headline["score"]) != expected_scores:
        raise RuntimeError("headline population drift")
    if headline.duplicated(["segment", "score"]).any():
        raise RuntimeError("duplicate headline rows")
    eligible = contract["v3_training_qualification"]["eligible_scores"]
    recomputed = {}
    for score in eligible:
        selected = headline.loc[headline["score"].eq(score)]
        recomputed[score] = bool(
            len(selected) == 3
            and (selected["rank_ic_block_lower"] > 0).all()
            and (selected["top10_minus_middle"] > 0).all()
            and (selected["top20_minus_middle"] > 0).all()
            and (selected["top10_block_lower"] > 0).all()
            and (selected["top20_block_lower"] > 0).all()
        )
    if recomputed != manifest["v3_training_qualification"] or any(recomputed.values()):
        raise RuntimeError("V3 qualification drift")

    prediction_hashes = {}
    for segment in contract["segments"]:
        path = RUN / f"{segment}_predictions.parquet"
        value = sha256_file(path)
        if value != contract["inputs"]["prediction_sha256"][segment]:
            raise RuntimeError(f"frozen prediction drift: {segment}")
        prediction_hashes[segment] = value
    if any(OUTPUT.glob("*.pt")) or (ROOT / "artifacts/cross_sectional_alpha_v3").exists():
        raise RuntimeError("unauthorized training artifact present")

    result = {
        "schema_version": "cross_sectional_alpha_v2_frozen_score_forensics_verification_v1",
        "decision": "PASS_FROZEN_SCORE_FORENSICS_ARTIFACT_AND_BOUNDARY_VERIFICATION",
        "forensics_decision": manifest["decision"],
        "classification": manifest["classification"],
        "v3_training_qualification_recomputed": recomputed,
        "prediction_sha256": prediction_hashes,
        "manifest_sha256": sha256_file(OUTPUT / "manifest.json"),
        "report_sha256": sha256_file(DOC),
        "training_executed": False,
        "april_or_later_read": False,
        "multi_horizon_refit_strategy_backtest_trading_push_executed": False,
    }
    atomic_json(OUTPUT / "verification_manifest.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
