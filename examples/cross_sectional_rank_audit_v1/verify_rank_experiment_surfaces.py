#!/usr/bin/env python3
"""Verify the uniform V5+ Rank documentation and inference surfaces."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = Path(__file__).with_name("rank_experiment_surfaces.json")
REQUIRED_DOCS = (
    "README.md",
    "EXPERIMENT_CONTRACT.md",
    "TRAINING_REPORT.md",
    "EVALUATION_REPORT.md",
    "INFERENCE_DATA.md",
    "TRAIN_VALID_LOSS_CURVE.png",
    "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
)
REQUIRED_ARTIFACTS = ("manifest.json", "loss_curve.json")
COMMON_PREDICTION_COLUMNS = {
    "calendar_index",
    "symbol_position",
    "date",
    "industry_id",
    "prediction",
    "target",
    "raw_target",
    "residual_target",
    "signal_population_member",
    "price_outcome_observed",
    "execution_state",
    "minute_slot",
    "turnover_t1",
    "market_cap_log",
}


def _inside(relative: str) -> Path:
    path = (ROOT / relative).resolve()
    path.relative_to(ROOT.resolve())
    return path


def verify() -> dict[str, object]:
    value = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if value.get("schema_version") != "cross_sectional_rank_experiment_surfaces_v1":
        raise RuntimeError("Rank experiment surface registry identity drift")
    if not _inside(value["documentation_standard"]).is_file():
        raise RuntimeError("Rank documentation standard absent")

    failures: list[str] = []
    prediction_files = 0
    for experiment in value["experiments"]:
        experiment_id = experiment["experiment_id"]
        docs = _inside(experiment["docs_dir"])
        artifacts = _inside(experiment["artifact_dir"])
        for name in REQUIRED_DOCS:
            if not (docs / name).is_file():
                failures.append(f"{experiment_id}: missing document {name}")
        for name in REQUIRED_ARTIFACTS:
            if not (artifacts / name).is_file():
                failures.append(f"{experiment_id}: missing artifact {name}")

        manifest_path = artifacts / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("experiment_id") != experiment_id:
                failures.append(f"{experiment_id}: manifest experiment identity drift")
            if manifest.get("decision") != experiment["decision"]:
                failures.append(f"{experiment_id}: manifest decision drift")
            if int(manifest.get("best_step", -1)) != int(experiment["best_step"]):
                failures.append(f"{experiment_id}: manifest best step drift")

        required_columns = COMMON_PREDICTION_COLUMNS | set(
            experiment["required_score_columns"]
        )
        for segment in value["canonical_segments"]:
            path = artifacts / f"{segment}_predictions.parquet"
            if not path.is_file():
                failures.append(f"{experiment_id}: missing {segment} prediction")
                continue
            parquet = pq.ParquetFile(path)
            prediction_files += 1
            if parquet.metadata.num_rows != int(experiment["rows"][segment]):
                failures.append(f"{experiment_id}: {segment} row count drift")
            missing = required_columns - set(parquet.schema_arrow.names)
            if missing:
                failures.append(
                    f"{experiment_id}: {segment} missing columns {sorted(missing)}"
                )
            for suffix in (
                "global_daily_metrics.csv",
                "global_signal_metrics.csv",
                "outcome_score_decile_signal_metrics.csv",
            ):
                if not (artifacts / f"{segment}_{suffix}").is_file():
                    failures.append(f"{experiment_id}: missing {segment}_{suffix}")

    if failures:
        raise RuntimeError("Rank experiment surface verification failed:\n" + "\n".join(failures))
    return {
        "decision": "PASS_UNIFORM_RANK_DOCUMENT_AND_INFERENCE_SURFACES",
        "experiments_verified": len(value["experiments"]),
        "canonical_prediction_files_verified": prediction_files,
        "unread_cutoff": value["unread_cutoff"],
    }


if __name__ == "__main__":
    print(json.dumps(verify(), ensure_ascii=False, indent=2, sort_keys=True))

