#!/usr/bin/env python3
"""Fit/select the exact-full-PIT Ridge comparator and diagnostic baselines."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.evaluation import (
    V5EvaluationError,
    bootstrap_spec_from_mapping,
    cross_sectional_metrics,
    point_metrics,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.dataset import (
    V5RawDataset,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.provider import (
    sha256_file,
)
from qlib.contrib.model.cross_sectional_alpha_v5_baseline import (
    baseline_prediction_frame,
    fit_streaming_ridge,
    predict_ridge_and_diagnostics,
    select_ridge_alpha,
)
from qlib.contrib.model.cross_sectional_alpha_v5_execution import (
    atomic_json,
    close_v5_array_cache,
    implementation_code_identity,
    load_formal_config,
    require_generated_gate,
    reuse_or_reject_gate_output,
    segment_bounds,
    upstream_gate,
    validate_manifest_files,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"
# Ridge traverses each segment strictly symbol-major and never revisits a
# completed symbol.  A one-symbol cache therefore has identical file-open and
# numerical behavior while avoiding unnecessary VMA pressure in this CPU-only
# comparator process.  The runner SHA and terminal manifest freeze this value.
RIDGE_SYMBOL_MAJOR_CACHE_CAPACITY = 1


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.partial-{uuid.uuid4().hex}"
    frame.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, path)


def diagnostic_metrics(frame: pd.DataFrame, bootstrap: Any) -> dict[str, Any]:
    observed = frame["price_outcome_observed"].to_numpy(dtype=bool)
    result: dict[str, Any] = {
        "point": point_metrics(
            frame.loc[observed, "target"].to_numpy(dtype=np.float64),
            frame.loc[observed, "prediction"].to_numpy(dtype=np.float64),
        )
    }
    per_signal_std = frame.groupby("calendar_index", sort=False)["prediction"].std(
        ddof=0
    )
    if bool((per_signal_std > 0).any()):
        try:
            cross, _, _ = cross_sectional_metrics(frame, bootstrap=bootstrap)
            result["cross_sectional"] = cross
        except V5EvaluationError as error:
            result["cross_sectional"] = {"defined": False, "reason": str(error)}
    else:
        result["cross_sectional"] = {
            "defined": False,
            "reason": "constant score has no cross-sectional ordering",
        }
    return result


def main() -> None:
    config = load_formal_config(CONFIG)
    if config["authority"].get("same_population_baselines") is not True:
        raise RuntimeError("V5 same-population baseline authority absent")
    root = Path(config["roots"]["project_root"])
    _, implementation_digest = implementation_code_identity(config, root)
    config_sha = sha256_file(CONFIG)
    output = root / config["roots"]["artifact_root"] / "comparators/ridge"
    # Preserve the stage dependency on idempotent reuse as well as on a fresh
    # run.  A downstream comparator cannot outlive a missing or drifted
    # preflight under the same formal identity.
    require_generated_gate(
        root,
        config["upstream_gates"]["preflight"],
        config_sha256=config_sha,
        implementation_code_identity_sha256=implementation_digest,
        name="preflight",
    )
    existing = reuse_or_reject_gate_output(
        output,
        config_sha256=config_sha,
        implementation_code_identity_sha256=implementation_digest,
        terminal_decisions=("PASS_V5_EXACT_FULL_PIT_RIDGE_BASELINE",),
    )
    if existing is not None:
        validate_manifest_files(
            output,
            existing.get("files"),
            required_paths=(
                "select_valid_predictions.parquet",
                "february_predictions.parquet",
                "march_predictions.parquet",
            ),
        )
        print(json.dumps(existing, ensure_ascii=False, indent=2))
        return
    preparation_path, _ = upstream_gate(
        root,
        config["immutable_data_inputs"]["preparation_manifest"],
        expected_decision="PASS_V5_FRESH_TRAIN_ONLY_SCALERS",
        name="preparation",
    )
    scalers_path = root / config["immutable_data_inputs"]["train_scalers"]["path"]
    scalers = json.loads(scalers_path.read_text(encoding="utf-8"))
    periods = segment_bounds(config)
    raw = {
        name: V5RawDataset(
            config_path=CONFIG,
            start=start,
            end=end,
            cache_capacity=RIDGE_SYMBOL_MAJOR_CACHE_CAPACITY,
        )
        for name, (start, end) in periods.items()
    }
    train = raw["train"]
    vocabulary = int(train.provider.catalog["coverage"]["industry_vocabulary"])
    spec = config["baselines"]["ridge"]
    fit = fit_streaming_ridge(
        train,
        scalers,
        industry_vocab_size=vocabulary,
        alphas=spec["alpha_grid_mean_objective"],
        chunk_rows=int(spec["streaming_chunk_rows"]),
    )
    scores: dict[str, np.ndarray] = {}
    momentum: dict[str, np.ndarray] = {}
    for name, dataset in raw.items():
        try:
            scores[name], momentum[name] = predict_ridge_and_diagnostics(
                dataset,
                scalers,
                fit,
                industry_vocab_size=vocabulary,
                chunk_rows=int(spec["streaming_chunk_rows"]),
            )
        finally:
            # Each period is a separate V5RawDataset.  Release even the bounded
            # one-symbol cache at the phase boundary; output vectors own bytes.
            close_v5_array_cache(dataset)
    bootstrap = bootstrap_spec_from_mapping(config["evaluation"]["bootstrap"])
    selector = config["training"]["selection"]
    alpha_rows: list[dict[str, Any]] = []
    for index, alpha in enumerate(fit.alphas):
        frame = baseline_prediction_frame(
            raw["select_valid"],
            scores["select_valid"][:, index],
            score_name="streaming_Ridge",
        )
        cross, _, _ = cross_sectional_metrics(frame, bootstrap=bootstrap)
        alpha_rows.append(
            {
                "global_step": index + 1,
                "supervised_update_step": index + 1,
                "alpha": alpha,
                "valid_daily_rank_ic": cross["daily_rank_ic"],
                "valid_top10_minus_middle": cross["top10_minus_middle"],
                "valid_top20_minus_middle": cross["top20_minus_middle"],
                "selectable": True,
            }
        )
    selected, selection_key, fallback_due_no_positive_rank_ic = select_ridge_alpha(
        alpha_rows,
        selector,
        spec["no_positive_rank_ic_fallback"],
    )
    selected_index = fit.alphas.index(float(selected["alpha"]))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(alpha_rows).to_csv(output / "january_alpha_selection.csv", index=False)
    results: dict[str, Any] = {}
    diagnostic_results: dict[str, Any] = {}
    train_observed_target = train.references.loc[
        train.target_observed, "target_pool_relative"
    ].to_numpy(dtype=np.float64)
    constants = {
        "zero": 0.0,
        "train_mean": float(train_observed_target.mean()),
        "train_median": float(np.median(train_observed_target)),
    }
    for number, name in enumerate(("select_valid", "february", "march")):
        dataset = raw[name]
        frame = baseline_prediction_frame(
            dataset,
            scores[name][:, selected_index],
            score_name="streaming_Ridge",
        )
        cross, signal, daily = cross_sectional_metrics(
            frame,
            bootstrap=type(bootstrap)(
                **{**bootstrap.__dict__, "seed": bootstrap.seed + number}
            ),
        )
        results[name] = {
            "global": cross,
            "population_rows": len(frame),
            "observed_rows": int(frame["price_outcome_observed"].sum()),
        }
        atomic_parquet(output / f"{name}_predictions.parquet", frame)
        signal.to_csv(output / f"{name}_signal_metrics.csv", index=False)
        daily.to_csv(output / f"{name}_daily_metrics.csv", index=False)
        diagnostics: dict[str, Any] = {}
        for diagnostic_name, constant in constants.items():
            diagnostic = baseline_prediction_frame(
                dataset,
                np.full(len(dataset), constant),
                score_name=diagnostic_name,
            )
            diagnostics[diagnostic_name] = diagnostic_metrics(diagnostic, bootstrap)
        for diagnostic_name, score in {
            "stock_ret_5_momentum": momentum[name],
            "stock_ret_5_reversal": -momentum[name],
        }.items():
            diagnostic = baseline_prediction_frame(
                dataset, score, score_name=diagnostic_name
            )
            diagnostics[diagnostic_name] = diagnostic_metrics(diagnostic, bootstrap)
        diagnostic_results[name] = diagnostics
    atomic_json(output / "diagnostic_baselines.json", diagnostic_results)
    files = []
    for path in sorted(output.iterdir()):
        if path.name == "manifest.json" or not path.is_file():
            continue
        files.append(
            {
                "path": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "schema_version": "cross_sectional_alpha_v5_baseline_manifest_v1",
        "experiment_id": config["experiment_id"],
        "decision": "PASS_V5_EXACT_FULL_PIT_RIDGE_BASELINE",
        "config_sha256": config_sha,
        "implementation_code_identity_sha256": implementation_digest,
        "preparation_manifest_sha256": sha256_file(preparation_path),
        "train_scalers_sha256": sha256_file(scalers_path),
        "fit_population": "Train observed price targets only",
        "prediction_population": "all mature signal-time PIT rows",
        "observed_train_rows": fit.observed_train_rows,
        "design_width": fit.design_width,
        "objective_identity": fit.objective_identity,
        "ridge_symbol_major_cache_capacity": RIDGE_SYMBOL_MAJOR_CACHE_CAPACITY,
        "alpha_grid": list(fit.alphas),
        "selected_alpha": float(selected["alpha"]),
        "selection_key": list(selection_key),
        "selection_mode": (
            "baseline_only_top20_top10_smaller_alpha_fallback"
            if fallback_due_no_positive_rank_ic
            else "strict_candidate_selector"
        ),
        "fallback_due_no_positive_rank_ic": fallback_due_no_positive_rank_ic,
        "baseline_performance_is_not_an_upstream_gate": True,
        "selection_period": "select_valid_January_only",
        "results": results,
        "diagnostic_baselines": [
            "zero",
            "train_mean",
            "train_median",
            "stock_ret_5_momentum",
            "stock_ret_5_reversal",
        ],
        "files": files,
        "gate_eligible": True,
        "population_policy": "exact",
        "april_or_later_read": False,
        "model_training_executed": False,
        "refit_strategy_backtest_trading_remote_push_executed": False,
    }
    atomic_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
