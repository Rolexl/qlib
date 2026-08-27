from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.evaluation import (
    BootstrapSpec,
    evaluate_comparator,
    evaluate_gate,
    evaluate_prediction_frame,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.sampler import (
    FullSignalDistributedBatchSampler,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.verifier import (
    REQUIRED_IMPLEMENTATION_PATHS,
    V5VerificationError,
    _assert_authoritative_materialized_reference,
    _assert_baseline_file_identity,
    _assert_best_select_binding,
    _assert_checkpoint,
    _assert_curve_dual_clocks,
    _assert_fresh_resume_probe,
    _assert_population_reference,
    _assert_runtime_profile_gate,
    _assert_sanity_gate,
    _expected_formal_training_data_identity,
    _sanity_daily_metrics,
    parquet_date_bounds_without_data_read,
    verify_run,
)
from qlib.contrib.model.cross_sectional_alpha_v5 import make_exact_resume_checkpoint


def test_formal_verifier_pins_complete_transitive_implementation_closure() -> None:
    assert len(REQUIRED_IMPLEMENTATION_PATHS) == 18
    assert REQUIRED_IMPLEMENTATION_PATHS["materialization_implementation"].endswith(
        "/materialization.py"
    )
    assert REQUIRED_IMPLEMENTATION_PATHS["population_implementation"].endswith(
        "/population.py"
    )
    assert REQUIRED_IMPLEMENTATION_PATHS["backbone"].endswith(
        "/cross_sectional_alpha_v5_backbone.py"
    )
    assert REQUIRED_IMPLEMENTATION_PATHS["fresh_resume_runner"].endswith(
        "/fresh_resume_probe.py"
    )


def test_parquet_date_boundary_comes_from_metadata(tmp_path: Path) -> None:
    path = tmp_path / "predictions.parquet"
    pd.DataFrame(
        {
            "date": ["2026-01-05", "2026-01-06"],
            "calendar_index": [1, 2],
        }
    ).to_parquet(path, index=False)
    assert parquet_date_bounds_without_data_read(path) == (
        "2026-01-05",
        "2026-01-06",
    )


def test_population_reference_allows_a_fully_mature_segment(tmp_path: Path) -> None:
    reference_path = tmp_path / "population.parquet"
    reference = pd.DataFrame(
        {
            "signal_offset": [10, 10, 11, 11],
            "symbol_position": [1, 2, 1, 2],
            "period": ["february"] * 4,
            "period_mature": [True] * 4,
        }
    )
    reference.to_parquet(reference_path, index=False)
    candidate = reference.loc[:, ["signal_offset", "symbol_position"]].rename(
        columns={"signal_offset": "calendar_index"}
    )
    audit = _assert_population_reference(
        candidate,
        reference_path,
        filters=[
            ("period", "==", "february"),
            ("period_mature", "==", True),
        ],
        identity_mapping={
            "calendar_index": "signal_offset",
            "symbol_position": "symbol_position",
        },
        signal_reference_column="signal_offset",
    )
    assert audit["maturity_purge"] == {
        "audited": True,
        "dropped_rows": 0,
        "dropped_signal_cells": 0,
        "all_signal_cells_maturity_uniform": True,
        "drop_reason": "complete_period_nonmature_signal_cells_only",
    }


def test_formal_training_identity_uses_consensus_train_slice_hashes(
    tmp_path: Path,
) -> None:
    train_reference = "1" * 64
    train_outcome = "2" * 64
    preflight_path = tmp_path / "preflight/manifest.json"
    preparation_path = tmp_path / "preparation/manifest.json"
    preflight_path.parent.mkdir()
    preparation_path.parent.mkdir()
    train_identity = {
        "train_reference_sha256": train_reference,
        "train_outcome_sha256": train_outcome,
    }
    preflight_path.write_text(
        json.dumps({**train_identity, "sampler_population_sha256": "3" * 64}),
        encoding="utf-8",
    )
    preparation_path.write_text(json.dumps(train_identity), encoding="utf-8")
    config = {
        "immutable_data_inputs": {
            "materialization_config": {"sha256": "4" * 64},
            "materialization_manifest": {"sha256": "5" * 64},
            "preparation_manifest": {
                "path": "preparation/manifest.json",
                "sha256": "6" * 64,
            },
            "train_scalers": {"sha256": "7" * 64},
        },
        "upstream_gates": {
            "preflight": {"path": "preflight/manifest.json"},
        },
    }
    context = {
        "calendar": range(123),
        "scalers": train_identity,
        "materialization_manifest": {
            "reference_sha256": "8" * 64,
            "outcome_sha256": "9" * 64,
        },
    }
    observed = _expected_formal_training_data_identity(config, tmp_path, context)
    assert observed["train_reference_sha256"] == train_reference
    assert observed["train_outcome_sha256"] == train_outcome
    assert observed["calendar_size"] == 123
    assert observed["train_reference_sha256"] != context["materialization_manifest"][
        "reference_sha256"
    ]

    context["scalers"] = {**train_identity, "train_outcome_sha256": "a" * 64}
    with pytest.raises(V5VerificationError, match="Train-slice identity"):
        _expected_formal_training_data_identity(config, tmp_path, context)


def _integration_frame() -> pd.DataFrame:
    rows = []
    for signal, date in ((1, "2026-01-05"), (2, "2026-01-06")):
        for offset in range(10):
            target = float(offset - 5)
            rows.append(
                {
                    "calendar_index": signal,
                    "symbol_position": offset,
                    "date": date,
                    "industry_id": 1 if offset < 5 else 2,
                    "prediction": target,
                    "residual_prediction": target,
                    "target": target,
                    "residual_target": target,
                    "raw_target": target,
                    "signal_population_member": True,
                    "price_outcome_observed": True,
                    "execution_state": "NORMAL",
                }
            )
    return pd.DataFrame(rows)


def _authoritative_fixture(
    tmp_path: Path,
) -> tuple[pd.DataFrame, Path, pd.DatetimeIndex]:
    calendar = pd.DatetimeIndex(
        pd.to_datetime(
            [
                "2026-01-05 09:30",
                "2026-01-05 09:31",
                "2026-01-06 14:58",
            ]
        )
    )
    reference = pd.DataFrame(
        {
            "signal_offset": [1, 1, 2, 2],
            "symbol_position": [10, 11, 10, 11],
            "industry_id": [3, 4, 3, 4],
            "target_pool_relative": [0.1, -0.1, np.nan, np.nan],
            "target_industry_component": [0.02, -0.02, np.nan, np.nan],
            "target_stock_residual": [0.08, -0.08, np.nan, np.nan],
            "price_return": [1.1, 0.9, np.nan, np.nan],
            "raw_price_outcome_observed": [True, True, False, False],
            "target_observed": [True, True, False, False],
            "execution_state": [
                "NORMAL",
                "NORMAL",
                "ENTRY_MISSING_OR_INVALID",
                "CORPORATE_ACTION_CROSSING",
            ],
            "minute_slot": [1, 1, 236, 236],
        }
    )
    reference_path = tmp_path / "references.parquet"
    reference.to_parquet(reference_path, index=False)
    candidate = pd.DataFrame(
        {
            "calendar_index": reference["signal_offset"],
            "symbol_position": reference["symbol_position"],
            "date": ["2026-01-05", "2026-01-05", "2026-01-06", "2026-01-06"],
            "industry_id": reference["industry_id"],
            "target": reference["target_pool_relative"],
            "industry_target": reference["target_industry_component"],
            "residual_target": reference["target_stock_residual"],
            "raw_target": reference["price_return"],
            "raw_price_outcome_observed": reference["raw_price_outcome_observed"],
            "target_observed": reference["target_observed"],
            "signal_population_member": True,
            "price_outcome_observed": reference["target_observed"],
            "execution_state": reference["execution_state"],
            "minute_slot": reference["minute_slot"],
        }
    )
    return candidate, reference_path, calendar


def test_authoritative_materialized_reference_rejects_outcome_field_drift(
    tmp_path: Path,
) -> None:
    candidate, reference_path, calendar = _authoritative_fixture(tmp_path)
    audit = _assert_authoritative_materialized_reference(
        candidate,
        reference_path,
        calendar=calendar,
        start="2026-01-05",
        end="2026-01-07",
        expected_zero_supervision_signals=1,
        expected_zero_minute_slot=236,
    )
    assert audit["rows"] == 4
    assert audit["zero_supervision_signals"] == 1
    assert audit["zero_supervision_execution_state_row_counts"] == {
        "ENTRY_MISSING_OR_INVALID": 1,
        "CORPORATE_ACTION_CROSSING": 1,
    }

    mutations = {
        "target": 9.0,
        "raw_price_outcome_observed": False,
        "target_observed": False,
        "price_outcome_observed": False,
        "execution_state": "ENTRY_LIMIT_LOCKED",
        "industry_id": 99,
        "date": "2026-01-04",
    }
    for column, value in mutations.items():
        changed = candidate.copy()
        changed.loc[0, column] = value
        with pytest.raises(V5VerificationError, match="materialized reference"):
            _assert_authoritative_materialized_reference(
                changed,
                reference_path,
                calendar=calendar,
                start="2026-01-05",
                end="2026-01-07",
                expected_zero_supervision_signals=1,
                expected_zero_minute_slot=236,
            )


def test_curve_dual_clock_uses_supervised_steps_and_consumed_cursor() -> None:
    curve = [
        {
            "global_step": 2,
            "supervised_update_step": 2,
            "consumed_signal_count": 2,
            "zero_supervision_signals_consumed": 0,
            "selectable": False,
            "selected_best": False,
        },
        {
            "global_step": 4,
            "supervised_update_step": 4,
            "consumed_signal_count": 5,
            "zero_supervision_signals_consumed": 1,
            "selectable": False,
            "selected_best": False,
        },
        {
            "global_step": 5,
            "supervised_update_step": 5,
            "consumed_signal_count": 6,
            "zero_supervision_signals_consumed": 1,
            "selectable": False,
            "selected_best": False,
        },
    ]
    contract = {"total_supervised_update_steps": 5}
    config = {
        "training": {
            "validation_interval_logical_signal_steps": 2,
            "selection": {},
        }
    }
    assert _assert_curve_dual_clocks(curve, contract=contract, config=config) == curve

    changed = [dict(row) for row in curve]
    changed[1]["zero_supervision_signals_consumed"] = 0
    with pytest.raises(V5VerificationError, match="dual-clock"):
        _assert_curve_dual_clocks(changed, contract=contract, config=config)


def test_curve_selected_best_is_exactly_the_independent_selector() -> None:
    curve = [
        {
            "global_step": step,
            "supervised_update_step": step,
            "consumed_signal_count": step,
            "zero_supervision_signals_consumed": 0,
            "selectable": True,
            "selected_best": step == 4,
            "valid_daily_rank_ic": 0.1,
            "valid_top20_minus_middle": float(step),
            "valid_top10_minus_middle": float(step),
        }
        for step in (2, 4)
    ]
    config = {
        "training": {
            "validation_interval_logical_signal_steps": 2,
            "selection": {
                "primary_field": "valid_top20_minus_middle",
                "rank_ic_constraint_field": "valid_daily_rank_ic",
                "minimum_rank_ic": 0.0,
                "constraint_operator": "gt",
                "top10_tiebreak_field": "valid_top10_minus_middle",
                "step_field": "supervised_update_step",
            },
        }
    }
    assert (
        _assert_curve_dual_clocks(
            curve, contract={"total_supervised_update_steps": 4}, config=config
        )
        == curve
    )
    changed = [dict(row) for row in curve]
    changed[0]["selected_best"] = True
    with pytest.raises(V5VerificationError, match="selected-best"):
        _assert_curve_dual_clocks(
            changed, contract={"total_supervised_update_steps": 4}, config=config
        )
    changed = [dict(row) for row in curve]
    changed[1]["selected_best"] = 1
    with pytest.raises(V5VerificationError, match="dual-clock"):
        _assert_curve_dual_clocks(
            changed, contract={"total_supervised_update_steps": 4}, config=config
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _supporting_files(directory: Path) -> list[dict[str, object]]:
    return [
        {
            "path": path.relative_to(directory).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    ]


def _ridge_identity_fixture(
    root: Path,
) -> tuple[dict, Path, dict[str, dict[str, str]]]:
    alphas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    ridge_dir = root / "artifacts/ridge"
    ridge_dir.mkdir(parents=True)
    selected_top20 = 0.0008637576546669473
    selected_top10 = 0.0015093690068239305
    pd.DataFrame(
        {
            "global_step": list(range(1, 8)),
            "supervised_update_step": list(range(1, 8)),
            "alpha": alphas,
            "valid_top20_minus_middle": [
                selected_top20,
                0.0007,
                0.0006,
                0.0005,
                0.0004,
                0.0003,
                0.0002,
            ],
            "valid_daily_rank_ic": [0.01] * 7,
            "valid_top10_minus_middle": [
                selected_top10,
                0.0014,
                0.0013,
                0.0012,
                0.0011,
                0.0010,
                0.0009,
            ],
        }
    ).to_csv(ridge_dir / "january_alpha_selection.csv", index=False)
    (ridge_dir / "diagnostic_baselines.json").write_text("{}\n", encoding="utf-8")
    for segment in ("select_valid", "february", "march"):
        for suffix in (
            "predictions.parquet",
            "signal_metrics.csv",
            "daily_metrics.csv",
        ):
            (ridge_dir / f"{segment}_{suffix}").write_bytes(b"identity-fixture\n")

    prediction_files = {
        segment: f"artifacts/ridge/{segment}_predictions.parquet"
        for segment in ("select_valid", "february", "march")
    }
    config = {
        "baselines": {
            "ridge": {
                "alpha_grid_mean_objective": alphas,
                "no_positive_rank_ic_fallback": {
                    "enabled": True,
                    "primary_field": "valid_top20_minus_middle",
                    "top10_tiebreak_field": "valid_top10_minus_middle",
                    "final_tiebreak": "smaller_alpha",
                    "role": "baseline_identity_only_not_candidate_or_upstream_performance_gate",
                },
            }
        },
        "training": {
            "selection": {
                "primary_field": "valid_top20_minus_middle",
                "rank_ic_constraint_field": "valid_daily_rank_ic",
                "minimum_rank_ic": 0.0,
                "constraint_operator": "gt",
                "top10_tiebreak_field": "valid_top10_minus_middle",
                "step_field": "supervised_update_step",
            }
        },
        "evaluation": {
            "comparators": {
                "same_population_Ridge": {
                    "population_policy": "exact",
                    "gate_eligible": True,
                    "prediction_files": prediction_files,
                }
            }
        },
    }
    config_path = (
        root / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"
    )
    config_path.parent.mkdir(parents=True)
    config_path.write_text(json.dumps(config), encoding="utf-8")
    manifest = {
        "schema_version": "cross_sectional_alpha_v5_baseline_manifest_v1",
        "experiment_id": "cross_sectional_alpha_v5_infra_clean_120m",
        "decision": "PASS_V5_EXACT_FULL_PIT_RIDGE_BASELINE",
        "config_sha256": _sha256(config_path),
        "preparation_manifest_sha256": "preparation-sha",
        "train_scalers_sha256": "scalers-sha",
        "gate_eligible": True,
        "population_policy": "exact",
        "april_or_later_read": False,
        "selected_alpha": alphas[0],
        "selection_key": [selected_top20, selected_top10, -1.0],
        "fallback_due_no_positive_rank_ic": False,
        "selection_mode": "strict_candidate_selector",
        "baseline_performance_is_not_an_upstream_gate": True,
        "selection_period": "select_valid_January_only",
        "files": _supporting_files(ridge_dir),
    }
    manifest_path = ridge_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    immutable = {
        "preparation_manifest": {"sha256": "preparation-sha"},
        "train_scalers": {"sha256": "scalers-sha"},
    }
    return config, manifest_path, immutable


def test_ridge_identity_preserves_csv_float_round_trip(tmp_path: Path) -> None:
    config, manifest_path, immutable = _ridge_identity_fixture(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = _assert_baseline_file_identity(
        config,
        tmp_path,
        manifest_path,
        manifest,
        immutable=immutable,
    )
    assert audit["selection_key"] == manifest["selection_key"]


def test_ridge_identity_rejects_real_selection_key_drift(tmp_path: Path) -> None:
    config, manifest_path, immutable = _ridge_identity_fixture(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["selection_key"][0] += 1e-12
    with pytest.raises(V5VerificationError, match="selected alpha"):
        _assert_baseline_file_identity(
            config,
            tmp_path,
            manifest_path,
            manifest,
            immutable=immutable,
        )


def _canonical_digest(value: object) -> str:
    payload = (
        json.dumps(
            value,
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _fresh_resume_fixture(root: Path, config: dict) -> tuple[Path, dict]:
    output = root / "fresh_resume"
    ranks = output / "ranks"
    ranks.mkdir(parents=True)
    config_path = (
        root / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"
    )
    config_path.parent.mkdir(parents=True)
    config_path.write_text(json.dumps(config), encoding="utf-8")
    config_sha = _sha256(config_path)
    implementation = config["implementation_code_sha256"]
    implementation_digest = _canonical_digest(implementation)
    runner_sha = implementation["fresh_resume_runner"]["sha256"]
    preflight_path = root / config["upstream_gates"]["preflight"]["path"]
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    preflight["config_sha256"] = config_sha
    preflight["implementation_code_sha256"] = implementation
    preflight["implementation_code_identity_sha256"] = implementation_digest
    preflight_path.write_text(json.dumps(preflight), encoding="utf-8")
    immutable = config["immutable_data_inputs"]
    preparation = json.loads(
        (root / immutable["preparation_manifest"]["path"]).read_text(encoding="utf-8")
    )
    deterministic = {
        "cublas_workspace_config": ":4096:8",
        "torch_deterministic_algorithms": True,
        "torch_deterministic_warn_only": False,
        "cudnn_benchmark": False,
        "bitwise_exact_resume": True,
    }
    data_identity = {
        "materialization_config_sha256": immutable["materialization_config"]["sha256"],
        "materialization_manifest_sha256": immutable["materialization_manifest"][
            "sha256"
        ],
        "preparation_manifest_sha256": immutable["preparation_manifest"]["sha256"],
        "train_scalers_sha256": immutable["train_scalers"]["sha256"],
        "train_reference_sha256": preparation["train_reference_sha256"],
        "train_outcome_sha256": preparation["train_outcome_sha256"],
        "sampler_population_sha256": preflight["sampler_population_sha256"],
        "calendar_size": 1000,
    }
    reducer_priming_contract = config["training"]["distributed_execution"][
        "fresh_resume_reducer_priming"
    ]
    replay_reducer_priming = {
        "applied": True,
        "forward_backward_passes": 2,
        "synthetic_rows_per_rank": 1,
        "precision": "BF16",
        "optimizer_steps": 0,
        "before_has_rebuilt_buckets": False,
        "after_has_rebuilt_buckets": True,
        "model_state_unchanged": True,
        "optimizer_state_empty": True,
        "all_gradients_none": True,
        "scheduler_steps": 0,
        "sampler_advances": 0,
        "consumed_signal_clock_advances": 0,
        "supervised_update_clock_advances": 0,
        "restore_required_after_priming": True,
        "checkpoint_and_rank_rng_restored_after_priming": True,
        "post_restore_full_checkpoint_tree_exact": True,
    }
    boundary_clocks = {
        "consumed_signal_count": 3,
        "supervised_update_step": 2,
        "zero_supervision_signals": 1,
    }
    after_clocks = {
        "consumed_signal_count": 5,
        "supervised_update_step": 3,
        "zero_supervision_signals": 2,
    }
    batch_fields = {"values": "1" * 64, "target": "2" * 64}
    batch = {
        "field_sha256": batch_fields,
        "field_count": len(batch_fields),
        "all_fields_sha256": _canonical_digest(batch_fields),
    }
    zero_after_clocks = {
        "consumed_signal_count": 4,
        "supervised_update_step": 2,
        "zero_supervision_signals": 2,
    }
    steps = [
        {
            "signal_id": 101,
            "supervised": False,
            "batch": batch,
            "global_observed_rows": 0,
            "loss": None,
            "loss_hex": None,
            "gradient_norm_hex": None,
            "gradient_tree_sha256": None,
            "clocks_before": boundary_clocks,
            "clocks_after": zero_after_clocks,
        },
        {
            "signal_id": 102,
            "supervised": True,
            "batch": batch,
            "global_observed_rows": 17,
            "loss": 1.0,
            "loss_hex": "0x1.0000000000000p+0",
            "gradient_norm_hex": "0x1.0000000000000p-1",
            "gradient_tree_sha256": "3" * 64,
            "clocks_before": zero_after_clocks,
            "clocks_after": after_clocks,
        },
    ]

    def checkpoint(step: int, consumed: int) -> dict:
        learning_rate = 0.001
        return {
            "schema_version": "cross_sectional_alpha_v5_exact_resume_v1",
            "experiment_id": "cross_sectional_alpha_v5_infra_clean_120m",
            "config_sha256": config_sha,
            "implementation_code_identity_sha256": implementation_digest,
            "data_identity": data_identity,
            "world_size": 8,
            "global_step": step,
            "supervised_update_step": step,
            "consumed_signal_count": consumed,
            "sampler_state": {
                "schema_version": "cross_sectional_alpha_v5_full_signal_sampler_v1",
                "seed": 17,
                "world_size": 8,
                "epoch": 0,
                "next_signal_offset": consumed,
                "signal_count": 100,
                "population_sha256": "population",
            },
            "model_state": {"weight": torch.tensor([1.0])},
            "optimizer_state": {
                "state": {0: {"step": torch.tensor(float(step))}},
                "param_groups": [{"params": [0], "lr": learning_rate}],
            },
            "scheduler_state": {
                "last_epoch": step,
                "_step_count": step + 1,
                "_last_lr": [learning_rate],
            },
            "rank_rng_states": [
                {
                    "python": (3, (rank, rank + 1), None),
                    "numpy": (
                        "MT19937",
                        np.asarray([rank, rank + 1], dtype=np.uint32),
                        0,
                        0,
                        0.0,
                    ),
                    "torch_cpu": torch.tensor([rank, rank + 1], dtype=torch.uint8),
                    "torch_cuda_device": rank,
                    "torch_cuda": torch.tensor([rank + 2, rank + 3], dtype=torch.uint8),
                }
                for rank in range(8)
            ],
            "history": [],
            "best_state": {},
            "april_or_later_read": False,
        }

    torch.save(checkpoint(2, 3), output / "resume_probe.pt")
    torch.save(checkpoint(2, 3), output / "replay_restored_boundary.pt")
    torch.save(checkpoint(3, 5), output / "reference_after.pt")
    torch.save(checkpoint(3, 5), output / "replay_after.pt")

    rank_values: dict[str, list[dict]] = {"reference": [], "replay": []}
    for phase, pid_base, job_uuid in (
        ("reference", 10_000, "reference-job"),
        ("replay", 20_000, "replay-job"),
    ):
        for rank in range(8):
            value = {
                "schema_version": (
                    "cross_sectional_alpha_v5_fresh_resume_rank_evidence_v2"
                ),
                "phase": phase,
                "job_uuid": job_uuid,
                "process_identity": {
                    "rank": rank,
                    "local_rank": rank,
                    "hostname": "host",
                    "boot_id": "boot",
                    "pid": pid_base + rank,
                    "parent_pid": pid_base - 1,
                    "process_start_time_ticks": pid_base * 10 + rank,
                    "python_executable": "/usr/bin/python3",
                    "cmdline_sha256": ("a" if phase == "reference" else "b") * 64,
                    "torchelastic_run_id": f"{phase}-elastic",
                },
                "rank": rank,
                "world_size": 8,
                "workers_per_rank": 8,
                "config_sha256": config_sha,
                "implementation_code_identity_sha256": implementation_digest,
                "probe_runner_sha256": runner_sha,
                "data_identity": data_identity,
                "probe_offset": 3,
                "probe_signal_sequence": [101, 102],
                "signals_advanced_before_boundary": 3,
                "boundary_clocks": boundary_clocks,
                "steps": json.loads(json.dumps(steps)),
                "after_clocks": after_clocks,
                "reducer_priming": (
                    {"applied": False}
                    if phase == "reference"
                    else replay_reducer_priming
                ),
                "reducer_ready_before_probe": True,
                "april_or_later_read": False,
            }
            path = ranks / f"{phase}_rank_{rank}.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            rank_values[phase].append(value)

    reference = {
        "schema_version": "cross_sectional_alpha_v5_fresh_resume_reference_v2",
        "decision": "READY_FOR_V5_FRESH_PROCESS_REPLAY",
        "experiment_id": "cross_sectional_alpha_v5_infra_clean_120m",
        "job_uuid": "reference-job",
        "config_sha256": config_sha,
        "implementation_code_sha256": implementation,
        "implementation_code_identity_sha256": implementation_digest,
        "probe_runner_sha256": runner_sha,
        "deterministic_execution": deterministic,
        "data_identity": data_identity,
        "world_size": 8,
        "workers_per_rank": 8,
        "train_period": ["2025-07-01", "2026-01-05"],
        "probe_offset": 3,
        "probe_signal_sequence": [101, 102],
        "boundary_clocks": boundary_clocks,
        "after_clocks": after_clocks,
        "rank_evidence_sha256": {
            str(rank): _sha256(ranks / f"reference_rank_{rank}.json")
            for rank in range(8)
        },
        "resume_probe_sha256": _sha256(output / "resume_probe.pt"),
        "reference_after_sha256": _sha256(output / "reference_after.pt"),
        "rank_process_identities": [
            value["process_identity"] for value in rank_values["reference"]
        ],
        "reducer_priming": {"applied": False},
        "reducer_ready_before_probe": True,
        "reducer_maturity_source": "natural_supervised_backward",
        "april_or_later_read": False,
    }
    reference_path = output / "reference_evidence.json"
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    replay = {
        "schema_version": "cross_sectional_alpha_v5_fresh_resume_replay_v2",
        "decision": "PASS_V5_FRESH_PROCESS_EXACT_RESUME_PROBE",
        "experiment_id": "cross_sectional_alpha_v5_infra_clean_120m",
        "job_uuid": "replay-job",
        "reference_job_uuid": "reference-job",
        "config_sha256": config_sha,
        "implementation_code_sha256": implementation,
        "implementation_code_identity_sha256": implementation_digest,
        "probe_runner_sha256": runner_sha,
        "deterministic_execution": deterministic,
        "data_identity": data_identity,
        "world_size": 8,
        "workers_per_rank": 8,
        "train_period": ["2025-07-01", "2026-01-05"],
        "probe_offset": 3,
        "probe_signal_sequence": [101, 102],
        "boundary_clocks": boundary_clocks,
        "after_clocks": after_clocks,
        "checkpoint_tree_exact": True,
        "restored_boundary_tree_exact": True,
        "per_rank_batch_loss_clock_evidence_exact": True,
        "fresh_resume_reducer_priming_all_ranks": True,
        "fresh_resume_reducer_priming_contract": reducer_priming_contract,
        "process_identities_disjoint": True,
        "reducer_ready_before_probe": True,
        "rank_evidence_sha256": {
            str(rank): _sha256(ranks / f"replay_rank_{rank}.json") for rank in range(8)
        },
        "rank_process_identities": [
            value["process_identity"] for value in rank_values["replay"]
        ],
        "replay_after_sha256": _sha256(output / "replay_after.pt"),
        "replay_restored_boundary_sha256": _sha256(
            output / "replay_restored_boundary.pt"
        ),
        "april_or_later_read": False,
    }
    replay_path = output / "replay_evidence.json"
    replay_path.write_text(json.dumps(replay), encoding="utf-8")
    manifest = {
        "schema_version": "cross_sectional_alpha_v5_fresh_resume_manifest_v2",
        "decision": "PASS_V5_FRESH_PROCESS_EXACT_RESUME_PROBE",
        "experiment_id": "cross_sectional_alpha_v5_infra_clean_120m",
        "probe_sequence": ["zero_supervision", "supervised"],
        "two_independent_torchrun_jobs": True,
        "world_size_each_job": 8,
        "workers_per_rank": 8,
        "precision": "BF16",
        "checkpoint_tree_exact": True,
        "restored_boundary_tree_exact": True,
        "per_rank_batch_loss_clock_evidence_exact": True,
        "fresh_resume_reducer_priming_all_ranks": True,
        "fresh_resume_reducer_priming_contract": reducer_priming_contract,
        "process_identities_disjoint": True,
        "reducer_ready_before_probe": True,
        "reference_job_uuid": "reference-job",
        "replay_job_uuid": "replay-job",
        "config_sha256": config_sha,
        "implementation_code_sha256": implementation,
        "implementation_code_identity_sha256": implementation_digest,
        "probe_runner_sha256": runner_sha,
        "deterministic_execution": deterministic,
        "data_identity": data_identity,
        "train_period": ["2025-07-01", "2026-01-05"],
        "probe_offset": 3,
        "probe_signal_sequence": [101, 102],
        "boundary_clocks": boundary_clocks,
        "after_clocks": after_clocks,
        "boundary_checkpoint_sha256": _sha256(output / "resume_probe.pt"),
        "replay_restored_boundary_sha256": _sha256(
            output / "replay_restored_boundary.pt"
        ),
        "reference_after_sha256": _sha256(output / "reference_after.pt"),
        "replay_after_sha256": _sha256(output / "replay_after.pt"),
        "reference_evidence_sha256": _sha256(reference_path),
        "replay_evidence_sha256": _sha256(replay_path),
        "april_or_later_read": False,
        "bounded_resume_probe_updates_executed": True,
        "formal_candidate_training_executed": False,
        "refit_strategy_backtest_trading_remote_push_executed": False,
    }
    manifest["files"] = _supporting_files(output)
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, manifest


def _runtime_gate_fixture(tmp_path: Path) -> tuple[dict, Path, dict]:
    runtime = tmp_path / "runtime"
    preflight = tmp_path / "preflight"
    runtime.mkdir()
    preflight.mkdir()
    preflight_manifest = {
        "decision": "PASS_V5_FORMAL_PREFLIGHT",
        "train_logical_signals": 100,
        "zero_supervision_signals": 4,
        "train_reference_sha256": "train-reference",
        "train_outcome_sha256": "train-outcome",
        "sampler_population_sha256": "population",
    }
    (preflight / "manifest.json").write_text(
        json.dumps(preflight_manifest), encoding="utf-8"
    )
    materialization = {"period_rows": {"january": 200}}
    materialization_path = tmp_path / "materialization_manifest.json"
    materialization_path.write_text(json.dumps(materialization), encoding="utf-8")
    materialization_config_path = tmp_path / "materialization_config.json"
    materialization_config_path.write_text("{}", encoding="utf-8")
    preparation_path = tmp_path / "preparation_manifest.json"
    preparation_path.write_text(
        json.dumps(
            {
                "train_reference_sha256": "train-reference",
                "train_outcome_sha256": "train-outcome",
            }
        ),
        encoding="utf-8",
    )
    scalers_path = tmp_path / "train_scalers.json"
    scalers_path.write_text("{}", encoding="utf-8")
    checkpoint = {
        "schema_version": "cross_sectional_alpha_v5_exact_resume_v1",
        "experiment_id": "cross_sectional_alpha_v5_infra_clean_120m",
        "config_sha256": "config",
        "implementation_code_identity_sha256": "code",
        "world_size": 8,
        "global_step": 7,
        "supervised_update_step": 7,
        "consumed_signal_count": 8,
        "data_identity": {
            "train_reference_sha256": "train-reference",
            "train_outcome_sha256": "train-outcome",
            "sampler_population_sha256": "population",
            "materialization_manifest_sha256": _sha256(materialization_path),
        },
        "sampler_state": {
            "schema_version": "cross_sectional_alpha_v5_full_signal_sampler_v1",
            "seed": 17,
            "world_size": 8,
            "epoch": 0,
            "next_signal_offset": 8,
            "signal_count": 100,
            "population_sha256": "population",
        },
        "rank_rng_states": [
            {
                "python": None,
                "numpy": None,
                "torch_cpu": None,
                "torch_cuda_device": None,
                "torch_cuda": None,
            }
            for _ in range(8)
        ],
        "model_state": {"weight": torch.ones(1)},
        "optimizer_state": {"state": {1: {}}},
        "scheduler_state": {"last_epoch": 7},
        "history": [],
        "april_or_later_read": False,
    }
    checkpoint_path = runtime / "resume_probe.pt"
    torch.save(checkpoint, checkpoint_path)
    workers = 8
    resources = []
    page_size = 4096
    events = {"low": 0, "high": 0, "max": 0, "oom": 0, "oom_kill": 0}
    for rank in range(8):
        rank_pid = 10_000 + rank * 100
        worker_pids = [rank_pid + value for value in range(1, workers * 2 + 1)]
        processes = [
            {
                "pid": pid,
                "rss_bytes": 80 * page_size + offset,
                "pss_bytes": 40 * page_size + offset,
                "uss_bytes": 20 * page_size + offset,
                "pss_anon_bytes": 20 * page_size + offset,
                "pss_file_bytes": 20 * page_size,
                "pss_shmem_bytes": 0,
                "private_hugetlb_bytes": 0,
                "status_vm_rss_bytes": 80 * page_size + offset,
                "virtual_bytes": 1_000_000 + offset,
                "threads": 2,
                "fd_count": 20 + offset,
                "vma_count": 100 + offset,
                "cgroup_v2_path": "/test.slice",
            }
            for offset, pid in enumerate([rank_pid, *worker_pids])
        ]
        resources.append(
            {
                "rank": rank,
                "rank_pid": rank_pid,
                "direct_worker_pids": worker_pids,
                "direct_worker_processes": workers * 2,
                "processes": processes,
                "tree_rss_bytes": sum(row["rss_bytes"] for row in processes),
                "tree_pss_bytes": sum(row["pss_bytes"] for row in processes),
                "tree_uss_bytes": sum(row["uss_bytes"] for row in processes),
                "tree_pss_anon_bytes": sum(row["pss_anon_bytes"] for row in processes),
                "tree_pss_file_bytes": sum(row["pss_file_bytes"] for row in processes),
                "tree_pss_shmem_bytes": sum(
                    row["pss_shmem_bytes"] for row in processes
                ),
                "maximum_process_vma_count": max(row["vma_count"] for row in processes),
                "maximum_process_fd_count": max(row["fd_count"] for row in processes),
                "host_mem_total_bytes": 200_000_000,
                "host_mem_available_bytes": 100_000_000,
                "cgroup_v2": {
                    "version": 2,
                    "leaf_path": "/test.slice",
                    "levels": [
                        {
                            "path": "/test.slice",
                            "memory_current_bytes": 10_000_000,
                            "memory_max_bytes": None,
                            "memory_high_bytes": None,
                            "memory_swap_current_bytes": 0,
                            "memory_swap_max_bytes": None,
                            "events_local_before": events,
                            "events_local_after": events,
                            "events_local_delta": events,
                        }
                    ],
                    "effective_headroom_bytes": 100_000_000,
                    "effective_headroom_source": "host_mem_available",
                    "maximum_swap_current_bytes": 0,
                    "events_local_deltas_zero": True,
                },
            }
        )
    config = {
        "experiment_id": "cross_sectional_alpha_v5_infra_clean_120m",
        "time_protocol": {"train": ["2025-07-01", "2026-01-05"]},
        "authority": {
            "preflight": True,
            "same_population_baselines": True,
            "sanity": True,
            "runtime_profile": True,
            "fresh_resume_probe": True,
            "single_120m_training": True,
            "february_march_frozen_transfer": True,
            "multi_horizon": False,
            "april_or_later_read": False,
            "refit_strategy_backtest_trading_remote_push": False,
        },
        "implementation_code_sha256": {
            "fresh_resume_runner": {
                "path": (
                    "examples/cross_sectional_alpha_v5_infra_clean_120m/"
                    "fresh_resume_probe.py"
                ),
                "sha256": "fresh-runner-sha",
            }
        },
        "training": {
            "world_size": 8,
            "workers_per_rank": workers,
            "seed": 17,
            "precision": "BF16",
            "provider_symbol_cache_capacity": 10,
            "epochs": 1,
            "validation_interval_logical_signal_steps": 25,
            "cublas_workspace_config": ":4096:8",
            "torch_deterministic_algorithms": True,
            "torch_deterministic_warn_only": False,
            "cudnn_benchmark": False,
            "bitwise_exact_resume": True,
            "distributed_execution": {
                "ddp": {
                    "broadcast_buffers": True,
                    "find_unused_parameters": False,
                    "gradient_as_bucket_view": False,
                    "static_graph": False,
                    "bucket_cap_mb": 25,
                    "init_sync": True,
                },
                "fresh_resume_reducer_priming": {
                    "enabled": True,
                    "applicable_only_to": [
                        "fresh_probe_replay",
                        "formal_training_resume",
                    ],
                    "forbidden_for": [
                        "fresh_probe_reference",
                        "formal_training_fresh_start",
                        "runtime_profile_same_process_rewind",
                    ],
                    "forward_backward_passes": 2,
                    "synthetic_rows_per_rank": 1,
                    "lookback": 480,
                    "dynamic_channels": 12,
                    "slow_channels": 5,
                    "precision": "BF16",
                    "train_mode": True,
                    "synthetic_input_identity": (
                        "zero_values_available_true_missing_false_padding_false_"
                        "indices_zero_industry_zero"
                    ),
                    "synthetic_backward_objective": (
                        "sum_all_two_head_outputs_fp32"
                    ),
                    "optimizer_steps": 0,
                    "scheduler_steps": 0,
                    "sampler_advances": 0,
                    "consumed_signal_clock_advances": 0,
                    "supervised_update_clock_advances": 0,
                    "clear_grad_set_to_none": True,
                    "restore_checkpoint_and_rank_rng_after_priming": True,
                    "post_restore_full_checkpoint_tree_exact": True,
                    "require_rebuilt_buckets": True,
                    "require_model_state_unchanged": True,
                    "require_optimizer_state_empty": True,
                    "require_all_gradients_none": True,
                },
                "optimizer": {
                    "name": "AdamW",
                    "foreach": False,
                    "fused": False,
                },
                "gradient_clip_foreach": False,
                "resumable_checkpoint_requires_mature_reducer": True,
            },
        },
        "runtime_profile": {
            "required_world_size": 8,
            "required_precision": "BF16",
            "minimum_workers_per_rank": 2,
            "warmup_logical_signals": 32,
            "measured_logical_signals": 4,
            "minimum_train_batches_per_worker_before_measurement": 4,
            "profile_one_full_fixed_january_validation": True,
            "require_train_and_validation_worker_pools_alive": True,
            "maximum_process_vma_fraction": 0.85,
            "maximum_process_fd_fraction": 0.8,
            "minimum_host_available_bytes": 1_000_000,
            "minimum_host_available_to_profiled_tree_pss_ratio": 2.0,
            "exact_resume_probe_next_signals": 2,
            "exact_resume_probe_sequence": ["zero_supervision", "supervised"],
            "fresh_process_resume_probe": {
                "path": "fresh_resume/manifest.json",
                "decision": "PASS_V5_FRESH_PROCESS_EXACT_RESUME_PROBE",
            },
        },
        "population": {
            "zero_supervision_signal_contract": {"train": 4, "select_valid": 2}
        },
        "upstream_gates": {
            "preflight": {
                "path": "preflight/manifest.json",
                "decision": "PASS_V5_FORMAL_PREFLIGHT",
            }
        },
        "immutable_data_inputs": {
            "materialization_config": {
                "path": "materialization_config.json",
                "sha256": _sha256(materialization_config_path),
            },
            "materialization_manifest": {
                "path": "materialization_manifest.json",
                "sha256": _sha256(materialization_path),
            },
            "preparation_manifest": {
                "path": "preparation_manifest.json",
                "sha256": _sha256(preparation_path),
            },
            "train_scalers": {
                "path": "train_scalers.json",
                "sha256": _sha256(scalers_path),
            },
        },
    }
    fresh_manifest_path, _ = _fresh_resume_fixture(tmp_path, config)
    validation_loss = {
        "total": 1.0,
        "final_huber": 0.1,
        "industry_huber": 0.1,
        "residual_huber": 0.1,
        "pairwise": 0.5,
        "logical_signals": 8,
        "population_logical_signals": 10,
        "supervised_logical_signals": 8,
        "zero_supervision_logical_signals": 2,
        "population_rows": 200,
        "observed_rows": 180,
    }
    selection = {
        "daily_rank_ic": 0.01,
        "daily_rank_ic_block_lower_95": -0.01,
        "top10_minus_middle": 0.001,
        "top20_minus_middle": 0.001,
        "top10_coverage": 0.9,
        "top20_coverage": 0.9,
    }
    manifest = {
        "schema_version": "cross_sectional_alpha_v5_runtime_profile_v1",
        "experiment_id": "cross_sectional_alpha_v5_infra_clean_120m",
        "decision": "PASS_V5_8GPU_BF16_RUNTIME_PROFILE",
        "config_sha256": "config",
        "implementation_code_identity_sha256": "code",
        "world_size": 8,
        "precision": "BF16",
        "workers_per_rank": workers,
        "persistent_loader_pools_per_rank": 2,
        "total_worker_processes": workers * 2 * 8,
        "warmup_logical_signals": 32,
        "measured_logical_signals": 4,
        "minimum_train_batches_per_worker_before_measurement": 4,
        "formal_logical_signals_per_epoch": 100,
        "formal_supervised_updates_per_epoch": 96,
        "formal_zero_supervision_signals_per_epoch": 4,
        "global_rows_per_second": 1000.0,
        "logical_signal_steps_per_second": 10.0,
        "estimated_train_epoch_seconds_before_validation": 10.0,
        "full_fixed_january_validation_profiled": True,
        "full_fixed_january_population_rows": 200,
        "full_fixed_january_validation_seconds": 2.0,
        "full_fixed_january_validation_loss": validation_loss,
        "full_fixed_january_selection_metrics": selection,
        "formal_full_fixed_january_validation_runs": 4,
        "estimated_validation_seconds_total": 8.0,
        "estimated_train_plus_validation_seconds_before_transfer": 18.0,
        "eta_excludes_final_transfer_and_artifact_serialization": True,
        "peak_memory_bytes_per_gpu_max": 1_000_000,
        "checkpoint_resume_exact": True,
        "same_process_rewind_exact": True,
        "same_process_reducer_priming_applied": False,
        "same_process_reducer_state_preserved": True,
        "fresh_process_checkpoint_resume_exact": True,
        "fresh_process_independently_verified": True,
        "fresh_process_resume_probe_manifest_sha256": _sha256(fresh_manifest_path),
        "resume_probe_zero_signal": 101,
        "resume_probe_following_supervised_signal": 102,
        "resume_probe_checkpoint_consumed_signal_count": 8,
        "resume_probe_checkpoint_supervised_update_step": 7,
        "resume_probe_checkpoint_sha256": _sha256(checkpoint_path),
        "train_reference_sha256": "train-reference",
        "distributed_execution": config["training"]["distributed_execution"],
        "environment": {
            "python": "3.11",
            "python_implementation": "CPython",
            "python_executable": "/python",
            "torch": "2",
            "cuda_runtime": "12",
            "cudnn": 9000,
            "numpy": "2",
            "pandas": "2",
            "pyarrow": "20",
            "gpu_models": ["GPU"] * 8,
            "world_size": 8,
            "workers_per_rank_per_loader": workers,
            "persistent_loader_pools_per_rank": 2,
            "total_worker_processes": workers * 2 * 8,
            "provider_symbol_cache_capacity": 10,
            "provider_arrays_per_cached_symbol": 10,
            "estimated_vm_maps_per_worker": 100,
            "host_vm_max_map_count": 1000,
            "estimated_vm_map_margin_per_worker": 900,
            "estimated_vm_map_fraction_per_worker": 0.1,
            "nofile_soft_limit": 1000,
            "nofile_hard_limit": 1000,
            "cublas_workspace_config": ":4096:8",
            "torch_deterministic_algorithms": True,
            "torch_deterministic_warn_only": False,
            "cudnn_benchmark": False,
        },
        "deterministic_execution": {
            "cublas_workspace_config": ":4096:8",
            "torch_deterministic_algorithms": True,
            "torch_deterministic_warn_only": False,
            "cudnn_benchmark": False,
            "bitwise_exact_resume": True,
        },
        "steady_state_process_resources_by_rank": resources,
        "expected_direct_worker_processes_per_rank": workers * 2,
        "smaps_page_size_bytes": page_size,
        "total_profiled_process_tree_rss_bytes": sum(
            row["tree_rss_bytes"] for row in resources
        ),
        "total_profiled_process_tree_pss_bytes": sum(
            row["tree_pss_bytes"] for row in resources
        ),
        "total_profiled_process_tree_uss_bytes": sum(
            row["tree_uss_bytes"] for row in resources
        ),
        "total_profiled_process_tree_pss_anon_bytes": sum(
            row["tree_pss_anon_bytes"] for row in resources
        ),
        "total_profiled_process_tree_pss_file_bytes": sum(
            row["tree_pss_file_bytes"] for row in resources
        ),
        "total_profiled_process_tree_pss_shmem_bytes": sum(
            row["tree_pss_shmem_bytes"] for row in resources
        ),
        "minimum_observed_host_available_bytes": 100_000_000,
        "minimum_observed_effective_cgroup_headroom_bytes": 100_000_000,
        "maximum_observed_cgroup_swap_current_bytes": 0,
        "cgroup_memory_event_deltas_zero": True,
        "smaps_uss_pss_rss_invariants_safe": True,
        "maximum_process_vma_fraction": 0.85,
        "maximum_process_fd_fraction": 0.8,
        "minimum_host_available_bytes": 1_000_000,
        "minimum_host_available_to_profiled_tree_pss_ratio": 2.0,
        "steady_state_host_resource_safe": True,
        "estimated_vm_map_headroom_safe": True,
        "formal_model_training_executed": False,
        "refit_strategy_backtest_trading_remote_push_executed": False,
    }
    manifest["files"] = _supporting_files(runtime)
    manifest_path = runtime / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return config, manifest_path, manifest


def _rewrite_fresh_manifest_inventory(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"] = _supporting_files(manifest_path.parent)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def _rebind_fresh_replay_evidence(manifest_path: Path) -> None:
    output = manifest_path.parent
    replay_path = output / "replay_evidence.json"
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    replay_ranks = [
        json.loads(
            (output / f"ranks/replay_rank_{rank}.json").read_text(encoding="utf-8")
        )
        for rank in range(8)
    ]
    replay["rank_evidence_sha256"] = {
        str(rank): _sha256(output / f"ranks/replay_rank_{rank}.json")
        for rank in range(8)
    }
    replay["rank_process_identities"] = [
        value["process_identity"] for value in replay_ranks
    ]
    replay["replay_after_sha256"] = _sha256(output / "replay_after.pt")
    replay_path.write_text(json.dumps(replay), encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["replay_after_sha256"] = _sha256(output / "replay_after.pt")
    manifest["replay_evidence_sha256"] = _sha256(replay_path)
    manifest["files"] = _supporting_files(output)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_fresh_resume_gate_recomputes_full_tree_rank_and_process_evidence(
    tmp_path: Path,
) -> None:
    config, _, _ = _runtime_gate_fixture(tmp_path)
    audit = _assert_fresh_resume_probe(config, tmp_path)
    assert audit["decision"] == "PASS_V5_FRESH_PROCESS_EXACT_RESUME_PROBE"
    assert audit["checkpoint_resume_exact"] is True
    assert audit["process_identities_disjoint"] is True
    assert len(audit["supporting_file_sha256"]) == 22


def test_fresh_resume_gate_rejects_per_rank_batch_loss_clock_drift(
    tmp_path: Path,
) -> None:
    config, _, _ = _runtime_gate_fixture(tmp_path)
    manifest_path = tmp_path / "fresh_resume/manifest.json"
    rank_path = tmp_path / "fresh_resume/ranks/replay_rank_0.json"
    value = json.loads(rank_path.read_text(encoding="utf-8"))
    value["steps"][1]["loss"] = 1.5
    value["steps"][1]["loss_hex"] = (1.5).hex()
    rank_path.write_text(json.dumps(value), encoding="utf-8")
    _rebind_fresh_replay_evidence(manifest_path)
    with pytest.raises(V5VerificationError, match="batch/loss/clock replay drift"):
        _assert_fresh_resume_probe(config, tmp_path)


def test_fresh_resume_gate_rejects_missing_reducer_priming(
    tmp_path: Path,
) -> None:
    config, _, _ = _runtime_gate_fixture(tmp_path)
    manifest_path = tmp_path / "fresh_resume/manifest.json"
    rank_path = tmp_path / "fresh_resume/ranks/replay_rank_0.json"
    value = json.loads(rank_path.read_text(encoding="utf-8"))
    value["reducer_priming"] = {"applied": False}
    rank_path.write_text(json.dumps(value), encoding="utf-8")
    _rebind_fresh_replay_evidence(manifest_path)
    with pytest.raises(V5VerificationError, match="reducer priming evidence drift"):
        _assert_fresh_resume_probe(config, tmp_path)


def test_fresh_resume_gate_recomputes_restored_boundary_tree(
    tmp_path: Path,
) -> None:
    config, _, _ = _runtime_gate_fixture(tmp_path)
    output = tmp_path / "fresh_resume"
    manifest_path = output / "manifest.json"
    restored_path = output / "replay_restored_boundary.pt"
    restored = torch.load(restored_path, map_location="cpu", weights_only=False)
    restored["model_state"]["weight"] = torch.tensor([2.0])
    torch.save(restored, restored_path)
    replay_path = output / "replay_evidence.json"
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    replay["replay_restored_boundary_sha256"] = _sha256(restored_path)
    replay_path.write_text(json.dumps(replay), encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["replay_restored_boundary_sha256"] = _sha256(restored_path)
    manifest["replay_evidence_sha256"] = _sha256(replay_path)
    manifest["files"] = _supporting_files(output)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(V5VerificationError, match="terminal decision/evidence drift"):
        _assert_fresh_resume_probe(config, tmp_path)


def test_fresh_resume_gate_rejects_checkpoint_tree_drift(tmp_path: Path) -> None:
    config, _, _ = _runtime_gate_fixture(tmp_path)
    manifest_path = tmp_path / "fresh_resume/manifest.json"
    replay_after = tmp_path / "fresh_resume/replay_after.pt"
    checkpoint = torch.load(replay_after, map_location="cpu", weights_only=False)
    checkpoint["model_state"]["weight"] = torch.tensor([2.0])
    torch.save(checkpoint, replay_after)
    _rebind_fresh_replay_evidence(manifest_path)
    with pytest.raises(V5VerificationError, match="terminal decision/evidence drift"):
        _assert_fresh_resume_probe(config, tmp_path)


def test_fresh_resume_gate_rejects_non_disjoint_processes(tmp_path: Path) -> None:
    config, _, _ = _runtime_gate_fixture(tmp_path)
    manifest_path = tmp_path / "fresh_resume/manifest.json"
    reference_rank = json.loads(
        (tmp_path / "fresh_resume/ranks/reference_rank_0.json").read_text(
            encoding="utf-8"
        )
    )
    replay_path = tmp_path / "fresh_resume/ranks/replay_rank_0.json"
    replay_rank = json.loads(replay_path.read_text(encoding="utf-8"))
    for name in ("hostname", "boot_id", "pid", "process_start_time_ticks"):
        replay_rank["process_identity"][name] = reference_rank["process_identity"][name]
    replay_path.write_text(json.dumps(replay_rank), encoding="utf-8")
    _rebind_fresh_replay_evidence(manifest_path)
    with pytest.raises(V5VerificationError, match="terminal decision/evidence drift"):
        _assert_fresh_resume_probe(config, tmp_path)


def test_runtime_gate_recomputes_topology_resources_resume_and_eta(
    tmp_path: Path,
) -> None:
    config, manifest_path, manifest = _runtime_gate_fixture(tmp_path)
    audit = _assert_runtime_profile_gate(config, tmp_path, manifest_path, manifest)
    assert audit["checkpoint_resume_exact"] is True
    assert audit["steady_state_host_resource_safe"] is True
    assert audit["resume_probe_sequence"] == ["zero_supervision", "supervised"]

    changed = json.loads(json.dumps(manifest))
    changed["checkpoint_resume_exact"] = False
    with pytest.raises(V5VerificationError, match="fresh-process resume binding"):
        _assert_runtime_profile_gate(config, tmp_path, manifest_path, changed)

    changed = json.loads(json.dumps(manifest))
    changed["same_process_rewind_exact"] = False
    with pytest.raises(V5VerificationError, match="fresh-process resume binding"):
        _assert_runtime_profile_gate(config, tmp_path, manifest_path, changed)

    changed = json.loads(json.dumps(manifest))
    changed["fresh_process_resume_probe_manifest_sha256"] = "0" * 64
    with pytest.raises(V5VerificationError, match="fresh-process resume binding"):
        _assert_runtime_profile_gate(config, tmp_path, manifest_path, changed)

    changed = json.loads(json.dumps(manifest))
    changed["estimated_validation_seconds_total"] = 9.0
    with pytest.raises(V5VerificationError, match="ETA arithmetic"):
        _assert_runtime_profile_gate(config, tmp_path, manifest_path, changed)

    (manifest_path.parent / "resume_probe.pt").write_bytes(b"tampered")
    with pytest.raises(V5VerificationError, match="supporting file byte drift"):
        _assert_runtime_profile_gate(config, tmp_path, manifest_path, manifest)


def test_runtime_gate_uses_pss_not_duplicate_rss(tmp_path: Path) -> None:
    config, manifest_path, manifest = _runtime_gate_fixture(tmp_path)
    changed = json.loads(json.dumps(manifest))
    for rank in changed["steady_state_process_resources_by_rank"]:
        for process in rank["processes"]:
            process["rss_bytes"] *= 10_000
            process["status_vm_rss_bytes"] *= 10_000
        rank["tree_rss_bytes"] = sum(
            process["rss_bytes"] for process in rank["processes"]
        )
    changed["total_profiled_process_tree_rss_bytes"] = sum(
        rank["tree_rss_bytes"]
        for rank in changed["steady_state_process_resources_by_rank"]
    )
    audit = _assert_runtime_profile_gate(config, tmp_path, manifest_path, changed)
    assert audit["steady_state_host_resource_safe"] is True


def test_runtime_gate_fails_closed_on_missing_pss_and_cgroup_events(
    tmp_path: Path,
) -> None:
    config, manifest_path, manifest = _runtime_gate_fixture(tmp_path)
    missing = json.loads(json.dumps(manifest))
    del missing["steady_state_process_resources_by_rank"][0]["processes"][0][
        "pss_bytes"
    ]
    with pytest.raises(V5VerificationError, match="process resource field"):
        _assert_runtime_profile_gate(config, tmp_path, manifest_path, missing)

    event = json.loads(json.dumps(manifest))
    level = event["steady_state_process_resources_by_rank"][0]["cgroup_v2"]["levels"][0]
    level["events_local_after"]["high"] = 1
    level["events_local_delta"]["high"] = 1
    event["steady_state_process_resources_by_rank"][0]["cgroup_v2"][
        "events_local_deltas_zero"
    ] = False
    with pytest.raises(V5VerificationError, match="host-resource safety"):
        _assert_runtime_profile_gate(config, tmp_path, manifest_path, event)


def test_runtime_gate_fails_closed_on_page_size_and_cgroup_ancestor_drift(
    tmp_path: Path,
) -> None:
    config, manifest_path, manifest = _runtime_gate_fixture(tmp_path)
    page = json.loads(json.dumps(manifest))
    page["smaps_page_size_bytes"] *= 1024
    with pytest.raises(V5VerificationError, match="threshold contract"):
        _assert_runtime_profile_gate(config, tmp_path, manifest_path, page)

    ancestor = json.loads(json.dumps(manifest))
    for rank in ancestor["steady_state_process_resources_by_rank"]:
        extra = dict(rank["cgroup_v2"]["levels"][0])
        extra["path"] = "/unrelated.slice"
        rank["cgroup_v2"]["levels"].append(extra)
    with pytest.raises(V5VerificationError, match="ancestor chain"):
        _assert_runtime_profile_gate(config, tmp_path, manifest_path, ancestor)


def test_runtime_gate_fails_closed_on_swap_and_insufficient_pss_headroom(
    tmp_path: Path,
) -> None:
    config, manifest_path, manifest = _runtime_gate_fixture(tmp_path)
    swap = json.loads(json.dumps(manifest))
    for rank in swap["steady_state_process_resources_by_rank"]:
        rank["cgroup_v2"]["levels"][0]["memory_swap_current_bytes"] = 1
        rank["cgroup_v2"]["maximum_swap_current_bytes"] = 1
    swap["maximum_observed_cgroup_swap_current_bytes"] = 1
    with pytest.raises(V5VerificationError, match="host-resource safety"):
        _assert_runtime_profile_gate(config, tmp_path, manifest_path, swap)

    headroom = json.loads(json.dumps(manifest))
    for rank in headroom["steady_state_process_resources_by_rank"]:
        rank["host_mem_available_bytes"] = 1_000_000
        rank["cgroup_v2"]["effective_headroom_bytes"] = 1_000_000
    headroom["minimum_observed_host_available_bytes"] = 1_000_000
    headroom["minimum_observed_effective_cgroup_headroom_bytes"] = 1_000_000
    with pytest.raises(V5VerificationError, match="host-resource safety"):
        _assert_runtime_profile_gate(config, tmp_path, manifest_path, headroom)


def _sanity_gate_fixture(tmp_path: Path) -> tuple[dict, Path, dict]:
    output = tmp_path / "sanity"
    output.mkdir()
    audit_path = tmp_path / "outcome_audit.json"
    audit_path.write_text(json.dumps({"decision": "AUDIT_PASS"}), encoding="utf-8")
    curve = [
        {
            "step": 0,
            "total": 1.0,
            "final_huber": 0.5,
            "industry_huber": 0.2,
            "residual_huber": 0.3,
            "pairwise": 0.5,
        },
        {
            "step": 100,
            "total": 0.1,
            "final_huber": 0.0001,
            "industry_huber": 0.0001,
            "residual_huber": 0.0001,
            "pairwise": 0.1,
        },
    ]
    (output / "small_sample_overfit_curve.json").write_text(
        json.dumps(curve), encoding="utf-8"
    )
    seeds = list(range(101, 109))
    config = {
        "sanity": {
            "outcome_audit_manifest": {
                "path": "outcome_audit.json",
                "sha256": _sha256(audit_path),
                "decision": "AUDIT_PASS",
            },
            "small_sample_overfit": {
                "fixed_observed_rows": 512,
                "dropout": 0.0,
                "maximum_steps": 100,
                "final_total_fraction_of_initial_maximum": 0.2,
                "final_final_huber_maximum": 0.003,
                "final_industry_huber_maximum": 0.001,
                "final_residual_huber_maximum": 0.002,
            },
            "shuffled_label_null": {
                "training_rows": 1024,
                "training_steps": 250,
                "seeds": seeds,
                "include_initialization_only": True,
                "block_identity": "ordinary_noncircular_moving_block_by_trading_day",
                "repeatable_leakage_minimum_seeds_same_direction": 3,
                "one_sided_alpha": 0.05,
            },
        },
        "evaluation": {
            "bootstrap": {
                "block_length_sessions": 5,
                "replicates": 100,
                "seed": 1,
                "lower_quantile": 0.05,
                "interval_quantiles": [0.025, 0.975],
            },
            "metric_tolerance": 1e-10,
        },
        "time_protocol": {"select_valid": ["2026-01-05", "2026-02-02"]},
    }
    dates = pd.date_range("2026-01-05", periods=10, freq="B").strftime("%Y-%m-%d")
    seed_results = []
    for seed in seeds:
        for stage, suffix, rank_ic, balanced in (
            ("initialization_only", "initial", 0.1, 0.6),
            ("shuffled_label_trained", "trained", 0.0, 0.5),
        ):
            daily = pd.DataFrame(
                {
                    "date": dates,
                    "rank_ic": rank_ic,
                    "balanced_accuracy": balanced,
                    "balanced_accuracy_centered": balanced - 0.5,
                    "stage": stage,
                }
            )
            daily.to_csv(output / f"seed_{seed}_{suffix}_daily.csv", index=False)
        bootstrap = BootstrapSpec(block_length=5, replicates=100, seed=seed)
        initial, _ = _sanity_daily_metrics(
            output / f"seed_{seed}_initial_daily.csv",
            stage="initialization_only",
            start="2026-01-05",
            end="2026-02-02",
            bootstrap=bootstrap,
        )
        trained, _ = _sanity_daily_metrics(
            output / f"seed_{seed}_trained_daily.csv",
            stage="shuffled_label_trained",
            start="2026-01-05",
            end="2026-02-02",
            bootstrap=bootstrap,
        )
        seed_result = {
            "seed": seed,
            "initialization_only": initial,
            "shuffled_label_trained": trained,
            "training_rows": 1024,
            "training_steps": 250,
            "runtime_seconds": 1.0,
        }
        (output / f"seed_{seed}.json").write_text(
            json.dumps(seed_result), encoding="utf-8"
        )
        seed_results.append(seed_result)
    repeated_none = {
        name: {
            "positive_significant_seeds": 0,
            "negative_significant_seeds": 0,
            "repeatable_same_direction": False,
        }
        for name in ("rank_ic_null", "balanced_accuracy_minus_half_null")
    }
    manifest = {
        "schema_version": "cross_sectional_alpha_v5_sanity_manifest_v1",
        "experiment_id": "cross_sectional_alpha_v5_infra_clean_120m",
        "decision": "PASS_V5_SANITY",
        "label_recomputation": {
            "decision": "AUDIT_PASS",
            "manifest_sha256": _sha256(audit_path),
            "full_population_recomputation": True,
        },
        "small_sample_overfit": {
            "decision": "PASS_V5_SMALL_SAMPLE_OVERFIT",
            "rows": 512,
            "dropout": 0.0,
            "steps": 100,
            "initial": {name: curve[0][name] for name in curve[0] if name != "step"},
            "final": curve[-1],
            "runtime_seconds": 1.0,
        },
        "shuffled_label_null": {
            "decision": "PASS_V5_NO_REPEATABLE_SHUFFLED_LABEL_LEAKAGE",
            "initialization_only_included": True,
            "seeds": seeds,
            "seed_results": seed_results,
            "repeatable_direction_test": repeated_none,
            "block_identity": "ordinary_noncircular_moving_block_by_trading_day",
            "horizon_minutes": 120,
        },
        "formal_model_training_executed": False,
        "refit_strategy_backtest_trading_remote_push_executed": False,
    }
    manifest["files"] = _supporting_files(output)
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return config, manifest_path, manifest


def test_sanity_gate_recomputes_all_seed_daily_nulls_and_trained_only_gate(
    tmp_path: Path,
) -> None:
    config, manifest_path, manifest = _sanity_gate_fixture(tmp_path)
    audit = _assert_sanity_gate(config, tmp_path, manifest_path, manifest)
    assert audit["shuffled_label_null_decision"] == (
        "PASS_V5_NO_REPEATABLE_SHUFFLED_LABEL_LEAKAGE"
    )
    assert (
        audit["repeatability_by_stage"]["initialization_only"]["rank_ic_null"][
            "repeatable_same_direction"
        ]
        is True
    )
    assert (
        audit["repeatability_by_stage"]["shuffled_label_trained"]["rank_ic_null"][
            "repeatable_same_direction"
        ]
        is False
    )

    changed = json.loads(json.dumps(manifest))
    seed = config["sanity"]["shuffled_label_null"]["seeds"][0]
    seed_path = manifest_path.parent / f"seed_{seed}.json"
    seed_value = json.loads(seed_path.read_text(encoding="utf-8"))
    seed_value["shuffled_label_trained"]["daily_rank_ic"] = 0.25
    seed_path.write_text(json.dumps(seed_value), encoding="utf-8")
    changed["shuffled_label_null"]["seed_results"][0] = seed_value
    changed["files"] = _supporting_files(manifest_path.parent)
    with pytest.raises(V5VerificationError, match="metric drift"):
        _assert_sanity_gate(config, tmp_path, manifest_path, changed)


def test_checkpoint_binds_code_data_history_and_both_clocks() -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    signal_ids = np.repeat(np.asarray([10, 11]), 2)
    sampler = FullSignalDistributedBatchSampler(
        signal_ids, world_size=1, rank=0, seed=7
    )
    indices = next(iter(sampler))
    optimizer.zero_grad(set_to_none=True)
    model(torch.ones(len(indices), 2)).sum().backward()
    optimizer.step()
    scheduler.step()
    sampler.mark_consumed(int(signal_ids[indices[0]]))
    history = [{"supervised_update_step": 1, "consumed_signal_count": 1}]
    checkpoint = make_exact_resume_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        sampler=sampler,
        global_step=1,
        consumed_signal_count=1,
        config_sha256="config",
        implementation_code_identity_sha256="code",
        data_identity={"sampler_population_sha256": sampler.population_sha256},
        history=history,
        best_state={"step": 1},
    )
    contract = {
        "world_size": 1,
        "full_population_signals_per_epoch": 2,
        "data_identity": {"sampler_population_sha256": sampler.population_sha256},
    }
    assert _assert_checkpoint(
        checkpoint,
        config_sha256="config",
        implementation_digest="code",
        contract=contract,
        expected_supervised_step=1,
        expected_consumed=1,
        expected_history=history,
        label="test",
    ) == {"supervised_update_step": 1, "consumed_signal_count": 1}
    checkpoint["implementation_code_identity_sha256"] = "drift"
    with pytest.raises(V5VerificationError, match="checkpoint identity"):
        _assert_checkpoint(
            checkpoint,
            config_sha256="config",
            implementation_digest="code",
            contract=contract,
            expected_supervised_step=1,
            expected_consumed=1,
            expected_history=history,
            label="test",
        )


def test_best_select_january_replay_binds_selector_metrics() -> None:
    frame = _integration_frame()
    step = 7
    bootstrap = BootstrapSpec(block_length=1, replicates=100, seed=17)
    bundle = evaluate_prediction_frame(
        frame,
        bootstrap=BootstrapSpec(
            **{**bootstrap.__dict__, "seed": bootstrap.seed + step}
        ),
        minimum_rows_per_industry_cell=5,
    )
    selected = {
        "supervised_update_step": step,
        "valid_daily_rank_ic": bundle.summary["global"]["daily_rank_ic"],
        "valid_top10_minus_middle": bundle.summary["global"]["top10_minus_middle"],
        "valid_top20_minus_middle": bundle.summary["global"]["top20_minus_middle"],
        "valid_top20_coverage": bundle.summary["global"]["top20_coverage"],
    }
    result = _assert_best_select_binding(
        frame,
        frame.copy(),
        selected_curve_row=selected,
        bootstrap=bootstrap,
        minimum_industry_rows=5,
        normal_states=("NORMAL",),
        blocked_states=("ENTRY_LIMIT_LOCKED", "TARGET_LIMIT_LOCKED"),
        tolerance=1e-10,
    )
    assert result["exact_final_january_replay"] is True
    changed = frame.copy()
    changed.loc[0, "prediction"] += 1.0
    with pytest.raises(V5VerificationError, match="January prediction replay"):
        _assert_best_select_binding(
            frame,
            changed,
            selected_curve_row=selected,
            bootstrap=bootstrap,
            minimum_industry_rows=5,
            normal_states=("NORMAL",),
            blocked_states=("ENTRY_LIMIT_LOCKED", "TARGET_LIMIT_LOCKED"),
            tolerance=1e-10,
        )


def test_verify_run_recomputes_selector_metrics_comparator_and_gate(
    tmp_path: Path,
) -> None:
    output = tmp_path / "artifacts/run/training_120m"
    output.mkdir(parents=True)
    candidate = _integration_frame()
    candidate.to_parquet(output / "select_valid_predictions.parquet", index=False)
    reference = tmp_path / "population_reference.parquet"
    mature_reference = candidate.loc[:, ["calendar_index", "symbol_position"]].rename(
        columns={"calendar_index": "signal_offset"}
    )
    mature_reference["period"] = "january"
    mature_reference["period_mature"] = True
    nonmature_reference = pd.DataFrame(
        {
            "signal_offset": 3,
            "symbol_position": range(10),
            "period": "january",
            "period_mature": False,
        }
    )
    pd.concat([mature_reference, nonmature_reference], ignore_index=True).to_parquet(
        reference, index=False
    )
    ridge = candidate.loc[:, ["calendar_index", "symbol_position", "date"]].copy()
    ridge["streaming_Ridge"] = -candidate["target"].to_numpy()
    ridge_path = tmp_path / "ridge.parquet"
    ridge.to_parquet(ridge_path, index=False)

    bootstrap = BootstrapSpec(block_length=1, replicates=100, seed=11)
    bundle = evaluate_prediction_frame(
        candidate,
        bootstrap=bootstrap,
        minimum_rows_per_industry_cell=5,
    )
    comparator_bootstrap = BootstrapSpec(
        **{**bootstrap.__dict__, "seed": bootstrap.seed + 100_000}
    )
    _, _, _, comparison_rows = evaluate_comparator(
        candidate,
        bundle,
        ridge,
        comparator_name="same_population_Ridge",
        segment="select_valid",
        score_column="streaming_Ridge",
        bootstrap=comparator_bootstrap,
    )
    gate_spec = {
        "pass_decision": "CONFIG_PASS",
        "fail_decision": "CONFIG_FAIL",
        "requirements": [
            {
                "name": "rank",
                "source": "candidate",
                "component": "global",
                "field": "daily_rank_ic_block_lower_95",
                "segments": ["select_valid"],
                "operator": "gt",
                "threshold": 0.0,
            },
            {
                "name": "ridge_increment",
                "source": "comparison",
                "comparator": "same_population_Ridge",
                "metric": "rank_ic",
                "field": "block_lower_95",
                "segments": ["select_valid"],
                "operator": "gt",
                "threshold": 0.0,
            },
        ],
    }
    gate = evaluate_gate(
        {"select_valid": bundle}, pd.DataFrame(comparison_rows), gate_spec
    )
    curve = [
        {
            "global_step": 100,
            "valid_daily_rank_ic": 1.0,
            "valid_top20_minus_middle": 1.0,
            "valid_top10_minus_middle": 1.0,
            "selectable": True,
        }
    ]
    (output / "loss_curve.json").write_text(json.dumps(curve), encoding="utf-8")
    training = {
        "decision": gate["decision"],
        "best_step": 100,
        "segments": {"select_valid": bundle.summary},
        "comparisons": comparison_rows,
        "april_or_later_read": False,
    }
    (output / "manifest.json").write_text(json.dumps(training), encoding="utf-8")
    config = {
        "roots": {
            "project_root": str(tmp_path),
            "artifact_root": "artifacts/run",
        },
        "time_protocol": {"select_valid": ["2026-01-05", "2026-01-07"]},
        "training": {"selection": {"minimum_rank_ic": 0.0}},
        "evaluation": {
            "segments": ["select_valid"],
            "unread_cutoff": "2026-04-01",
            "population_references": {
                "select_valid": {
                    "path": "population_reference.parquet",
                    "filters": [
                        ["period", "==", "january"],
                        ["period_mature", "==", True],
                    ],
                    "identity_mapping": {
                        "calendar_index": "signal_offset",
                        "symbol_position": "symbol_position",
                    },
                    "signal_reference_column": "signal_offset",
                }
            },
            "bootstrap": {
                "block_length_sessions": 1,
                "replicates": 100,
                "seed": 11,
                "lower_quantile": 0.05,
                "interval_quantiles": [0.025, 0.975],
            },
            "minimum_rows_per_industry_cell": 5,
            "normal_execution_states": ["NORMAL"],
            "comparators": {
                "same_population_Ridge": {
                    "score_column": "streaming_Ridge",
                    "population_policy": "exact",
                    "gate_eligible": True,
                    "prediction_files": {"select_valid": "ridge.parquet"},
                }
            },
        },
        "terminal_gate": gate_spec,
        "authority": {
            "preflight": True,
            "same_population_baselines": True,
            "sanity": True,
            "runtime_profile": True,
            "fresh_resume_probe": True,
            "single_120m_training": True,
            "february_march_frozen_transfer": True,
            "multi_horizon": False,
            "april_or_later_read": False,
            "refit_strategy_backtest_trading_remote_push": False,
        },
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    result = verify_run(config_path, write_manifest=False)
    assert result["formal_training_decision"] == "CONFIG_PASS"
    assert result["best_step"] == 100
    assert result["bootstrap_identity"] == "noncircular_moving_block"
    maturity = result["population_references"]["select_valid"]["maturity_purge"]
    assert maturity["dropped_rows"] == 10
    assert maturity["dropped_signal_cells"] == 1
    assert maturity["all_signal_cells_maturity_uniform"] is True

    config["evaluation"]["comparators"]["same_population_Ridge"].update(
        {
            "population_policy": "exact_identity_intersection",
            "gate_eligible": False,
        }
    )
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(V5VerificationError, match="diagnostic-only"):
        verify_run(config_path, write_manifest=False)

    config["evaluation"]["comparators"]["same_population_Ridge"].update(
        {"population_policy": "exact", "gate_eligible": True}
    )
    config["terminal_gate"]["requirements"][0]["threshold"] = 2.0
    training["decision"] = "CONFIG_FAIL"
    (output / "manifest.json").write_text(json.dumps(training), encoding="utf-8")
    config_path.write_text(json.dumps(config), encoding="utf-8")
    failed = verify_run(config_path, write_manifest=False)
    assert failed["formal_training_decision"] == "CONFIG_FAIL"
