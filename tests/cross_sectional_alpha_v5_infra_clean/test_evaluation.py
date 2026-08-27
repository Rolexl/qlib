from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.evaluation import (
    BootstrapSpec,
    V5EvaluationError,
    cross_sectional_metrics,
    evaluate_comparator,
    evaluate_gate,
    evaluate_prediction_frame,
    noncircular_moving_block_indices,
    noncircular_moving_block_summary,
    select_checkpoint,
)


def _full_frame(
    *, dates: tuple[str, ...] = ("2026-01-05", "2026-01-06")
) -> pd.DataFrame:
    rows = []
    for signal, date in enumerate(dates, start=1):
        for industry in (1, 2):
            base = 0.0 if industry == 1 else 10.0
            for offset in range(5):
                target = base + offset
                prediction = base + (4 - offset)
                rows.append(
                    {
                        "calendar_index": signal,
                        "symbol_position": industry * 100 + offset,
                        "date": date,
                        "industry_id": industry,
                        "prediction": prediction,
                        "residual_prediction": prediction,
                        "target": target,
                        "residual_target": target,
                        "raw_target": target,
                        "signal_population_member": True,
                        "price_outcome_observed": True,
                        "execution_state": "NORMAL",
                    }
                )
    return pd.DataFrame(rows)


def _bootstrap(seed: int = 7) -> BootstrapSpec:
    return BootstrapSpec(block_length=1, replicates=200, seed=seed)


def test_moving_blocks_never_wrap_last_observation_to_first() -> None:
    indices = noncircular_moving_block_indices(
        11, block_length=4, replicates=100, seed=3
    )
    assert indices.shape == (100, 11)
    for block_start in (0, 4):
        np.testing.assert_array_equal(
            np.diff(indices[:, block_start : block_start + 4], axis=1),
            np.ones((100, 3), dtype=np.int64),
        )
    # The final truncated block still contains a contiguous three-row slice.
    np.testing.assert_array_equal(
        np.diff(indices[:, 8:11], axis=1),
        np.ones((100, 2), dtype=np.int64),
    )
    within_block_pairs = np.concatenate(
        [indices[:, 0:3], indices[:, 4:7], indices[:, 8:10]], axis=1
    )
    within_block_next = np.concatenate(
        [indices[:, 1:4], indices[:, 5:8], indices[:, 9:11]], axis=1
    )
    assert not bool(((within_block_pairs == 10) & (within_block_next == 0)).any())


def test_block_summary_reports_matching_one_sided_upper_bound() -> None:
    values = np.linspace(-0.4, -0.1, 20)
    spec = BootstrapSpec(block_length=5, replicates=1000, seed=19)
    negative = noncircular_moving_block_summary(values, spec=spec)
    mirrored = noncircular_moving_block_summary(-values, spec=spec)
    assert negative["one_sided_upper_95"] < 0
    assert np.isclose(
        negative["one_sided_upper_95"], -mirrored["one_sided_lower_95"]
    )


def test_censored_high_scores_change_full_top_bucket_without_survivor_rerank() -> None:
    rows = []
    for offset in range(10):
        rows.append(
            {
                "calendar_index": 1,
                "symbol_position": offset,
                "date": "2026-01-05",
                "prediction": float(offset),
                "target": float(offset),
                "raw_target": float(offset),
                "signal_population_member": True,
                "price_outcome_observed": True,
                "execution_state": "NORMAL",
            }
        )
    observed_only = pd.DataFrame(rows)
    _, observed_signal, _ = cross_sectional_metrics(
        observed_only, bootstrap=_bootstrap()
    )
    with_censored = pd.concat(
        [
            observed_only,
            pd.DataFrame(
                [
                    {
                        "calendar_index": 1,
                        "symbol_position": 10 + number,
                        "date": "2026-01-05",
                        "prediction": 100.0 + number,
                        "target": np.nan,
                        "raw_target": np.nan,
                        "signal_population_member": True,
                        "price_outcome_observed": False,
                        "execution_state": "TARGET_LIMIT_LOCKED",
                    }
                    for number in range(2)
                ]
            ),
        ],
        ignore_index=True,
    )
    summary, censored_signal, _ = cross_sectional_metrics(
        with_censored, bootstrap=_bootstrap()
    )
    assert observed_signal.loc[0, "top10_observed_rows"] == 1
    assert censored_signal.loc[0, "top10_full_population_rows"] == 2
    assert censored_signal.loc[0, "top10_observed_rows"] == 0
    assert math.isnan(censored_signal.loc[0, "top10_target"])
    assert summary["top10_empty_signal_rate"] == 1.0
    assert (
        summary["ranking_population_identity"]
        == "full_signal_time_PIT_score_buckets_then_observed_price_outcome_payoff"
    )


def test_residual_global_and_true_within_industry_are_distinct() -> None:
    bundle = evaluate_prediction_frame(
        _full_frame(),
        bootstrap=_bootstrap(),
        minimum_rows_per_industry_cell=5,
    )
    assert bundle.summary["residual_global"]["daily_rank_ic"] > 0.5
    assert np.isclose(bundle.summary["within_industry"]["daily_rank_ic"], -1.0)
    assert (
        bundle.summary["within_industry"]["identity"]
        == "rank_within_signal_time_and_industry_then_equal_industry_signal_day"
    )
    assert "residual_global" in bundle.daily_tables
    assert "within_industry" in bundle.daily_tables


def test_selector_is_top20_primary_with_rank_constraint_and_earlier_tiebreak() -> None:
    rows = [
        {
            "global_step": 100,
            "valid_daily_rank_ic": 0.02,
            "valid_top20_minus_middle": 0.01,
            "valid_top10_minus_middle": 0.01,
        },
        {
            "global_step": 200,
            "valid_daily_rank_ic": -0.01,
            "valid_top20_minus_middle": 0.20,
            "valid_top10_minus_middle": 0.20,
        },
        {
            "global_step": 300,
            "valid_daily_rank_ic": 0.03,
            "valid_top20_minus_middle": 0.01,
            "valid_top10_minus_middle": 0.02,
        },
        {
            "global_step": 400,
            "valid_daily_rank_ic": 0.04,
            "valid_top20_minus_middle": 0.01,
            "valid_top10_minus_middle": 0.02,
        },
    ]
    selected, _ = select_checkpoint(rows, {"minimum_rank_ic": 0.0})
    assert selected["global_step"] == 300
    with pytest.raises(V5EvaluationError, match="no checkpoint"):
        select_checkpoint(rows, {"minimum_rank_ic": 0.5})


def test_selector_strictly_rejects_zero_rank_ic_by_default() -> None:
    rows = [
        {
            "global_step": 250,
            "valid_daily_rank_ic": 0.0,
            "valid_top20_minus_middle": 0.2,
            "valid_top10_minus_middle": 0.1,
        }
    ]
    with pytest.raises(V5EvaluationError, match="no checkpoint"):
        select_checkpoint(rows, {"minimum_rank_ic": 0.0})
    selected, _ = select_checkpoint(
        rows, {"minimum_rank_ic": 0.0, "constraint_operator": "ge"}
    )
    assert selected["global_step"] == 250


def test_ridge_comparator_is_configurable_and_gate_is_not_hardcoded() -> None:
    candidate = _full_frame()
    # Make the candidate globally perfect while preserving the required residual columns.
    candidate["prediction"] = candidate["target"]
    bundle = evaluate_prediction_frame(
        candidate,
        bootstrap=_bootstrap(),
        minimum_rows_per_industry_cell=5,
    )
    comparisons = []
    for name, score_column in (("same_population_Ridge", "streaming_Ridge"),):
        comparator = candidate.loc[:, ["calendar_index", "symbol_position"]].copy()
        policy = "exact"
        comparator[score_column] = -candidate["target"].to_numpy()[: len(comparator)]
        _, _, _, rows = evaluate_comparator(
            candidate,
            bundle,
            comparator,
            comparator_name=name,
            segment="select_valid",
            score_column=score_column,
            bootstrap=_bootstrap(),
            population_policy=policy,
            minimum_candidate_coverage=0.0,
        )
        comparisons.extend(rows)
    table = pd.DataFrame(comparisons)
    gate_spec = {
        "pass_decision": "CONFIGURED_PASS",
        "fail_decision": "CONFIGURED_FAIL",
        "requirements": [
            {
                "name": "candidate_rank",
                "source": "candidate",
                "component": "global",
                "field": "daily_rank_ic_block_lower_95",
                "segments": ["select_valid"],
                "operator": "gt",
                "threshold": 0.0,
            },
            {
                "name": "beats_ridge",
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
    passed = evaluate_gate({"select_valid": bundle}, table, gate_spec)
    assert passed["decision"] == "CONFIGURED_PASS"
    assert set(table["comparator"]) == {"same_population_Ridge"}
    gate_spec["requirements"][0]["threshold"] = 2.0
    failed = evaluate_gate({"select_valid": bundle}, table, gate_spec)
    assert failed["decision"] == "CONFIGURED_FAIL"
