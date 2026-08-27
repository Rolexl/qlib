import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = (
    REPO_ROOT
    / "examples"
    / "cross_sectional_evaluation_standard"
    / "rank_evaluation_contract_v1.json"
)
STANDARD_PATH = REPO_ROOT / "docs" / "CROSS_SECTIONAL_RANK_EVALUATION_STANDARD.md"
POLICY_PATH = REPO_ROOT / "docs" / "TRAINING_ARTIFACT_POLICY.md"


def _contract() -> dict:
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def test_population_and_aggregation_are_future_safe() -> None:
    contract = _contract()
    population = contract["population_identity"]
    aggregation = contract["metric_aggregation"]

    assert population["score_all_full_signal_time_pit_members"] is True
    assert population["freeze_score_percentile_and_topk_before_outcome_mask"] is True
    assert population["rerank_after_future_outcome_filter_forbidden"] is True
    assert aggregation["level_1"] == "complete_signal_time_cross_section"
    assert aggregation["row_pooled_global_ic_forbidden"] is True


def test_required_comparator_metrics_and_verdicts_are_frozen() -> None:
    contract = _contract()

    assert contract["required_baselines"]["ranking"] == [
        "same_population_train_only_rank_ridge"
    ]
    assert "daily_rank_ic_mean" in contract["required_metric_families"]["broad_ranking"]
    assert "top20_minus_middle" in contract["required_metric_families"]["top_tail"]
    assert "paired_block_bootstrap" in contract["required_metric_families"]["rank_ridge_increment"]
    assert set(contract["verdicts"]) == {
        "broad_ranking",
        "top_tail_selection",
        "return_point_forecast",
        "nonlinear_model_increment",
    }


def test_checkpoint_selector_has_no_fallback_or_development_input() -> None:
    selector = _contract()["checkpoint_selector"]

    assert selector["selection_data"] == "fixed_select_valid_only"
    assert selector["minimum_positive_rank_blocks"] == 3
    assert selector["overall_top20_minus_middle_minimum"] == 0.0
    assert selector["top20_role"] == "guardrail_not_maximized"
    assert selector["fallback"] is False
    assert selector["no_eligible_result"] == "NO_SELECTABLE_CHECKPOINT"


def test_return_head_output_is_conditional() -> None:
    contract = _contract()

    assert "point_and_direction_metrics.csv" not in contract["required_outputs"]
    assert contract["conditional_outputs"]["when_return_head_exists"] == [
        "point_and_direction_metrics.csv"
    ]


def test_standard_is_linked_from_repository_training_policy() -> None:
    standard = STANDARD_PATH.read_text(encoding="utf-8")
    policy = POLICY_PATH.read_text(encoding="utf-8")

    assert "cross_sectional_rank_evaluation_standard_v1.0.0" in standard
    assert "rank_evaluation_contract_v1.json" in standard
    assert "CROSS_SECTIONAL_RANK_EVALUATION_STANDARD.md" in policy


def test_contract_does_not_authorize_execution_or_external_actions() -> None:
    authority = _contract()["authority"]

    assert authority
    assert all(value is False for value in authority.values())
