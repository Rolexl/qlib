import numpy as np

from examples.cross_sectional_alpha_v8_objective_study.evaluate_standard_rank import (
    binary_metrics,
    circular_block_bootstrap,
    point_metrics,
)


def test_circular_bootstrap_preserves_constant_mean() -> None:
    result = circular_block_bootstrap([0.03] * 13, seed=7, replicates=100)
    assert np.isclose(result["mean"], 0.03)
    assert np.isclose(result["one_sided_lower_95"], 0.03)
    assert result["probability_positive"] == 1.0


def test_rank_direction_uses_percentile_threshold() -> None:
    result = binary_metrics(
        np.array([False, False, True, True]),
        np.array([0.1, 0.4, 0.6, 0.9]),
    )
    assert result["acc"] == 1.0
    assert result["bacc"] == 1.0
    assert result["auc"] == 1.0


def test_point_metrics_reports_scale_and_direction() -> None:
    result = point_metrics(
        np.array([-0.02, -0.01, 0.01, 0.02]),
        np.array([-0.01, -0.005, 0.005, 0.01]),
        huber_delta=0.01,
    )
    assert result["rmse"] > 0
    assert result["prediction_std"] < result["target_std"]
    assert result["direction_acc"] == 1.0
    assert result["direction_auc"] == 1.0


def test_point_auc_uses_continuous_prediction_not_binary_label() -> None:
    result = point_metrics(
        np.array([-0.02, 0.01, -0.01, 0.02]),
        np.array([-0.4, 0.1, -0.2, 0.3]),
        huber_delta=0.01,
    )
    assert result["direction_auc"] == 1.0
