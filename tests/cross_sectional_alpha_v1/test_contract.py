from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v1/config.json"


def _source_fixtures_available() -> bool:
    value = json.loads(CONFIG.read_text(encoding="utf-8"))
    roots = value["roots"]
    return all(
        (ROOT / roots[key]).is_file()
        for key in ("normalized_daily", "minute_source_manifest", "official_axis")
    ) and (ROOT / roots["provider_root"] / "_courage_strict_v1_qlib_catalog.json").is_file()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def test_cross_sectional_contract_is_isolated_and_fail_closed() -> None:
    value = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert value["schema_version"] == "cross_sectional_alpha_v1_config_v1"
    assert value["experiment_id"] == "cross_sectional_alpha_v1"
    assert value["purpose"] == "PIT_5_15_CROSS_SECTIONAL_RELATIVE_RETURN_RANKING"
    assert "absolute_return" not in value["experiment_id"]
    assert value["time_protocol"]["april_or_later_read"] is False
    for key in ("april_or_later_read", "refit", "strategy", "backtest", "paper_or_live_trading", "order_generation", "remote_push"):
        assert value["authority"][key] is False


@pytest.mark.skipif(not _source_fixtures_available(), reason="governed local source fixtures are not in Git")
def test_source_identities_are_exact() -> None:
    value = json.loads(CONFIG.read_text(encoding="utf-8"))
    roots = value["roots"]
    expected = value["identity"]
    observed = {
        "provider_catalog_sha256": _sha256(ROOT / roots["provider_root"] / "_courage_strict_v1_qlib_catalog.json"),
        "normalized_daily_sha256": _sha256(ROOT / roots["normalized_daily"]),
        "minute_source_manifest_sha256": _sha256(ROOT / roots["minute_source_manifest"]),
        "official_axis_sha256": _sha256(ROOT / roots["official_axis"]),
    }
    assert observed == expected


def test_population_target_feature_and_training_contract() -> None:
    value = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert value["population"]["inclusive_band_percent"] == [5.0, 15.0]
    assert value["population"]["rolling_sessions"] == 60
    assert value["population"]["minimum_observations"] == 50
    assert value["population"]["off_pool_history_remains_lookback_eligible"] is True
    assert value["target"]["primary_diagnostic_horizon"] == 120
    assert value["target"]["conditional_formal_horizons"] == [60, 120, 240]
    assert len(value["features"]["dynamic_order"]) == 12
    assert len(value["features"]["slow_numeric_order"]) == 5
    assert value["model"]["stage_1"]["horizons"] == [120]
    assert value["model"]["stage_2_conditional"]["prerequisite"] == "stage_1_continuation_gate_PASS"
    assert value["training"]["validation_interval_steps"] == 250
    assert set(value["diagnostics"]["required_training_artifacts"]) == {
        "loss_curve.json",
        "TRAIN_VALID_LOSS_CURVE.png",
        "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
        "BEST_CHECKPOINT_GROUPED_METRICS.csv",
    }
