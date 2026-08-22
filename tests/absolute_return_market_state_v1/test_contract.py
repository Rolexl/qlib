import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_contract_is_fail_closed_before_stock_and_reserved_periods():
    contract = json.loads(
        (ROOT / "examples/absolute_return_market_state_v1/contract_v1.json").read_text()
    )
    assert contract["experiment_id"] == "absolute_return_market_state_v1"
    assert contract["stop_on_fail"] is True
    assert contract["stock_training_before_market_gate"] is False
    assert contract["april_read"] is False
    assert contract["may_read"] is False
    assert contract["june_read"] is False
    assert contract["training"]["world_size"] == 8
    assert contract["aggregate_gate"]["all_origins_must_pass"] is True
