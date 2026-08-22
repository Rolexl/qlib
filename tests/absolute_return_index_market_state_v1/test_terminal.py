from pathlib import Path

from examples.absolute_return_index_market_state_v1.verify_terminal import verify


ROOT = Path(__file__).resolve().parents[2]


def test_terminal_is_hash_complete_and_fail_closed():
    result = verify(ROOT)
    assert result["decision"] == "FAIL_INDEX_MARKET_COMMON_RETURN_GATE"
    assert result["early_stop_verified"] is True
    assert result["hashes_verified"] is True
    assert result["training_artifacts_verified"] is True
    assert result["reserved_periods_absent"] is True
    assert result["later_origins_absent"] is True
