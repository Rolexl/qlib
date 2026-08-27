from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qlib.contrib.data.cross_sectional_alpha_v8_objective_study import (
    NoSelectableCheckpoint,
    StableSelectorSpec,
    checkpoint_block_summary,
    select_stable_checkpoint,
)


def _daily(rank_blocks: list[float], top20: float = 0.001) -> pd.DataFrame:
    assert len(rank_blocks) == 4
    dates = pd.bdate_range("2026-01-05", periods=20)
    ranks = np.repeat(np.asarray(rank_blocks, dtype=np.float64), 5)
    return pd.DataFrame(
        {"date": dates, "rank_ic": ranks, "top20_minus_middle": top20}
    )


def test_checkpoint_block_summary_uses_four_contiguous_blocks() -> None:
    summary, blocks = checkpoint_block_summary(
        _daily([0.01, 0.02, 0.03, 0.04]), step=250
    )
    assert blocks["trading_days"].tolist() == [5, 5, 5, 5]
    assert blocks["rank_ic"].tolist() == pytest.approx([0.01, 0.02, 0.03, 0.04])
    assert summary["positive_rank_blocks"] == 4
    assert summary["eligible"] is True
    assert summary["robust_rank_score"] == pytest.approx(0.02)


def test_top20_is_a_guardrail_not_a_fallback() -> None:
    summary, _ = checkpoint_block_summary(
        _daily([0.02, 0.03, 0.04, 0.05], top20=-1e-6), step=250
    )
    assert summary["eligible"] is False
    assert summary["eligibility_reason"] == "TOP20_GUARDRAIL"
    with pytest.raises(NoSelectableCheckpoint, match="NO_SELECTABLE_CHECKPOINT"):
        select_stable_checkpoint({250: _daily([0.02, 0.03, 0.04, 0.05], top20=-1e-6)})


def test_three_of_four_positive_blocks_are_required() -> None:
    summary, _ = checkpoint_block_summary(
        _daily([0.05, 0.04, -0.01, -0.01]), step=500
    )
    assert summary["overall_rank_ic"] > 0
    assert summary["positive_rank_blocks"] == 2
    assert summary["eligible"] is False
    assert "POSITIVE_BLOCK_COUNT_GATE" in str(summary["eligibility_reason"])


def test_one_se_rule_selects_earliest_near_best_checkpoint() -> None:
    selected, table, blocks = select_stable_checkpoint(
        {
            250: _daily([0.020, 0.040, 0.020, 0.040]),
            500: _daily([0.024, 0.044, 0.024, 0.044]),
        }
    )
    assert selected["raw_best_step"] == 500
    assert selected["step"] == 250
    assert table["selected"].sum() == 1
    assert table.set_index("step").loc[250, "within_one_se_of_best"]
    assert len(blocks) == 8


def test_spec_rejects_fallback() -> None:
    with pytest.raises(ValueError, match="forbids fallback"):
        StableSelectorSpec(fallback_when_no_checkpoint_is_eligible=True).validate()
