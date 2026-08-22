from __future__ import annotations

import json
from pathlib import Path

import torch

from qlib.contrib.model.absolute_return_grouped_clocks_v1 import (
    GROUP_CANDIDATE_STEPS_V1,
    ROLLING_ORIGINS_V1,
    select_group_steps,
)
from qlib.contrib.model.patchtst_absolute_return_grouped_clocks_v1 import (
    HORIZON_GROUPS_V1,
    PatchTSTCourageStrictGroupedClocksV1,
)

ROOT = Path(__file__).resolve().parents[2]


def _batch(batch: int = 1) -> dict[str, torch.Tensor]:
    return {
        "values": torch.zeros(batch, 1200, 12),
        "available": torch.ones(batch, 1200, 12, dtype=torch.bool),
        "missing": torch.zeros(batch, 1200, 12, dtype=torch.bool),
        "padding": torch.zeros(batch, 1200, dtype=torch.bool),
        "minute_index": torch.arange(1200).remainder(240).repeat(batch, 1),
        "session_index": torch.arange(1200)
        .remainder(240)
        .ge(120)
        .long()
        .repeat(batch, 1),
        "slow_values": torch.zeros(batch, 5),
        "slow_available": torch.ones(batch, 5, dtype=torch.bool),
        "industry_id": torch.ones(batch, dtype=torch.long),
    }


def test_model_is_one_direct_seven_head_model() -> None:
    model = PatchTSTCourageStrictGroupedClocksV1(industry_vocab_size=4)
    model.eval()
    with torch.no_grad():
        output = model(**_batch())
    assert output.shape == (1, 7)
    assert tuple(model.horizons_minutes) == (5, 15, 30, 60, 120, 240, 480)
    assert model.horizon_groups == HORIZON_GROUPS_V1


def test_group_state_can_be_composed_without_touching_other_groups() -> None:
    source = PatchTSTCourageStrictGroupedClocksV1(industry_vocab_size=4)
    target = PatchTSTCourageStrictGroupedClocksV1(industry_vocab_size=4)
    before = {key: value.clone() for key, value in target.state_dict().items()}
    state = source.group_state("mid")
    target.load_group_state("mid", state)
    after = target.state_dict()
    assert all(torch.equal(after[key], value) for key, value in state.items())
    untouched = [
        key for key in before if not key.startswith(("adapters.mid.", "heads.120."))
    ]
    assert all(torch.equal(after[key], before[key]) for key in untouched)


def test_trainable_stage_freezes_exactly_one_group() -> None:
    model = PatchTSTCourageStrictGroupedClocksV1(industry_vocab_size=4)
    model.set_trainable_stage("long")
    trainable = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    assert trainable
    assert all(
        name.startswith(("adapters.long.", "heads.240.", "heads.480."))
        for name in trainable
    )
    assert not any(name.startswith("encoder.") for name in trainable)


def test_rolling_selection_uses_mean_and_earlier_tie() -> None:
    histories = {}
    for origin_position, origin in enumerate(ROLLING_ORIGINS_V1):
        records = []
        union = sorted(
            {step for steps in GROUP_CANDIDATE_STEPS_V1.values() for step in steps}
        )
        for step in union:
            records.append(
                {
                    "group_step": step,
                    "metrics": {
                        "by_group_raw_rmse": {
                            "short": 1.0
                            + abs(step - 1000) / 1_000_000
                            + origin_position / 100,
                            "mid": 1.0
                            + abs(step - 750) / 1_000_000
                            + origin_position / 100,
                            "long": 1.0
                            + abs(step - 500) / 1_000_000
                            + origin_position / 100,
                        }
                    },
                }
            )
        histories[origin] = records
    selected = select_group_steps(histories)
    # The 0.1% tie band deliberately favours the earliest near-optimal clock.
    assert selected == {"short": 250, "mid": 250, "long": 250}


def test_machine_config_locks_boundaries() -> None:
    value = json.loads(
        (ROOT / "examples/absolute_return_grouped_clocks_v1/config.json").read_text()
    )
    assert value["design"]["market_residual_decomposition"] is False
    assert value["rolling_origins"]["origin_2026_03"]["valid"] == [
        "2026-03-02",
        "2026-04-01",
    ]
    assert value["evaluation"]["april_development"] == [
        "2026-04-01",
        "2026-05-01",
    ]
    for name in (
        "may_read",
        "june_read",
        "refit",
        "strategy",
        "backtest",
        "trading",
        "remote_push",
    ):
        assert value["authority"][f"{name}_authorized"] is False
