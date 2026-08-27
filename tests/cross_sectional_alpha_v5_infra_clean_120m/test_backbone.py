from __future__ import annotations

import pytest
import torch

from qlib.contrib.model.cross_sectional_alpha_v5_backbone import (
    CrossSectionalV5BackboneError,
    DYNAMIC_CHANNELS,
    HierarchicalTinyPatchTST,
    SLOW_CHANNELS,
)


def _inputs() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(20260827)
    values = torch.randn(1, 480, DYNAMIC_CHANNELS, generator=generator)
    return {
        "values": values,
        "available": torch.ones_like(values, dtype=torch.bool),
        "missing": torch.zeros_like(values, dtype=torch.bool),
        "padding": torch.zeros(1, 480, dtype=torch.bool),
        "minute_index": torch.arange(240, dtype=torch.long).repeat(2).unsqueeze(0),
        "session_index": torch.cat(
            (torch.zeros(240, dtype=torch.long), torch.ones(240, dtype=torch.long))
        ).unsqueeze(0),
        "slow_values": torch.randn(1, SLOW_CHANNELS, generator=generator),
        "slow_available": torch.ones(1, SLOW_CHANNELS, dtype=torch.bool),
        "industry_id": torch.tensor([3], dtype=torch.long),
    }


def test_v5_backbone_geometry_forward_and_backward_are_self_contained() -> None:
    torch.manual_seed(20260827)
    model = HierarchicalTinyPatchTST(industry_vocab_size=17, dropout=0.0)
    assert model.parameter_count == 157_922
    inputs = _inputs()
    inputs["values"].requires_grad_(True)
    output = model(**inputs)
    assert output.shape == (1, 2)
    assert torch.isfinite(output).all()
    output.square().sum().backward()
    assert inputs["values"].grad is not None
    assert torch.isfinite(inputs["values"].grad).all()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_v5_backbone_rejects_invalid_minute_identity() -> None:
    model = HierarchicalTinyPatchTST(industry_vocab_size=17, dropout=0.0)
    inputs = _inputs()
    inputs["minute_index"][0, -1] = 240
    with pytest.raises(CrossSectionalV5BackboneError, match="minute identity"):
        model(**inputs)
