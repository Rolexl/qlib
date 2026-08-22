"""Shared index encoder with 240/480-minute return and probability heads."""

from __future__ import annotations

import torch
from torch import nn

from qlib.contrib.data.absolute_return_index_calibrated_240_480_v1 import FOCUS_HORIZONS
from qlib.contrib.model.patchtst_absolute_return_index_market_state_v1 import (
    _IndexMarketEncoderV1,
)
from qlib.contrib.model.patchtst_absolute_return_market_residual_v1 import MARKET_D_MODEL_V2


class AbsoluteReturnIndexCalibratedModelV1(nn.Module):
    horizons_minutes = FOCUS_HORIZONS

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _IndexMarketEncoderV1()
        self.return_heads = nn.ModuleDict({str(h): self._head() for h in FOCUS_HORIZONS})
        self.probability_heads = nn.ModuleDict({str(h): self._head() for h in FOCUS_HORIZONS})
        for collection in (self.return_heads, self.probability_heads):
            for module in collection.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    @staticmethod
    def _head() -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(MARKET_D_MODEL_V2, 16),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(16, 1),
        )

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        representation = self.encoder(
            batch["market_values"],
            batch["market_available"],
            batch["market_missing"],
            batch["padding"],
            batch["minute_index"],
            batch["session_index"],
        )
        returns = torch.cat(
            [self.return_heads[str(h)](representation) for h in FOCUS_HORIZONS], dim=1
        )
        logits = torch.cat(
            [self.probability_heads[str(h)](representation) for h in FOCUS_HORIZONS], dim=1
        )
        return returns, logits


__all__ = ["AbsoluteReturnIndexCalibratedModelV1"]
