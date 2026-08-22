"""Market-only PatchTST used by the bounded absolute-return state gate."""

from __future__ import annotations

import torch
from torch import nn

from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import (
    HORIZONS_V2,
)
from qlib.contrib.model.patchtst_absolute_return_market_residual_v1 import (
    MARKET_D_MODEL_V2,
    _MarketEncoderV2,
)


class AbsoluteReturnMarketStateModelV1(nn.Module):
    """Predict the seven PIT-pool common-return targets from market context."""

    horizons_minutes = HORIZONS_V2

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _MarketEncoderV2()
        self.heads = nn.ModuleDict(
            {
                str(horizon): nn.Sequential(
                    nn.Linear(MARKET_D_MODEL_V2, 16),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(16, 1),
                )
                for horizon in HORIZONS_V2
            }
        )
        for module in self.heads.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        representation = self.encoder(
            batch["market_values"],
            batch["market_available"],
            batch["market_missing"],
            batch["padding"],
            batch["minute_index"],
            batch["session_index"],
        )
        return torch.cat(
            [self.heads[str(horizon)](representation) for horizon in HORIZONS_V2],
            dim=1,
        )


__all__ = ["AbsoluteReturnMarketStateModelV1"]
