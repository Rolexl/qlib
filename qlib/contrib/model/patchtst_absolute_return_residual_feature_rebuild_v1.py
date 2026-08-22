"""Independent 240/480-minute stock residual model."""

from __future__ import annotations

import torch
from torch import nn

from qlib.contrib.data.absolute_return_residual_feature_rebuild_v1 import FOCUS_HORIZONS, MARKET_FEATURES
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import D_MODEL_V1
from qlib.contrib.model.patchtst_absolute_return_market_feature_rebuild_v1 import MarketFeatureEncoder
from qlib.contrib.model.patchtst_absolute_return_market_residual_v1 import MARKET_D_MODEL_V2, _StockEncoderV2


class ResidualFeatureModel(nn.Module):
    def __init__(self, *, industry_vocab_size: int) -> None:
        super().__init__()
        self.stock_encoder = _StockEncoderV2(industry_vocab_size=industry_vocab_size)
        self.market_encoder = MarketFeatureEncoder(len(MARKET_FEATURES))
        self.fusion = nn.Sequential(nn.LayerNorm(D_MODEL_V1 + MARKET_D_MODEL_V2), nn.Linear(D_MODEL_V1 + MARKET_D_MODEL_V2, D_MODEL_V1), nn.GELU(), nn.Dropout(0.1))
        self.heads = nn.ModuleDict({str(h): nn.Sequential(nn.Linear(D_MODEL_V1, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1)) for h in FOCUS_HORIZONS})
        for group in (self.fusion, self.heads):
            for module in group.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None: nn.init.zeros_(module.bias)
                elif isinstance(module, nn.LayerNorm):
                    nn.init.ones_(module.weight); nn.init.zeros_(module.bias)

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, batch):
        stock = self.stock_encoder(batch["values"], batch["available"], batch["missing"], batch["padding"], batch["minute_index"], batch["session_index"], batch["slow_values"], batch["slow_available"], batch["industry_id"])
        market = self.market_encoder(batch["market_values"], batch["market_available"], batch["market_missing"], batch["padding"], batch["minute_index"], batch["session_index"])
        representation = self.fusion(torch.cat((stock, market), dim=1))
        return torch.cat([self.heads[str(h)](representation) for h in FOCUS_HORIZONS], dim=1)


__all__ = ["ResidualFeatureModel"]
