"""Channel-count configurable market PatchTST for paired feature variants."""

from __future__ import annotations

import torch
from torch import nn

from qlib.contrib.data.absolute_return_market_feature_rebuild_dataset_v1 import FOCUS_HORIZONS
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import (
    LOOKBACK_V1,
    PATCH_COUNT_V1,
    PATCH_INPUT_WIDTH_V1,
    PATCH_LENGTH_V1,
    PATCH_STRIDE_V1,
)
from qlib.contrib.model.patchtst_absolute_return_market_residual_v1 import MARKET_D_MODEL_V2, _MarketQueryPool


class MarketFeatureModelError(RuntimeError):
    pass


class MarketFeatureEncoder(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = int(channels)
        self.patch_projection = nn.Linear(PATCH_INPUT_WIDTH_V1, MARKET_D_MODEL_V2)
        self.patch_position = nn.Parameter(torch.empty(1, 1, PATCH_COUNT_V1, MARKET_D_MODEL_V2))
        self.minute_embedding = nn.Embedding(240, MARKET_D_MODEL_V2)
        self.session_embedding = nn.Embedding(2, MARKET_D_MODEL_V2)
        layer = nn.TransformerEncoderLayer(d_model=MARKET_D_MODEL_V2, nhead=2, dim_feedforward=64, dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
        self.temporal_encoder = nn.TransformerEncoder(layer, num_layers=1, norm=nn.LayerNorm(MARKET_D_MODEL_V2), enable_nested_tensor=False)
        self.temporal_pool = _MarketQueryPool()
        self.channel_identity = nn.Embedding(self.channels, MARKET_D_MODEL_V2)
        self.channel_norm = nn.LayerNorm(MARKET_D_MODEL_V2)
        self.channel_attention = nn.MultiheadAttention(MARKET_D_MODEL_V2, 2, dropout=0.1, batch_first=True)
        self.output_norm = nn.LayerNorm(MARKET_D_MODEL_V2)
        self._initialize()

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight); nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.patch_position, mean=0.0, std=0.02)
        nn.init.normal_(self.temporal_pool.query, mean=0.0, std=0.02)

    def forward(self, values, available, missing, padding, minute_index, session_index):
        if values.ndim != 3 or values.shape[1:] != (LOOKBACK_V1, self.channels):
            raise MarketFeatureModelError(f"market dynamic shape drift: {tuple(values.shape)}")
        if available.shape != values.shape or missing.shape != values.shape or not torch.isfinite(values).all():
            raise MarketFeatureModelError("market mask or finiteness drift")
        real = ~padding
        def patches(tensor):
            return tensor.unfold(1, PATCH_LENGTH_V1, PATCH_STRIDE_V1).permute(0, 2, 1, 3)
        real_patches = real.unfold(1, PATCH_LENGTH_V1, PATCH_STRIDE_V1)
        fraction = real_patches.to(values.dtype).mean(dim=-1)
        patch_input = torch.cat((patches(values), patches(available).to(values.dtype), patches(missing).to(values.dtype), real_patches[:, None].expand(-1, self.channels, -1, -1).to(values.dtype), fraction[:, None, :, None].expand(-1, self.channels, -1, -1)), dim=-1)
        time = self.minute_embedding(minute_index) + self.session_embedding(session_index)
        time_patches = time.unfold(1, PATCH_LENGTH_V1, PATCH_STRIDE_V1).permute(0, 1, 3, 2)
        count = real_patches.unsqueeze(-1).to(time.dtype).sum(dim=2)
        time_mean = (time_patches * real_patches.unsqueeze(-1).to(time.dtype)).sum(dim=2) / count.clamp_min(1)
        batch = values.shape[0]
        tokens = self.patch_projection(patch_input) + self.patch_position + time_mean[:, None]
        tokens = tokens.reshape(batch * self.channels, PATCH_COUNT_V1, MARKET_D_MODEL_V2)
        patch_padding = fraction.eq(0)[:, None].expand(-1, self.channels, -1).reshape(batch * self.channels, PATCH_COUNT_V1)
        encoded = self.temporal_encoder(tokens, src_key_padding_mask=patch_padding)
        channels = self.temporal_pool(encoded, key_padding_mask=patch_padding).reshape(batch, self.channels, MARKET_D_MODEL_V2)
        channels = channels + self.channel_identity(torch.arange(self.channels, device=values.device))[None]
        normalized = self.channel_norm(channels)
        attended, _ = self.channel_attention(normalized, normalized, normalized, need_weights=False)
        return self.output_norm((channels + attended).mean(dim=1))


class MarketFeatureModel(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = int(channels)
        self.encoder = MarketFeatureEncoder(self.channels)
        self.return_heads = nn.ModuleDict({str(h): self._head() for h in FOCUS_HORIZONS})
        self.probability_heads = nn.ModuleDict({str(h): self._head() for h in FOCUS_HORIZONS})
        for collection in (self.return_heads, self.probability_heads):
            for module in collection.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None: nn.init.zeros_(module.bias)

    @staticmethod
    def _head():
        return nn.Sequential(nn.Linear(MARKET_D_MODEL_V2, 16), nn.GELU(), nn.Dropout(0.1), nn.Linear(16, 1))

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, batch):
        representation = self.encoder(batch["market_values"], batch["market_available"], batch["market_missing"], batch["padding"], batch["minute_index"], batch["session_index"])
        returns = torch.cat([self.return_heads[str(h)](representation) for h in FOCUS_HORIZONS], dim=1)
        logits = torch.cat([self.probability_heads[str(h)](representation) for h in FOCUS_HORIZONS], dim=1)
        return returns, logits


__all__ = ["MarketFeatureModel"]
