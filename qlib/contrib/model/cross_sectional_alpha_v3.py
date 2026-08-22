"""V2-equivalent hierarchical Tiny PatchTST with 20 dynamic channels."""

from __future__ import annotations

import torch
from torch import nn

from qlib.contrib.data.cross_sectional_alpha_v1.dataset import LOOKBACK, SLOW_FEATURES
from qlib.contrib.data.cross_sectional_alpha_v3.dataset import DYNAMIC_FEATURES
from qlib.contrib.model.cross_sectional_alpha_v1 import (
    CrossSectionalModelError,
    D_MODEL,
    PATCH_COUNT,
    PATCH_INPUT_WIDTH,
    PATCH_LENGTH,
    PATCH_STRIDE,
    _QueryPool,
)


class FeatureReconstructedTinyPatchTST(nn.Module):
    def __init__(self, *, industry_vocab_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        if industry_vocab_size < 2 or not 0 <= dropout < 1:
            raise CrossSectionalModelError("V3 model identity drift")
        dynamic_channels, slow_channels = len(DYNAMIC_FEATURES), len(SLOW_FEATURES)
        self.dynamic_channels = dynamic_channels
        self.industry_vocab_size = int(industry_vocab_size)
        self.patch_projection = nn.Linear(PATCH_INPUT_WIDTH, D_MODEL)
        self.patch_position = nn.Parameter(torch.empty(1, 1, PATCH_COUNT, D_MODEL))
        self.minute_embedding = nn.Embedding(240, D_MODEL)
        self.session_embedding = nn.Embedding(2, D_MODEL)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=4,
            dim_feedforward=128,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            layer, num_layers=2, norm=nn.LayerNorm(D_MODEL), enable_nested_tensor=False
        )
        self.temporal_pool = _QueryPool(dropout=dropout)
        self.channel_identity = nn.Embedding(dynamic_channels, D_MODEL)
        self.channel_norm = nn.LayerNorm(D_MODEL)
        self.channel_attention = nn.MultiheadAttention(D_MODEL, 4, dropout=dropout, batch_first=True)
        self.channel_pool = _QueryPool(dropout=dropout)
        self.slow_encoder = nn.Sequential(
            nn.Linear(2 * slow_channels, 48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 32),
            nn.GELU(),
            nn.LayerNorm(32),
        )
        self.industry_embedding = nn.Embedding(industry_vocab_size, 16)
        self.fusion = nn.Sequential(
            nn.LayerNorm(D_MODEL + 48),
            nn.Linear(D_MODEL + 48, D_MODEL),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.industry_head = nn.Sequential(nn.Linear(D_MODEL, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1))
        self.stock_residual_head = nn.Sequential(
            nn.Linear(D_MODEL, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1)
        )
        self._initialize()

    @property
    def parameter_count(self) -> int:
        return sum(value.numel() for value in self.parameters() if value.requires_grad)

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.MultiheadAttention):
                if module.in_proj_weight is not None:
                    nn.init.xavier_uniform_(module.in_proj_weight)
                if module.in_proj_bias is not None:
                    nn.init.zeros_(module.in_proj_bias)
        nn.init.normal_(self.patch_position, mean=0.0, std=0.02)
        nn.init.normal_(self.temporal_pool.query, mean=0.0, std=0.02)
        nn.init.normal_(self.channel_pool.query, mean=0.0, std=0.02)

    def forward(
        self,
        values: torch.Tensor,
        available: torch.Tensor,
        missing: torch.Tensor,
        padding: torch.Tensor,
        minute_index: torch.Tensor,
        session_index: torch.Tensor,
        slow_values: torch.Tensor,
        slow_available: torch.Tensor,
        industry_id: torch.Tensor,
    ) -> torch.Tensor:
        channels = self.dynamic_channels
        if values.ndim != 3 or values.shape[1:] != (LOOKBACK, channels):
            raise CrossSectionalModelError("V3 dynamic shape drift")
        batch = values.shape[0]
        if available.shape != values.shape or missing.shape != values.shape or padding.shape != (batch, LOOKBACK):
            raise CrossSectionalModelError("V3 mask shape drift")
        if slow_values.shape != (batch, len(SLOW_FEATURES)) or slow_available.shape != slow_values.shape:
            raise CrossSectionalModelError("V3 slow shape drift")
        if industry_id.shape != (batch,) or industry_id.lt(0).any() or industry_id.ge(self.industry_vocab_size).any():
            raise CrossSectionalModelError("V3 industry identity drift")
        if not torch.isfinite(values).all() or not torch.isfinite(slow_values).all():
            raise CrossSectionalModelError("V3 nonfinite input")

        def patches(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.unfold(1, PATCH_LENGTH, PATCH_STRIDE).permute(0, 2, 1, 3)

        real = ~padding
        real_patches = real.unfold(1, PATCH_LENGTH, PATCH_STRIDE)
        fraction = real_patches.to(values.dtype).mean(dim=-1)
        patch_input = torch.cat(
            (
                patches(values),
                patches(available).to(values.dtype),
                patches(missing).to(values.dtype),
                real_patches[:, None].expand(-1, channels, -1, -1).to(values.dtype),
                fraction[:, None, :, None].expand(-1, channels, -1, -1),
            ),
            dim=-1,
        )
        time = self.minute_embedding(minute_index) + self.session_embedding(session_index)
        time_patches = time.unfold(1, PATCH_LENGTH, PATCH_STRIDE).permute(0, 1, 3, 2)
        count = real_patches.unsqueeze(-1).to(time.dtype).sum(dim=2)
        time_mean = (time_patches * real_patches.unsqueeze(-1).to(time.dtype)).sum(dim=2) / count.clamp_min(1)
        tokens = self.patch_projection(patch_input) + self.patch_position + time_mean[:, None]
        tokens = tokens.reshape(batch * channels, PATCH_COUNT, D_MODEL)
        patch_padding = fraction.eq(0)[:, None].expand(-1, channels, -1).reshape(batch * channels, PATCH_COUNT)
        encoded = self.temporal_encoder(tokens, src_key_padding_mask=patch_padding)
        channel_tokens = self.temporal_pool(encoded, key_padding_mask=patch_padding).reshape(batch, channels, D_MODEL)
        ids = torch.arange(channels, device=values.device)
        channel_tokens = channel_tokens + self.channel_identity(ids)[None]
        normalized = self.channel_norm(channel_tokens)
        attended, _ = self.channel_attention(normalized, normalized, normalized, need_weights=False)
        dynamic = self.channel_pool(channel_tokens + attended)
        slow_input = torch.cat((slow_values, slow_available.to(slow_values.dtype)), dim=-1)
        fused = self.fusion(
            torch.cat((dynamic, self.slow_encoder(slow_input), self.industry_embedding(industry_id)), dim=-1)
        )
        return torch.cat((self.industry_head(fused), self.stock_residual_head(fused)), dim=1)


__all__ = ["FeatureReconstructedTinyPatchTST"]
