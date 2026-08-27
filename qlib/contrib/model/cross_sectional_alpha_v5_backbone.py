"""Self-contained Tiny PatchTST backbone for the V5+ cross-sectional route.

The implementation intentionally lives in the first infrastructure-clean
namespace.  It preserves the tensor geometry and state-dict keys of the former
V1/V2 shared implementation without importing any pre-V5 experiment module.
"""

from __future__ import annotations

import torch
from torch import nn

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.dataset import (
    DYNAMIC_FEATURES,
    LOOKBACK,
    SLOW_FEATURES,
)


class CrossSectionalV5BackboneError(RuntimeError):
    """Raised when model-facing tensors violate the V5 geometry."""


DYNAMIC_CHANNELS = len(DYNAMIC_FEATURES)
SLOW_CHANNELS = len(SLOW_FEATURES)
PATCH_LENGTH = 30
PATCH_STRIDE = 15
PATCH_COUNT = (LOOKBACK - PATCH_LENGTH) // PATCH_STRIDE + 1
PATCH_INPUT_WIDTH = PATCH_LENGTH * 4 + 1
D_MODEL = 64


class _QueryPool(nn.Module):
    def __init__(self, *, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(D_MODEL)
        self.attention = nn.MultiheadAttention(
            D_MODEL, 4, dropout=dropout, batch_first=True
        )
        self.query = nn.Parameter(torch.empty(1, 1, D_MODEL))
        self.dropout = nn.Dropout(dropout)
        self.output_norm = nn.LayerNorm(D_MODEL)

    def forward(
        self, values: torch.Tensor, *, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        query = self.query.expand(values.shape[0], -1, -1)
        normalized = self.norm(values)
        pooled, _ = self.attention(
            query,
            normalized,
            normalized,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        return self.output_norm(query + self.dropout(pooled)).squeeze(1)


class HierarchicalTinyPatchTST(nn.Module):
    """Channel-independent PatchTST with slow and PIT-industry late fusion."""

    def __init__(self, *, industry_vocab_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        if industry_vocab_size < 2 or not 0 <= dropout < 1:
            raise CrossSectionalV5BackboneError("V5 backbone identity drift")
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
            layer,
            num_layers=2,
            norm=nn.LayerNorm(D_MODEL),
            enable_nested_tensor=False,
        )
        self.temporal_pool = _QueryPool(dropout=dropout)
        self.channel_identity = nn.Embedding(DYNAMIC_CHANNELS, D_MODEL)
        self.channel_norm = nn.LayerNorm(D_MODEL)
        self.channel_attention = nn.MultiheadAttention(
            D_MODEL, 4, dropout=dropout, batch_first=True
        )
        self.channel_pool = _QueryPool(dropout=dropout)
        self.slow_encoder = nn.Sequential(
            nn.Linear(2 * SLOW_CHANNELS, 48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 32),
            nn.GELU(),
            nn.LayerNorm(32),
        )
        self.industry_embedding = nn.Embedding(self.industry_vocab_size, 16)
        self.fusion = nn.Sequential(
            nn.LayerNorm(D_MODEL + 32 + 16),
            nn.Linear(D_MODEL + 32 + 16, D_MODEL),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.industry_head = nn.Sequential(
            nn.Linear(D_MODEL, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )
        self.stock_residual_head = nn.Sequential(
            nn.Linear(D_MODEL, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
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

    def _validate(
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
    ) -> None:
        if values.ndim != 3 or values.shape[1:] != (LOOKBACK, DYNAMIC_CHANNELS):
            raise CrossSectionalV5BackboneError("dynamic shape drift")
        batch = values.shape[0]
        if available.shape != values.shape or missing.shape != values.shape:
            raise CrossSectionalV5BackboneError("dynamic mask shape drift")
        if available.dtype != torch.bool or missing.dtype != torch.bool:
            raise CrossSectionalV5BackboneError("dynamic masks must be bool")
        if padding.shape != (batch, LOOKBACK) or padding.dtype != torch.bool:
            raise CrossSectionalV5BackboneError("padding shape drift")
        if minute_index.shape != padding.shape or session_index.shape != padding.shape:
            raise CrossSectionalV5BackboneError("time identity shape drift")
        if minute_index.dtype != torch.long or session_index.dtype != torch.long:
            raise CrossSectionalV5BackboneError("time identities must be long")
        if minute_index.lt(0).any() or minute_index.ge(240).any():
            raise CrossSectionalV5BackboneError("minute identity outside official axis")
        if session_index.lt(0).any() or session_index.ge(2).any():
            raise CrossSectionalV5BackboneError("session identity outside vocabulary")
        if slow_values.shape != (batch, SLOW_CHANNELS):
            raise CrossSectionalV5BackboneError("slow value shape drift")
        if slow_available.shape != slow_values.shape or slow_available.dtype != torch.bool:
            raise CrossSectionalV5BackboneError("slow mask shape drift")
        if industry_id.shape != (batch,) or industry_id.dtype != torch.long:
            raise CrossSectionalV5BackboneError("industry identity shape drift")
        if industry_id.lt(0).any() or industry_id.ge(self.industry_vocab_size).any():
            raise CrossSectionalV5BackboneError("industry identity outside vocabulary")
        usable = (~padding.unsqueeze(-1)) & available & ~missing
        if not torch.isfinite(values).all() or values.masked_select(~usable).ne(0).any():
            raise CrossSectionalV5BackboneError("dynamic value/mask invariant failed")
        if not torch.isfinite(slow_values).all() or slow_values.masked_select(
            ~slow_available
        ).ne(0).any():
            raise CrossSectionalV5BackboneError("slow value/mask invariant failed")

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
        self._validate(
            values,
            available,
            missing,
            padding,
            minute_index,
            session_index,
            slow_values,
            slow_available,
            industry_id,
        )
        batch = values.shape[0]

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
                real_patches[:, None]
                .expand(-1, DYNAMIC_CHANNELS, -1, -1)
                .to(values.dtype),
                fraction[:, None, :, None].expand(-1, DYNAMIC_CHANNELS, -1, -1),
            ),
            dim=-1,
        )
        if patch_input.shape[2:] != (PATCH_COUNT, PATCH_INPUT_WIDTH):
            raise CrossSectionalV5BackboneError("patch geometry drift")
        time = self.minute_embedding(minute_index) + self.session_embedding(session_index)
        time_patches = time.unfold(1, PATCH_LENGTH, PATCH_STRIDE).permute(0, 1, 3, 2)
        count = real_patches.unsqueeze(-1).to(time.dtype).sum(dim=2)
        time_mean = (time_patches * real_patches.unsqueeze(-1).to(time.dtype)).sum(
            dim=2
        ) / count.clamp_min(1)
        tokens = self.patch_projection(patch_input) + self.patch_position + time_mean[:, None]
        tokens = tokens.reshape(batch * DYNAMIC_CHANNELS, PATCH_COUNT, D_MODEL)
        patch_padding = (
            fraction.eq(0)[:, None]
            .expand(-1, DYNAMIC_CHANNELS, -1)
            .reshape(batch * DYNAMIC_CHANNELS, PATCH_COUNT)
        )
        encoded = self.temporal_encoder(tokens, src_key_padding_mask=patch_padding)
        channels = self.temporal_pool(encoded, key_padding_mask=patch_padding).reshape(
            batch, DYNAMIC_CHANNELS, D_MODEL
        )
        ids = torch.arange(DYNAMIC_CHANNELS, device=values.device)
        channels = channels + self.channel_identity(ids)[None]
        normalized = self.channel_norm(channels)
        attended, _ = self.channel_attention(
            normalized, normalized, normalized, need_weights=False
        )
        dynamic = self.channel_pool(channels + attended)
        slow_input = torch.cat(
            (slow_values, slow_available.to(slow_values.dtype)), dim=-1
        )
        fused = self.fusion(
            torch.cat(
                (
                    dynamic,
                    self.slow_encoder(slow_input),
                    self.industry_embedding(industry_id),
                ),
                dim=-1,
            )
        )
        return torch.cat(
            (self.industry_head(fused), self.stock_residual_head(fused)), dim=1
        )


__all__ = [
    "CrossSectionalV5BackboneError",
    "D_MODEL",
    "DYNAMIC_CHANNELS",
    "HierarchicalTinyPatchTST",
    "PATCH_COUNT",
    "PATCH_INPUT_WIDTH",
    "PATCH_LENGTH",
    "PATCH_STRIDE",
    "SLOW_CHANNELS",
]
