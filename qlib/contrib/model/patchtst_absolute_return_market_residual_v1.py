"""Two-layer Market + Stock Excess PatchTST for Courage Strict V2."""

from __future__ import annotations

import torch
from torch import nn

from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import (
    HORIZONS_V2,
    MARKET_FEATURES_V2,
)
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import (
    D_MODEL_V1,
    DYNAMIC_CHANNELS_V1,
    LOOKBACK_V1,
    PATCH_COUNT_V1,
    PATCH_INPUT_WIDTH_V1,
    PATCH_LENGTH_V1,
    PATCH_STRIDE_V1,
    PatchTSTCourageStrictV1,
)

MARKET_CHANNELS_V2 = len(MARKET_FEATURES_V2)
MARKET_D_MODEL_V2 = 32


class CourageStrictV2ModelError(RuntimeError):
    """Raised when a V2 model tensor violates the frozen geometry."""


class _MarketQueryPool(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(MARKET_D_MODEL_V2)
        self.attention = nn.MultiheadAttention(
            MARKET_D_MODEL_V2, 2, dropout=0.1, batch_first=True
        )
        self.query = nn.Parameter(torch.empty(1, 1, MARKET_D_MODEL_V2))
        self.output_norm = nn.LayerNorm(MARKET_D_MODEL_V2)

    def forward(
        self, tokens: torch.Tensor, *, key_padding_mask: torch.Tensor
    ) -> torch.Tensor:
        query = self.query.expand(tokens.shape[0], -1, -1)
        normalized = self.norm(tokens)
        pooled, _ = self.attention(
            query,
            normalized,
            normalized,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        return self.output_norm(query + pooled).squeeze(1)


class _StockEncoderV2(PatchTSTCourageStrictV1):
    """V1 stock backbone with the V1 raw heads removed."""

    def __init__(self, *, industry_vocab_size: int) -> None:
        super().__init__(industry_vocab_size=industry_vocab_size)
        del self.heads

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
            self.industry_vocab_size,
        )
        batch = values.shape[0]
        real = ~padding

        def patches(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.unfold(1, PATCH_LENGTH_V1, PATCH_STRIDE_V1).permute(
                0, 2, 1, 3
            )

        real_patches = real.unfold(1, PATCH_LENGTH_V1, PATCH_STRIDE_V1)
        fraction = real_patches.to(values.dtype).mean(dim=-1)
        patch_input = torch.cat(
            (
                patches(values),
                patches(available).to(values.dtype),
                patches(missing).to(values.dtype),
                real_patches[:, None]
                .expand(-1, DYNAMIC_CHANNELS_V1, -1, -1)
                .to(values.dtype),
                fraction[:, None, :, None].expand(-1, DYNAMIC_CHANNELS_V1, -1, -1),
            ),
            dim=-1,
        )
        time = self.minute_embedding(minute_index) + self.session_embedding(
            session_index
        )
        time_patches = time.unfold(1, PATCH_LENGTH_V1, PATCH_STRIDE_V1).permute(
            0, 1, 3, 2
        )
        count = real_patches.unsqueeze(-1).to(time.dtype).sum(dim=2)
        time_mean = (time_patches * real_patches.unsqueeze(-1).to(time.dtype)).sum(
            dim=2
        ) / count.clamp_min(1)
        tokens = (
            self.patch_projection(patch_input)
            + self.patch_position
            + time_mean[:, None]
        )
        tokens = tokens.reshape(batch * DYNAMIC_CHANNELS_V1, PATCH_COUNT_V1, D_MODEL_V1)
        patch_padding = fraction.eq(0)[:, None].expand(-1, DYNAMIC_CHANNELS_V1, -1)
        patch_padding = patch_padding.reshape(
            batch * DYNAMIC_CHANNELS_V1, PATCH_COUNT_V1
        )
        encoded = self.temporal_encoder(tokens, src_key_padding_mask=patch_padding)
        channels = self.temporal_pool(encoded, key_padding_mask=patch_padding).reshape(
            batch, DYNAMIC_CHANNELS_V1, D_MODEL_V1
        )
        ids = torch.arange(DYNAMIC_CHANNELS_V1, device=values.device)
        channels = channels + self.channel_identity(ids)[None]
        normalized = self.channel_norm(channels)
        attended, _ = self.channel_attention(
            normalized, normalized, normalized, need_weights=False
        )
        dynamic = self.channel_pool(channels + attended)
        slow_input = torch.cat(
            (slow_values, slow_available.to(slow_values.dtype)), dim=-1
        )
        return self.fusion(
            torch.cat(
                (
                    dynamic,
                    self.slow_encoder(slow_input),
                    self.industry_embedding(industry_id),
                ),
                dim=-1,
            )
        )


class _MarketEncoderV2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_projection = nn.Linear(PATCH_INPUT_WIDTH_V1, MARKET_D_MODEL_V2)
        self.patch_position = nn.Parameter(
            torch.empty(1, 1, PATCH_COUNT_V1, MARKET_D_MODEL_V2)
        )
        self.minute_embedding = nn.Embedding(240, MARKET_D_MODEL_V2)
        self.session_embedding = nn.Embedding(2, MARKET_D_MODEL_V2)
        layer = nn.TransformerEncoderLayer(
            d_model=MARKET_D_MODEL_V2,
            nhead=2,
            dim_feedforward=64,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            layer,
            num_layers=1,
            norm=nn.LayerNorm(MARKET_D_MODEL_V2),
            enable_nested_tensor=False,
        )
        self.temporal_pool = _MarketQueryPool()
        self.channel_identity = nn.Embedding(MARKET_CHANNELS_V2, MARKET_D_MODEL_V2)
        self.channel_norm = nn.LayerNorm(MARKET_D_MODEL_V2)
        self.channel_attention = nn.MultiheadAttention(
            MARKET_D_MODEL_V2, 2, dropout=0.1, batch_first=True
        )
        self.output_norm = nn.LayerNorm(MARKET_D_MODEL_V2)
        self._initialize()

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
        nn.init.normal_(self.patch_position, mean=0.0, std=0.02)
        nn.init.normal_(self.temporal_pool.query, mean=0.0, std=0.02)

    def forward(
        self,
        values: torch.Tensor,
        available: torch.Tensor,
        missing: torch.Tensor,
        padding: torch.Tensor,
        minute_index: torch.Tensor,
        session_index: torch.Tensor,
    ) -> torch.Tensor:
        if values.ndim != 3 or values.shape[1:] != (
            LOOKBACK_V1,
            MARKET_CHANNELS_V2,
        ):
            raise CourageStrictV2ModelError("market dynamic shape drift")
        if available.shape != values.shape or missing.shape != values.shape:
            raise CourageStrictV2ModelError("market mask shape drift")
        if not torch.isfinite(values).all():
            raise CourageStrictV2ModelError("non-finite market input")
        real = ~padding

        def patches(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.unfold(1, PATCH_LENGTH_V1, PATCH_STRIDE_V1).permute(
                0, 2, 1, 3
            )

        real_patches = real.unfold(1, PATCH_LENGTH_V1, PATCH_STRIDE_V1)
        fraction = real_patches.to(values.dtype).mean(dim=-1)
        patch_input = torch.cat(
            (
                patches(values),
                patches(available).to(values.dtype),
                patches(missing).to(values.dtype),
                real_patches[:, None]
                .expand(-1, MARKET_CHANNELS_V2, -1, -1)
                .to(values.dtype),
                fraction[:, None, :, None].expand(-1, MARKET_CHANNELS_V2, -1, -1),
            ),
            dim=-1,
        )
        time = self.minute_embedding(minute_index) + self.session_embedding(
            session_index
        )
        time_patches = time.unfold(1, PATCH_LENGTH_V1, PATCH_STRIDE_V1).permute(
            0, 1, 3, 2
        )
        count = real_patches.unsqueeze(-1).to(time.dtype).sum(dim=2)
        time_mean = (time_patches * real_patches.unsqueeze(-1).to(time.dtype)).sum(
            dim=2
        ) / count.clamp_min(1)
        batch = values.shape[0]
        tokens = (
            self.patch_projection(patch_input)
            + self.patch_position
            + time_mean[:, None]
        )
        tokens = tokens.reshape(
            batch * MARKET_CHANNELS_V2, PATCH_COUNT_V1, MARKET_D_MODEL_V2
        )
        patch_padding = fraction.eq(0)[:, None].expand(-1, MARKET_CHANNELS_V2, -1)
        patch_padding = patch_padding.reshape(
            batch * MARKET_CHANNELS_V2, PATCH_COUNT_V1
        )
        encoded = self.temporal_encoder(tokens, src_key_padding_mask=patch_padding)
        channels = self.temporal_pool(encoded, key_padding_mask=patch_padding).reshape(
            batch, MARKET_CHANNELS_V2, MARKET_D_MODEL_V2
        )
        ids = torch.arange(MARKET_CHANNELS_V2, device=values.device)
        channels = channels + self.channel_identity(ids)[None]
        normalized = self.channel_norm(channels)
        attended, _ = self.channel_attention(
            normalized, normalized, normalized, need_weights=False
        )
        return self.output_norm((channels + attended).mean(dim=1))


class PatchTSTCourageStrictV2TwoLayer(nn.Module):
    horizons_minutes = HORIZONS_V2

    def __init__(self, *, industry_vocab_size: int) -> None:
        super().__init__()
        self.stock_encoder = _StockEncoderV2(industry_vocab_size=industry_vocab_size)
        self.market_encoder = _MarketEncoderV2()
        self.market_heads = nn.ModuleDict(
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
        self.alpha_fusion = nn.Sequential(
            nn.LayerNorm(D_MODEL_V1 + MARKET_D_MODEL_V2),
            nn.Linear(D_MODEL_V1 + MARKET_D_MODEL_V2, D_MODEL_V1),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.alpha_heads = nn.ModuleDict(
            {
                str(horizon): nn.Sequential(
                    nn.Linear(D_MODEL_V1, 64),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(64, 1),
                )
                for horizon in HORIZONS_V2
            }
        )
        self._initialize_new()

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def _initialize_new(self) -> None:
        for module in (self.market_heads, self.alpha_fusion, self.alpha_heads):
            for child in module.modules():
                if isinstance(child, nn.Linear):
                    nn.init.xavier_uniform_(child.weight)
                    if child.bias is not None:
                        nn.init.zeros_(child.bias)
                elif isinstance(child, nn.LayerNorm):
                    nn.init.ones_(child.weight)
                    nn.init.zeros_(child.bias)

    def encode_market(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.market_encoder(
            batch["market_values"],
            batch["market_available"],
            batch["market_missing"],
            batch["padding"],
            batch["minute_index"],
            batch["session_index"],
        )

    def forward_market(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        representation = self.encode_market(batch)
        return torch.cat(
            [
                self.market_heads[str(horizon)](representation)
                for horizon in HORIZONS_V2
            ],
            dim=1,
        )

    def forward_stock(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        market = self.encode_market(batch)
        stock = self.stock_encoder(
            batch["values"],
            batch["available"],
            batch["missing"],
            batch["padding"],
            batch["minute_index"],
            batch["session_index"],
            batch["slow_values"],
            batch["slow_available"],
            batch["industry_id"],
        )
        alpha_representation = self.alpha_fusion(torch.cat((stock, market), dim=1))
        alpha = torch.cat(
            [
                self.alpha_heads[str(horizon)](alpha_representation)
                for horizon in HORIZONS_V2
            ],
            dim=1,
        )
        market_prediction = torch.cat(
            [self.market_heads[str(horizon)](market) for horizon in HORIZONS_V2],
            dim=1,
        )
        return market_prediction, alpha

    def forward(
        self, batch: dict[str, torch.Tensor], branch: str
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if branch == "market":
            return self.forward_market(batch)
        if branch == "stock":
            return self.forward_stock(batch)
        raise CourageStrictV2ModelError(f"unknown branch: {branch}")


__all__ = [
    "MARKET_CHANNELS_V2",
    "MARKET_D_MODEL_V2",
    "CourageStrictV2ModelError",
    "PatchTSTCourageStrictV2TwoLayer",
]
