"""Hierarchical industry-component plus stock-residual Tiny PatchTST."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as functional

from qlib.contrib.data.cross_sectional_alpha_v1.dataset import DYNAMIC_FEATURES, LOOKBACK, SLOW_FEATURES
from qlib.contrib.model.cross_sectional_alpha_v1 import (
    CrossSectionalModelError,
    D_MODEL,
    PATCH_COUNT,
    PATCH_INPUT_WIDTH,
    PATCH_LENGTH,
    PATCH_STRIDE,
    _QueryPool,
)


DYNAMIC_CHANNELS = len(DYNAMIC_FEATURES)
SLOW_CHANNELS = len(SLOW_FEATURES)


class HierarchicalTinyPatchTST(nn.Module):
    def __init__(self, *, industry_vocab_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        if industry_vocab_size < 2 or not 0 <= dropout < 1:
            raise CrossSectionalModelError("V2 model identity drift")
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
        self.channel_identity = nn.Embedding(DYNAMIC_CHANNELS, D_MODEL)
        self.channel_norm = nn.LayerNorm(D_MODEL)
        self.channel_attention = nn.MultiheadAttention(D_MODEL, 4, dropout=dropout, batch_first=True)
        self.channel_pool = _QueryPool(dropout=dropout)
        self.slow_encoder = nn.Sequential(
            nn.Linear(2 * SLOW_CHANNELS, 48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 32),
            nn.GELU(),
            nn.LayerNorm(32),
        )
        self.industry_embedding = nn.Embedding(industry_vocab_size, 16)
        self.fusion = nn.Sequential(
            nn.LayerNorm(D_MODEL + 32 + 16),
            nn.Linear(D_MODEL + 32 + 16, D_MODEL),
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
        if values.ndim != 3 or values.shape[1:] != (LOOKBACK, DYNAMIC_CHANNELS):
            raise CrossSectionalModelError("V2 dynamic shape drift")
        batch = values.shape[0]
        if available.shape != values.shape or missing.shape != values.shape or padding.shape != (batch, LOOKBACK):
            raise CrossSectionalModelError("V2 mask shape drift")
        if slow_values.shape != (batch, SLOW_CHANNELS) or slow_available.shape != slow_values.shape:
            raise CrossSectionalModelError("V2 slow shape drift")
        if industry_id.shape != (batch,) or industry_id.lt(0).any() or industry_id.ge(self.industry_vocab_size).any():
            raise CrossSectionalModelError("V2 industry identity drift")
        if not torch.isfinite(values).all() or not torch.isfinite(slow_values).all():
            raise CrossSectionalModelError("V2 nonfinite input")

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
                real_patches[:, None].expand(-1, DYNAMIC_CHANNELS, -1, -1).to(values.dtype),
                fraction[:, None, :, None].expand(-1, DYNAMIC_CHANNELS, -1, -1),
            ),
            dim=-1,
        )
        time = self.minute_embedding(minute_index) + self.session_embedding(session_index)
        time_patches = time.unfold(1, PATCH_LENGTH, PATCH_STRIDE).permute(0, 1, 3, 2)
        count = real_patches.unsqueeze(-1).to(time.dtype).sum(dim=2)
        time_mean = (time_patches * real_patches.unsqueeze(-1).to(time.dtype)).sum(dim=2) / count.clamp_min(1)
        tokens = self.patch_projection(patch_input) + self.patch_position + time_mean[:, None]
        tokens = tokens.reshape(batch * DYNAMIC_CHANNELS, PATCH_COUNT, D_MODEL)
        patch_padding = (
            fraction.eq(0)[:, None].expand(-1, DYNAMIC_CHANNELS, -1).reshape(batch * DYNAMIC_CHANNELS, PATCH_COUNT)
        )
        encoded = self.temporal_encoder(tokens, src_key_padding_mask=patch_padding)
        channels = self.temporal_pool(encoded, key_padding_mask=patch_padding).reshape(batch, DYNAMIC_CHANNELS, D_MODEL)
        ids = torch.arange(DYNAMIC_CHANNELS, device=values.device)
        channels = channels + self.channel_identity(ids)[None]
        normalized = self.channel_norm(channels)
        attended, _ = self.channel_attention(normalized, normalized, normalized, need_weights=False)
        dynamic = self.channel_pool(channels + attended)
        slow_input = torch.cat((slow_values, slow_available.to(slow_values.dtype)), dim=-1)
        fused = self.fusion(
            torch.cat((dynamic, self.slow_encoder(slow_input), self.industry_embedding(industry_id)), dim=-1)
        )
        return torch.cat((self.industry_head(fused), self.stock_residual_head(fused)), dim=1)


def within_signal_pairwise_logistic_loss(
    score: torch.Tensor,
    target: torch.Tensor,
    calendar_index: torch.Tensor,
    *,
    minimum_rank_distance: float = 0.4,
    temperature: float = 1.0,
) -> torch.Tensor:
    if score.ndim != 1 or target.shape != score.shape or calendar_index.shape != score.shape:
        raise CrossSectionalModelError("pairwise loss shape drift")
    losses = []
    for cell in torch.unique(calendar_index):
        selected = calendar_index == cell
        local_score, local_target = score[selected], target[selected]
        count = len(local_score)
        if count < 4:
            continue
        ranks = torch.argsort(torch.argsort(local_target)).to(local_target.dtype) / (count - 1)
        distance = ranks[:, None] - ranks[None, :]
        mask = torch.triu(distance.abs() >= minimum_rank_distance, diagonal=1)
        if not mask.any():
            continue
        sign = torch.sign(local_target[:, None] - local_target[None, :])
        difference = (local_score[:, None] - local_score[None, :]) / temperature
        losses.append(functional.softplus(-sign[mask] * difference[mask]).mean())
    return torch.stack(losses).mean() if losses else score.sum() * 0


def deterministic_full_signal_pairwise_logistic_loss(
    score: np.ndarray,
    target: np.ndarray,
    calendar_index: np.ndarray,
    *,
    pairs_per_signal: int = 4096,
    seed: int = 20260822,
    minimum_rank_distance: float = 0.4,
    temperature: float = 1.0,
) -> float:
    """Fixed validation pairwise loss over complete signal-time cross-sections.

    Each signal time receives equal weight. Pairs are sampled with replacement from
    the full gathered cross-section, so the value is independent of DDP partitions
    and evaluation batch boundaries.
    """
    score = np.asarray(score, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    calendar_index = np.asarray(calendar_index, dtype=np.int64)
    if score.ndim != 1 or target.shape != score.shape or calendar_index.shape != score.shape:
        raise CrossSectionalModelError("fixed pairwise loss shape drift")
    if pairs_per_signal <= 0 or not 0 < minimum_rank_distance <= 1 or temperature <= 0:
        raise CrossSectionalModelError("fixed pairwise loss contract drift")
    if not np.isfinite(score).all() or not np.isfinite(target).all():
        raise CrossSectionalModelError("fixed pairwise loss nonfinite input")

    losses: list[float] = []
    for cell in np.unique(calendar_index):
        selected = calendar_index == cell
        local_score, local_target = score[selected], target[selected]
        count = len(local_score)
        if count < 4:
            continue
        order = np.argsort(local_target, kind="mergesort")
        local_score, local_target = local_score[order], local_target[order]
        ranks = np.arange(count, dtype=np.float64) / (count - 1)
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(cell)]))
        left_parts: list[np.ndarray] = []
        right_parts: list[np.ndarray] = []
        collected = 0
        attempts = 0
        while collected < pairs_per_signal:
            draw = max(1024, 3 * (pairs_per_signal - collected))
            left = rng.integers(0, count, size=draw)
            right = rng.integers(0, count, size=draw)
            keep = np.abs(ranks[left] - ranks[right]) >= minimum_rank_distance
            left, right = left[keep], right[keep]
            if len(left):
                take = min(len(left), pairs_per_signal - collected)
                left_parts.append(left[:take])
                right_parts.append(right[:take])
                collected += take
            attempts += 1
            if attempts > 100:
                raise CrossSectionalModelError("unable to construct fixed validation pairs")
        left = np.concatenate(left_parts)
        right = np.concatenate(right_parts)
        direction = np.sign(local_target[left] - local_target[right])
        margin = direction * (local_score[left] - local_score[right]) / temperature
        losses.append(float(np.logaddexp(0.0, -margin).mean()))
    return float(np.mean(losses)) if losses else 0.0


__all__ = [
    "HierarchicalTinyPatchTST",
    "within_signal_pairwise_logistic_loss",
    "deterministic_full_signal_pairwise_logistic_loss",
]
