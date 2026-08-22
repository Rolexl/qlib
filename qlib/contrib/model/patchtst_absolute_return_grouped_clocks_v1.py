"""V1-compatible PatchTST with short/mid/long grouped training clocks.

This is an independent Development experiment.  It keeps the exact V1 input
representation and direct absolute-return estimand, but inserts a small
residual adapter between the shared representation and each horizon group.
"""

from __future__ import annotations

import torch
from torch import nn

from qlib.contrib.model.patchtst_absolute_return_direct_v1 import (
    D_MODEL_V1,
    DYNAMIC_CHANNELS_V1,
    HORIZONS_V1,
    PATCH_COUNT_V1,
    PATCH_INPUT_WIDTH_V1,
    PATCH_LENGTH_V1,
    PATCH_STRIDE_V1,
    PatchTSTCourageStrictV1,
)

HORIZON_GROUPS_V1 = {
    "short": (5, 15, 30, 60),
    "mid": (120,),
    "long": (240, 480),
}
HORIZON_TO_GROUP_V1 = {
    horizon: group
    for group, horizons in HORIZON_GROUPS_V1.items()
    for horizon in horizons
}


class CourageStrictGroupedClocksModelError(RuntimeError):
    """Raised when the grouped-clock model contract drifts."""


class _V1RepresentationEncoder(PatchTSTCourageStrictV1):
    """Exact V1 representation stack with the frozen V1 heads removed."""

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
        if patch_input.shape[2:] != (PATCH_COUNT_V1, PATCH_INPUT_WIDTH_V1):
            raise CourageStrictGroupedClocksModelError("patch geometry drift")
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


class _GroupAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(D_MODEL_V1)
        self.projection = nn.Linear(D_MODEL_V1, D_MODEL_V1)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(0.1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.dropout(self.activation(self.projection(self.norm(value))))


class PatchTSTCourageStrictGroupedClocksV1(nn.Module):
    """One direct-return model with shared V1 encoder and three clock groups."""

    horizons_minutes = HORIZONS_V1
    horizon_groups = HORIZON_GROUPS_V1

    def __init__(self, *, industry_vocab_size: int) -> None:
        super().__init__()
        self.encoder = _V1RepresentationEncoder(industry_vocab_size=industry_vocab_size)
        self.adapters = nn.ModuleDict(
            {group: _GroupAdapter() for group in HORIZON_GROUPS_V1}
        )
        self.heads = nn.ModuleDict(
            {
                str(horizon): nn.Sequential(
                    nn.Linear(D_MODEL_V1, 64),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(64, 1),
                )
                for horizon in HORIZONS_V1
            }
        )
        self._initialize_new_modules()

    def _initialize_new_modules(self) -> None:
        for module in (self.adapters, self.heads):
            for child in module.modules():
                if isinstance(child, nn.Linear):
                    nn.init.xavier_uniform_(child.weight)
                    if child.bias is not None:
                        nn.init.zeros_(child.bias)
                elif isinstance(child, nn.LayerNorm):
                    nn.init.ones_(child.weight)
                    nn.init.zeros_(child.bias)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def set_trainable_stage(self, stage: str) -> None:
        if stage not in {"joint", *HORIZON_GROUPS_V1}:
            raise CourageStrictGroupedClocksModelError(f"unknown stage: {stage}")
        for parameter in self.parameters():
            parameter.requires_grad_(stage == "joint")
        if stage != "joint":
            for parameter in self.adapters[stage].parameters():
                parameter.requires_grad_(True)
            for horizon in HORIZON_GROUPS_V1[stage]:
                for parameter in self.heads[str(horizon)].parameters():
                    parameter.requires_grad_(True)

    def group_state(self, group: str) -> dict[str, torch.Tensor]:
        if group not in HORIZON_GROUPS_V1:
            raise CourageStrictGroupedClocksModelError(f"unknown group: {group}")
        state: dict[str, torch.Tensor] = {}
        for key, value in self.adapters[group].state_dict().items():
            state[f"adapters.{group}.{key}"] = value.detach().cpu().clone()
        for horizon in HORIZON_GROUPS_V1[group]:
            for key, value in self.heads[str(horizon)].state_dict().items():
                state[f"heads.{horizon}.{key}"] = value.detach().cpu().clone()
        return state

    def load_group_state(self, group: str, state: dict[str, torch.Tensor]) -> None:
        expected = set(self.group_state(group))
        if set(state) != expected:
            raise CourageStrictGroupedClocksModelError("group state key drift")
        current = self.state_dict()
        current.update(state)
        self.load_state_dict(current, strict=True)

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
        representation = self.encoder(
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
        group_values = {
            group: adapter(representation) for group, adapter in self.adapters.items()
        }
        return torch.cat(
            [
                self.heads[str(horizon)](group_values[HORIZON_TO_GROUP_V1[horizon]])
                for horizon in HORIZONS_V1
            ],
            dim=1,
        )


__all__ = [
    "HORIZON_GROUPS_V1",
    "HORIZON_TO_GROUP_V1",
    "CourageStrictGroupedClocksModelError",
    "PatchTSTCourageStrictGroupedClocksV1",
]
