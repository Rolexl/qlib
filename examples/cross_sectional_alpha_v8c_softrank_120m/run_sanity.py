#!/usr/bin/env python3
"""Fixed-real-sample overfit sanity check for V8C; not a formal run."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from qlib.contrib.data.cross_sectional_alpha_v7_pit20_5_10_mid80_120m.dataset import (
    V7RawDataset,
    V7ScaledDataset,
)
from qlib.contrib.model.cross_sectional_alpha_v5_execution import (
    build_v5_core_model,
    model_inputs,
    seed_process,
)
from qlib.contrib.model.cross_sectional_alpha_v5 import stable_row_identity
from qlib.contrib.model.cross_sectional_alpha_v8c_softrank import (
    SoftRankLossConfig,
    distributed_full_signal_softrank_loss,
    reduce_softrank_loss_metrics,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("training_config.json")
MATERIALIZATION = (
    ROOT
    / "examples/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/materialization_config.json"
)


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    sanity_config = copy.deepcopy(config)
    sanity_config["model"]["dropout"] = 0.0
    scalers = json.loads(
        (
            ROOT
            / "artifacts/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/run_v1/preparation/train_scalers.json"
        ).read_text(encoding="utf-8")
    )
    raw = V7RawDataset(
        config_path=MATERIALIZATION,
        start="2025-07-01",
        end="2026-01-05",
        cache_capacity=256,
    )
    scaled = V7ScaledDataset(raw, scalers)
    selected: np.ndarray | None = None
    selected_signal = -1
    for signal, frame in raw.references.groupby("signal_offset", sort=True):
        indices = frame.index[frame["target_observed"].to_numpy(dtype=bool)].to_numpy()
        if len(indices) >= 256:
            selected = indices[:256]
            selected_signal = int(signal)
            break
    if selected is None:
        raise RuntimeError("V8C sanity has no 256-row observed signal")
    batch = default_collate([scaled[int(index)] for index in selected])
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    seed_process(int(config["training"]["seed"]), 0, identical_model_seed=True)
    model = build_v5_core_model(
        sanity_config,
        industry_vocab_size=int(raw.provider.catalog["coverage"]["industry_vocabulary"]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0)
    loss_config = SoftRankLossConfig.from_mapping(config["loss"])
    history: list[dict[str, float]] = []
    for step in range(1001):
        optimizer.zero_grad(set_to_none=True)
        output = model(**model_inputs(batch, device)).float()
        calendar = batch["calendar_index"].to(device).long()
        symbols = batch["symbol_position"].to(device).long()
        value = distributed_full_signal_softrank_loss(
            output[:, 0],
            output[:, 1],
            target_percentile=batch["target_percentile"].to(device).float(),
            return_target=batch["target"].to(device).float(),
            outcome_observed=batch["target_observed"].to(device),
            signal_id=calendar,
            row_id=stable_row_identity(
                symbols, calendar, calendar_size=len(raw.provider.calendar)
            ),
            config=loss_config,
        )
        if step in {0, 100, 250, 500, 1000}:
            history.append(
                {
                    "step": float(step),
                    **{
                        key: float(metric)
                        for key, metric in reduce_softrank_loss_metrics(value).items()
                        if isinstance(metric, float)
                    },
                }
            )
        if step < 1000:
            value.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
    first, last = history[0], history[-1]
    passed = (
        last["soft_spearman_loss"] < first["soft_spearman_loss"] - 0.2
        and last["soft_spearman_correlation"] > 0.95
        and last["return_huber"] < first["return_huber"] * 0.1
    )
    report = {
        "decision": "PASS_V8C_FIXED_256_REAL_SEQUENCE_OVERFIT"
        if passed
        else "FAIL_V8C_FIXED_256_REAL_SEQUENCE_OVERFIT",
        "signal_offset": selected_signal,
        "rows": 256,
        "dropout": 0.0,
        "optimizer": "AdamW",
        "learning_rate": 0.003,
        "updates": 1000,
        "history": history,
        "formal_checkpoint_created": False,
        "april_or_later_read": False,
    }
    print(json.dumps(report, ensure_ascii=False, sort_keys=True), flush=True)
    if not passed:
        raise RuntimeError(report["decision"])


if __name__ == "__main__":
    main()
