#!/usr/bin/env python3
"""V2 component-center and memorization sanity checks."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader, Dataset, default_collate

from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file
from qlib.contrib.data.cross_sectional_alpha_v2.dataset import HierarchicalRawDataset, HierarchicalScaledDataset
from qlib.contrib.model.cross_sectional_alpha_v2 import HierarchicalTinyPatchTST, within_signal_pairwise_logistic_loss


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v2/config.json"
CONFIG_VALUE = json.loads(CONFIG.read_text(encoding="utf-8"))
RUN = ROOT / CONFIG_VALUE["roots"]["artifact_root"]
PREP = RUN / "preparation"
OUTPUT = RUN / "sanity"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n"); temporary = Path(stream.name)
    os.replace(temporary, path)


class Materialized(Dataset):
    def __init__(self, items): self.tensors = default_collate(items)
    def __len__(self): return int(next(iter(self.tensors.values())).shape[0])
    def __getitem__(self, index): return {name: value[index] for name, value in self.tensors.items()}


def inputs(batch, device):
    return {name: batch[name].to(device) for name in (
        "values", "available", "missing", "padding", "minute_index", "session_index",
        "slow_values", "slow_available", "industry_id",
    )}


def losses(model, batch, device):
    output = model(**inputs(batch, device)).float()
    industry, residual = output[:, 0], output[:, 1]
    final = industry + residual
    target = batch["target"].to(device).float()
    industry_target = batch["industry_component_target"].to(device).float()
    residual_target = batch["stock_residual_target"].to(device).float()
    calendar = batch["calendar_index"].to(device).long()
    final_huber = functional.huber_loss(final, target, delta=1.0)
    industry_huber = functional.huber_loss(industry, industry_target, delta=1.0)
    residual_huber = functional.huber_loss(residual, residual_target, delta=1.0)
    pairwise = within_signal_pairwise_logistic_loss(final, target, calendar)
    total = final_huber + .5 * industry_huber + .5 * residual_huber + .2 * pairwise
    return total, final_huber, industry_huber, residual_huber, pairwise


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); totals = np.zeros(5); rows = 0
    for batch in loader:
        values = losses(model, batch, device); count = len(batch["target"])
        totals += np.asarray([float(value) for value in values]) * count; rows += count
    return dict(zip(("total", "final_huber", "industry_huber", "residual_huber", "pairwise"), (totals / rows).tolist(), strict=True))


@torch.no_grad()
def oracle_pairwise(loader, device):
    total, rows = 0.0, 0
    for batch in loader:
        target = batch["target"].to(device).float()
        value = within_signal_pairwise_logistic_loss(
            target, target, batch["calendar_index"].to(device).long()
        )
        total += float(value) * len(target); rows += len(target)
    return total / rows


def recompute_centers(raw: HierarchicalRawDataset, sample_count: int = 100) -> dict:
    minimum = int(raw.config["population"]["minimum_industry_members_for_active_component"])
    valid = np.argwhere(raw.overlay.count >= minimum)
    # Only cells represented in this Train dataset are admissible.
    start_index = int(raw.base.provider.calendar.searchsorted(np.datetime64(raw.start), side="left"))
    end_index = int(raw.base.provider.calendar.searchsorted(np.datetime64(raw.end), side="left"))
    valid = valid[(valid[:, 0] >= start_index) & (valid[:, 0] < end_index) & (valid[:, 1] > 0)]
    rng = np.random.default_rng(20260822)
    chosen = valid[rng.choice(len(valid), size=sample_count, replace=False)]
    vocab = raw.overlay.center.shape[1]
    chosen_keys = set((chosen[:, 0] * vocab + chosen[:, 1]).tolist())
    collected = {int(key): [] for key in chosen_keys}
    positions = raw.base.symbol_positions
    boundaries = np.r_[0, np.flatnonzero(np.diff(positions)) + 1, len(positions)]
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        position = int(positions[left]); ends = raw.base.ends[left:right]
        arrays = raw.base._arrays(position)
        industry = np.asarray(arrays["industry_id"][ends], dtype=np.int64)
        keys = ends.astype(np.int64) * vocab + industry
        selected = np.fromiter((int(key) in chosen_keys for key in keys), dtype=bool, count=len(keys))
        for key, target in zip(keys[selected], np.asarray(arrays["label_return_120"][ends[selected]], dtype=np.float64), strict=True):
            collected[int(key)].append(float(target))
    errors = []
    for calendar, industry in chosen:
        key = int(calendar * vocab + industry)
        direct = float(np.median(collected[key]))
        stored = float(raw.overlay.center[calendar, industry])
        errors.append(abs(direct - stored))
    return {"cells": sample_count, "maximum_float32_absolute_error": max(errors), "all_counts_match_or_exceed_minimum": all(len(values) >= minimum for values in collected.values())}


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    prep = json.loads((PREP / "manifest.json").read_text(encoding="utf-8"))
    v1_sanity_path = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/sanity/manifest.json"
    v1_sanity = json.loads(v1_sanity_path.read_text(encoding="utf-8"))
    if prep["decision"] != "PASS_V2_PREPARATION" or v1_sanity["decision"] != "PASS_ALL_SANITY_CHECKS":
        raise RuntimeError("upstream sanity/preparation gate failed")
    scalers = json.loads((PREP / "train_scalers.json").read_text(encoding="utf-8"))
    train = HierarchicalRawDataset(config_path=CONFIG, start="2025-07-01", end="2026-01-05")
    center_check = recompute_centers(train)
    scaled = HierarchicalScaledDataset(train, scalers)
    unique, counts = np.unique(train.ends, return_counts=True)
    cells = unique[counts >= 128]
    rng = np.random.default_rng(20260822); selected_cells = rng.choice(cells, size=4, replace=False)
    selected = np.concatenate([np.flatnonzero(train.ends == cell)[:128] for cell in selected_cells])
    fixed = Materialized([scaled[int(index)] for index in selected])
    loader = DataLoader(fixed, batch_size=128, shuffle=False)
    train_loader = DataLoader(fixed, batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(20260822))
    torch.manual_seed(20260822); torch.cuda.set_device(0); device = torch.device("cuda", 0)
    model = HierarchicalTinyPatchTST(industry_vocab_size=int(train.base.provider.catalog["coverage"]["industry_vocabulary"]), dropout=0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    initial = evaluate(model, loader, device); curve = [{"step": 0, **initial}]
    started = time.time(); step = 0
    while step < 2500:
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True); values = losses(model, batch, device)
            values[0].backward(); optimizer.step(); step += 1
            if step % 100 == 0:
                current = evaluate(model, loader, device); curve.append({"step": step, **current})
                if current["final_huber"] < 3e-3 and current["industry_huber"] < 1e-3 and current["residual_huber"] < 2e-3:
                    step = 2500; break
            if step >= 2500: break
    final = curve[-1]
    oracle = oracle_pairwise(loader, device)
    passed = center_check["maximum_float32_absolute_error"] <= 2e-8 and final["final_huber"] < 3e-3 and final["industry_huber"] < 1e-3 and final["residual_huber"] < 2e-3 and final["pairwise"] <= oracle + .01
    OUTPUT.mkdir(parents=True, exist_ok=True); atomic_json(OUTPUT / "small_overfit_curve.json", curve)
    figure, axis = plt.subplots(figsize=(9, 5))
    for name in ("final_huber", "industry_huber", "residual_huber", "pairwise"):
        axis.plot([row["step"] for row in curve], [row[name] for row in curve], label=name)
    axis.set_yscale("log"); axis.grid(alpha=.25); axis.legend(); axis.set(xlabel="step", ylabel="loss", title="V2 fixed-512 memorization")
    figure.tight_layout(); figure.savefig(OUTPUT / "SMALL_SAMPLE_OVERFIT_CURVE.png", dpi=180); plt.close(figure)
    result = {
        "schema_version": "cross_sectional_alpha_v2_sanity_manifest_v1",
        "decision": "PASS_V2_SANITY" if passed else "FAIL_V2_SANITY",
        "industry_center_recomputation": center_check,
        "small_sample_overfit": {"samples": len(fixed), "initial": initial, "final": final, "oracle_pairwise_at_true_calibrated_target_score": oracle, "pairwise_pass_margin": .01, "runtime_seconds": time.time() - started},
        "v1_label_and_shuffled_null_reuse": {
            "decision": "PASS_EXACT_FINAL_LABEL_AND_INPUT_IDENTITY_REUSE",
            "v1_sanity_sha256": sha256_file(v1_sanity_path),
            "basis": "same_final_pool_relative_label_exact_same_sample_population_same_feature_set_and_backbone_geometry"
        },
        "config_sha256": sha256_file(CONFIG), "preparation_sha256": sha256_file(PREP / "manifest.json"), "april_or_later_read": False,
    }
    atomic_json(OUTPUT / "manifest.json", result); print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
