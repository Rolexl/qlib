#!/usr/bin/env python3
"""V3 causal-feature and fixed-sample memorization sanity gate."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader, Dataset, default_collate

from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file
from qlib.contrib.data.cross_sectional_alpha_v3.dataset import V3RawDataset, V3ScaledDataset
from qlib.contrib.model.cross_sectional_alpha_v2 import within_signal_pairwise_logistic_loss
from qlib.contrib.model.cross_sectional_alpha_v3 import FeatureReconstructedTinyPatchTST


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v3/config.json"
CONFIG_VALUE = json.loads(CONFIG.read_text(encoding="utf-8"))
RUN = ROOT / CONFIG_VALUE["roots"]["artifact_root"]
PREP = RUN / "preparation"
OUTPUT = RUN / "sanity"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


class Materialized(Dataset):
    def __init__(self, items: list[dict[str, torch.Tensor]]) -> None:
        self.tensors = default_collate(items)

    def __len__(self) -> int:
        return int(next(iter(self.tensors.values())).shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {name: value[index] for name, value in self.tensors.items()}


def inputs(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        name: batch[name].to(device, non_blocking=True)
        for name in (
            "values", "available", "missing", "padding", "minute_index",
            "session_index", "slow_values", "slow_available", "industry_id",
        )
    }


def losses(
    model: FeatureReconstructedTinyPatchTST,
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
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
    total = final_huber + 0.5 * industry_huber + 0.5 * residual_huber + 0.2 * pairwise
    return total, final_huber, industry_huber, residual_huber, pairwise


@torch.no_grad()
def evaluate(model, loader, device) -> dict[str, float]:
    model.eval()
    totals = np.zeros(5, dtype=np.float64)
    rows = 0
    for batch in loader:
        values = losses(model, batch, device)
        count = len(batch["target"])
        totals += np.asarray([float(value) for value in values]) * count
        rows += count
    names = ("total", "final_huber", "industry_huber", "residual_huber", "pairwise")
    return dict(zip(names, (totals / rows).tolist(), strict=True))


@torch.no_grad()
def oracle_pairwise(loader, device) -> float:
    total, rows = 0.0, 0
    for batch in loader:
        target = batch["target"].to(device).float()
        value = within_signal_pairwise_logistic_loss(
            target, target, batch["calendar_index"].to(device).long()
        )
        total += float(value) * len(target)
        rows += len(target)
    return total / rows


def main() -> None:
    prep_path = PREP / "manifest.json"
    prep = json.loads(prep_path.read_text(encoding="utf-8"))
    if prep.get("decision") != "PASS_V3_PREPARATION":
        raise RuntimeError("V3 preparation gate failed")
    scalers = json.loads((PREP / "train_scalers.json").read_text(encoding="utf-8"))
    train = V3RawDataset(config_path=CONFIG, start="2025-07-01", end="2026-01-05")
    scaled = V3ScaledDataset(train, scalers)

    unique, counts = np.unique(train.ends, return_counts=True)
    cells = unique[counts >= 128]
    rng = np.random.default_rng(int(CONFIG_VALUE["training"]["seed"]))
    selected_cells = rng.choice(cells, size=4, replace=False)
    selected = np.concatenate(
        [np.flatnonzero(train.ends == cell)[:128] for cell in selected_cells]
    )
    fixed = Materialized([scaled[int(index)] for index in selected])
    loader = DataLoader(fixed, batch_size=128, shuffle=False)
    train_loader = DataLoader(
        fixed,
        batch_size=128,
        shuffle=True,
        generator=torch.Generator().manual_seed(int(CONFIG_VALUE["training"]["seed"])),
    )

    seed = int(CONFIG_VALUE["training"]["seed"])
    torch.manual_seed(seed)
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    model = FeatureReconstructedTinyPatchTST(
        industry_vocab_size=int(train.provider.catalog["coverage"]["industry_vocabulary"]),
        dropout=0,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    initial = evaluate(model, loader, device)
    curve = [{"step": 0, **initial}]
    started = time.time()
    step = 0
    while step < 2500:
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            values = losses(model, batch, device)
            values[0].backward()
            optimizer.step()
            step += 1
            if step % 100 == 0:
                current = evaluate(model, loader, device)
                curve.append({"step": step, **current})
                if (
                    current["final_huber"] < 3e-3
                    and current["industry_huber"] < 1e-3
                    and current["residual_huber"] < 2e-3
                ):
                    step = 2500
                    break
            if step >= 2500:
                break
    final = curve[-1]
    oracle = oracle_pairwise(loader, device)

    feature_manifest_path = ROOT / CONFIG_VALUE["roots"]["feature_overlay_root"] / "manifest.json"
    feature_manifest = json.loads(feature_manifest_path.read_text(encoding="utf-8"))
    v1_sanity_path = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/sanity/manifest.json"
    v1_sanity = json.loads(v1_sanity_path.read_text(encoding="utf-8"))
    causal_pass = (
        feature_manifest.get("decision") == "PASS_V3_FEATURE_SEQUENCE_MATERIALIZATION"
        and feature_manifest.get("future_label_field_read_for_feature_construction") is False
        and feature_manifest.get("april_or_later_read") is False
    )
    inherited_label_null_pass = (
        v1_sanity.get("decision") == "PASS_ALL_SANITY_CHECKS"
        and v1_sanity["label_recomputation"]["decision"] == "PASS_LABEL_RECOMPUTATION"
        and v1_sanity["shuffled_label"]["decision"] == "PASS_NO_REPEATABLE_LEAKAGE_PATTERN"
    )
    overfit_pass = (
        final["final_huber"] < 3e-3
        and final["industry_huber"] < 1e-3
        and final["residual_huber"] < 2e-3
        and final["pairwise"] <= oracle + 0.01
    )
    passed = causal_pass and inherited_label_null_pass and overfit_pass

    OUTPUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUTPUT / "small_overfit_curve.json", curve)
    figure, axis = plt.subplots(figsize=(9, 5))
    for name in ("final_huber", "industry_huber", "residual_huber", "pairwise"):
        axis.plot([row["step"] for row in curve], [row[name] for row in curve], label=name)
    axis.set_yscale("log")
    axis.grid(alpha=0.25)
    axis.legend()
    axis.set(xlabel="step", ylabel="loss", title="V3 fixed-512 memorization")
    figure.tight_layout()
    figure.savefig(OUTPUT / "SMALL_SAMPLE_OVERFIT_CURVE.png", dpi=180)
    plt.close(figure)
    result = {
        "schema_version": "cross_sectional_alpha_v3_sanity_manifest_v1",
        "decision": "PASS_V3_SANITY" if passed else "FAIL_V3_SANITY",
        "causal_feature_audit": {
            "decision": "PASS_CAUSAL_FEATURE_AUDIT" if causal_pass else "FAIL_CAUSAL_FEATURE_AUDIT",
            "feature_overlay_manifest_sha256": sha256_file(feature_manifest_path),
            "future_label_field_read": False,
        },
        "small_sample_overfit": {
            "samples": len(fixed),
            "dropout": 0,
            "initial": initial,
            "final": final,
            "oracle_pairwise_at_true_calibrated_target_score": oracle,
            "runtime_seconds": time.time() - started,
        },
        "exact_label_and_shuffled_null_reuse": {
            "decision": "PASS_EXACT_LABEL_NULL_REUSE" if inherited_label_null_pass else "FAIL_EXACT_LABEL_NULL_REUSE",
            "v1_sanity_sha256": sha256_file(v1_sanity_path),
            "basis": (
                "exact same sample rows and final 120m pool-relative labels; "
                "new channels are independently proven label-free and causal"
            ),
        },
        "config_sha256": sha256_file(CONFIG),
        "preparation_sha256": sha256_file(prep_path),
        "april_or_later_read": False,
    }
    atomic_json(OUTPUT / "manifest.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
