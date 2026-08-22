"""Three mandatory sanity checks for ``cross_sectional_alpha_v1``."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset, RandomSampler
from torch.utils.data._utils.collate import default_collate

from qlib.contrib.data.cross_sectional_alpha_v1.dataset import (
    CrossSectionalRawDataset,
    CrossSectionalScaledDataset,
)
from qlib.contrib.data.cross_sectional_alpha_v1.metrics import (
    cross_sectional_metrics,
    moving_block_lower_bound,
    point_metrics,
)
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file
from qlib.contrib.model.cross_sectional_alpha_v1 import TinyPatchTSTCrossSectional


ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = ROOT / "examples/cross_sectional_alpha_v1/sanity_contract.json"


class CrossSectionalSanityError(RuntimeError):
    pass


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_bytes(canonical_json(value))
    os.replace(temporary, path)


def _contract() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Path, Path]:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    if (
        contract.get("schema_version") != "cross_sectional_alpha_v1_sanity_contract_v1"
        or contract["scope"].get("april_or_later_read") is not False
        or contract["authority"].get("checkpoint_promotion") is not False
    ):
        raise CrossSectionalSanityError("sanity contract drift")
    config_path = ROOT / contract["config"]
    scaler_path = ROOT / contract["train_scalers"]
    if sha256_file(config_path) != contract["config_sha256"]:
        raise CrossSectionalSanityError("config byte drift")
    if sha256_file(scaler_path) != contract["train_scalers_sha256"]:
        raise CrossSectionalSanityError("scaler byte drift")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    scalers = json.loads(scaler_path.read_text(encoding="utf-8"))
    output = ROOT / config["roots"]["artifact_root"] / "sanity"
    return contract, config, scalers, config_path, output


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _raw(config_path: Path, segment: tuple[str, str]) -> CrossSectionalRawDataset:
    return CrossSectionalRawDataset(
        config_path=config_path,
        start=segment[0],
        end=segment[1],
        horizon=120,
        cache_capacity=8,
    )


def _time_stratified_indices(dataset: CrossSectionalRawDataset, count: int, seed: int) -> np.ndarray:
    order = np.argsort(dataset.ends, kind="stable")
    chunks = np.array_split(order, count)
    rng = np.random.default_rng(seed)
    selected = np.asarray([chunk[rng.integers(0, len(chunk))] for chunk in chunks], dtype=np.int64)
    if len(np.unique(selected)) != count:
        raise CrossSectionalSanityError("time-stratified sample duplicated an index")
    return selected


def _source_record_map() -> dict[str, dict[str, Any]]:
    manifest_path = ROOT / "data/absolute_return_direct_v1/source/minute_snapshot/_source_identity_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("decision") != "PASS_V1_MINUTE_SOURCE_CONSTRUCTED":
        raise CrossSectionalSanityError("minute source identity is not accepted")
    return {
        Path(item["relative_path"]).stem: item
        for item in manifest["files"]
        if item.get("roles") == ["one_minute_OHLCVA_bars"]
    }


def run_label_recomputation() -> Path:
    contract, _, _, config_path, output = _contract()
    spec = contract["label_recomputation"]
    dataset = _raw(config_path, tuple(contract["scope"]["train"]))
    indices = _time_stratified_indices(dataset, int(spec["rows"]), int(spec["seed"]))
    provider_calendar = dataset.provider.calendar.tz_localize(None)
    candidates = []
    for index in indices:
        position = int(dataset.symbol_positions[index])
        end = int(dataset.ends[index])
        candidates.append(
            {
                "dataset_index": int(index),
                "symbol_position": position,
                "instrument": dataset.provider.symbols[position],
                "signal_time": str(provider_calendar[end]),
                "provider_label": float(dataset.provider.array(position, "label_return_120")[end]),
                "pool_center": float(dataset.overlay.label_pool_median[120][end]),
                "dataset_relative_target": float(dataset[int(index)]["target"]),
            }
        )
    records = _source_record_map()
    label_manifests = list(
        (ROOT / "artifacts/absolute_return_direct_v1/stages/labels").glob(
            "authorization-*/_c3_label_manifest.json"
        )
    )
    if len(label_manifests) != 1:
        raise CrossSectionalSanityError("accepted label store is ambiguous")
    label_manifest = json.loads(label_manifests[0].read_text(encoding="utf-8"))
    if label_manifest.get("decision") != "PASS_C3_B_LABEL_AND_SAMPLE_CATALOG":
        raise CrossSectionalSanityError("accepted label store is not PASS")
    label_root = label_manifests[0].parent
    audited: list[dict[str, Any]] = []
    for symbol, group in pd.DataFrame(candidates).groupby("instrument", sort=True):
        source = records[symbol]
        source_path = (
            ROOT
            / "data/absolute_return_direct_v1/source/minute_snapshot/stock_1min"
            / f"{symbol}.parquet"
        )
        if sha256_file(source_path) != source["sha256"]:
            raise CrossSectionalSanityError(f"raw minute source drift: {symbol}")
        bars = pq.read_table(source_path, columns=["trade_time", "vol", "amount"]).to_pandas()
        if "trade_time" not in bars.columns:
            bars = bars.reset_index()
        bars["trade_time"] = pd.to_datetime(bars["trade_time"])
        bars = bars.set_index("trade_time")
        sample_path = label_root / "samples" / f"{symbol}.parquet"
        record = next(
            (item for item in label_manifest["files"] if item["path"] == f"samples/{symbol}.parquet"),
            None,
        )
        if record is None or sha256_file(sample_path) != record["sha256"]:
            raise CrossSectionalSanityError(f"accepted sample identity drift: {symbol}")
        samples = pq.read_table(
            sample_path,
            columns=["signal_time", "entry_window_end", "target_window_end_vwap1_120m"],
        ).to_pandas()
        samples["key"] = (
            pd.to_datetime(samples["signal_time"], utc=True)
            .dt.tz_convert("Asia/Shanghai")
            .dt.tz_localize(None)
        )
        samples = samples.set_index("key")
        for item in group.to_dict("records"):
            sample = samples.loc[pd.Timestamp(item["signal_time"])]
            entry_time = pd.Timestamp(sample["entry_window_end"]).tz_localize(None)
            exit_time = pd.Timestamp(sample["target_window_end_vwap1_120m"]).tz_localize(None)
            entry = bars.loc[entry_time]
            exit_ = bars.loc[exit_time]
            entry_vwap = float(entry["amount"]) / float(entry["vol"])
            exit_vwap = float(exit_["amount"]) / float(exit_["vol"])
            recomputed = np.float32(exit_vwap / entry_vwap - 1.0)
            provider = np.float32(item["provider_label"])
            center = np.float32(item["pool_center"])
            relative = np.float32(provider - center)
            dataset_relative = np.float32(item["dataset_relative_target"])
            audited.append(
                item
                | {
                    "entry_time": str(entry_time),
                    "exit_time": str(exit_time),
                    "recomputed_label": float(recomputed),
                    "absolute_float32_bit_exact": bool(recomputed.view(np.uint32) == provider.view(np.uint32)),
                    "relative_float32_bit_exact": bool(relative.view(np.uint32) == dataset_relative.view(np.uint32)),
                }
            )
    frame = pd.DataFrame(audited).sort_values(["signal_time", "instrument"])
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "label_recomputation_rows.csv", index=False)
    passed = bool(
        len(frame) == int(spec["rows"])
        and frame["absolute_float32_bit_exact"].all()
        and frame["relative_float32_bit_exact"].all()
    )
    result = {
        "schema_version": "cross_sectional_alpha_v1_label_recomputation_v1",
        "decision": "PASS_LABEL_RECOMPUTATION" if passed else "FAIL_LABEL_RECOMPUTATION",
        "rows": len(frame),
        "absolute_bit_exact_rows": int(frame["absolute_float32_bit_exact"].sum()),
        "relative_bit_exact_rows": int(frame["relative_float32_bit_exact"].sum()),
        "RANSAC_used": False,
        "contract_sha256": sha256_file(CONTRACT_PATH),
        "april_or_later_read": False,
    }
    _atomic_json(output / "label_recomputation_result.json", result)
    return output / "label_recomputation_result.json"


class _MaterializedDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, items: list[dict[str, torch.Tensor]]) -> None:
        self.tensors = default_collate(items)

    def __len__(self) -> int:
        return int(next(iter(self.tensors.values())).shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {name: value[index] for name, value in self.tensors.items()}


def _model_inputs(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    names = (
        "values",
        "available",
        "missing",
        "padding",
        "minute_index",
        "session_index",
        "slow_values",
        "slow_available",
        "industry_id",
    )
    return {name: batch[name].to(device, non_blocking=True) for name in names}


@torch.no_grad()
def _fixed_loss(model: TinyPatchTSTCrossSectional, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total, rows = 0.0, 0
    for batch in loader:
        prediction = model(**_model_inputs(batch, device)).squeeze(1).float()
        target = batch["target"].to(device).float()
        total += float(functional.huber_loss(prediction, target, delta=1.0, reduction="sum"))
        rows += len(target)
    return total / rows


def run_small_overfit() -> Path:
    contract, config, scalers, config_path, output = _contract()
    spec = contract["small_sample_overfit"]
    if not torch.cuda.is_available():
        raise CrossSectionalSanityError("small overfit requires CUDA")
    seed = int(spec["seed"])
    _seed(seed)
    raw = _raw(config_path, tuple(contract["scope"]["train"]))
    scaled = CrossSectionalScaledDataset(raw, scalers)
    selected = _time_stratified_indices(raw, int(spec["samples"]), seed)
    subset = _MaterializedDataset([scaled[int(index)] for index in selected])
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        subset,
        batch_size=int(spec["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    fixed_loader = DataLoader(subset, batch_size=int(spec["batch_size"]), shuffle=False, num_workers=0)
    device = torch.device("cuda", 0)
    vocab = int(raw.provider.catalog["coverage"]["industry_vocabulary"])
    model = TinyPatchTSTCrossSectional(
        industry_vocab_size=vocab, horizons=(120,), dropout=float(spec["dropout"])
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(spec["learning_rate"]), weight_decay=float(spec["weight_decay"])
    )
    initial = _fixed_loss(model, fixed_loader, device)
    curve = [{"global_step": 0, "mean_standardized_huber": initial}]
    step = 0
    started = time.time()
    while step < int(spec["maximum_steps"]):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(**_model_inputs(batch, device)).squeeze(1).float()
            target = batch["target"].to(device).float()
            loss = functional.huber_loss(prediction, target, delta=1.0)
            loss.backward()
            optimizer.step()
            step += 1
            if step % int(spec["evaluation_interval_steps"]) == 0:
                fixed = _fixed_loss(model, fixed_loader, device)
                curve.append({"global_step": step, "mean_standardized_huber": fixed})
                if fixed <= float(spec["pass_mean_standardized_huber_lte"]):
                    step = int(spec["maximum_steps"])
                    break
            if step >= int(spec["maximum_steps"]):
                break
    passed = curve[-1]["mean_standardized_huber"] <= float(spec["pass_mean_standardized_huber_lte"])
    output.mkdir(parents=True, exist_ok=True)
    _atomic_json(output / "small_overfit_curve.json", curve)
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot([item["global_step"] for item in curve], [item["mean_standardized_huber"] for item in curve], marker="o")
    axis.axhline(float(spec["pass_mean_standardized_huber_lte"]), color="tab:red", linestyle="--")
    axis.set_yscale("log")
    axis.set_xlabel("optimizer step")
    axis.set_ylabel("fixed-512 standardized Huber")
    axis.set_title("Cross-sectional small-sample memorization")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output / "SMALL_SAMPLE_OVERFIT_CURVE.png", dpi=180)
    plt.close(figure)
    result = {
        "schema_version": "cross_sectional_alpha_v1_small_overfit_v1",
        "decision": "PASS_SMALL_SAMPLE_OVERFIT" if passed else "FAIL_SMALL_SAMPLE_OVERFIT",
        "samples": len(subset),
        "initial_mean_standardized_huber": initial,
        "final_mean_standardized_huber": curve[-1]["mean_standardized_huber"],
        "steps_executed": curve[-1]["global_step"],
        "dropout": 0.0,
        "runtime_seconds": time.time() - started,
        "contract_sha256": sha256_file(CONTRACT_PATH),
        "april_or_later_read": False,
    }
    _atomic_json(output / "small_overfit_result.json", result)
    return output / "small_overfit_result.json"


class _ShuffledDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, base: CrossSectionalScaledDataset, replacement: np.ndarray) -> None:
        self.base, self.replacement = base, replacement

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.base[index]
        return item | {"target": torch.tensor(self.replacement[index], dtype=torch.float32)}


def _target_cache(raw: CrossSectionalRawDataset, scalers: dict[str, Any], output: Path) -> np.ndarray:
    path = output / "train_targets_standardized.npy"
    identity = output / "train_targets_standardized.json"
    if path.is_file() and identity.is_file():
        record = json.loads(identity.read_text(encoding="utf-8"))
        if record.get("reference_sha256") != raw.reference_sha256 or sha256_file(path) != record.get("sha256"):
            raise CrossSectionalSanityError("shuffled target cache drift")
        return np.load(path, mmap_mode="r")
    values = np.empty(len(raw), dtype=np.float32)
    positions = raw.symbol_positions
    boundaries = np.r_[0, np.flatnonzero(np.diff(positions)) + 1, len(positions)]
    stats = scalers["target"]
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        position = int(positions[left])
        ends = raw.ends[left:right]
        arrays = raw._arrays(position)
        absolute = np.asarray(arrays["label_return_120"][ends], dtype=np.float64)
        center = np.asarray(raw.overlay.label_pool_median[120][ends], dtype=np.float64)
        values[left:right] = ((absolute - center - float(stats["median"])) / float(stats["iqr"])).astype(np.float32)
    output.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npy.partial")
    with temporary.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    os.replace(temporary, path)
    _atomic_json(
        identity,
        {
            "reference_sha256": raw.reference_sha256,
            "rows": len(values),
            "sha256": sha256_file(path),
        },
    )
    return np.load(path, mmap_mode="r")


@torch.no_grad()
def _evaluate_random_control(
    model: TinyPatchTSTCrossSectional,
    loader: DataLoader,
    raw: CrossSectionalRawDataset,
    scalers: dict[str, Any],
    device: torch.device,
    contract: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    model.eval()
    prediction_parts, target_parts, raw_parts, calendar_parts = [], [], [], []
    stats = scalers["target"]
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(**_model_inputs(batch, device)).squeeze(1).float().cpu().numpy()
        prediction = prediction * float(stats["iqr"]) + float(stats["median"])
        prediction_parts.append(prediction.astype(np.float32))
        target_parts.append(batch["target"].numpy() * float(stats["iqr"]) + float(stats["median"]))
        raw_parts.append(batch["raw_target"].numpy())
        calendar_parts.append(batch["calendar_index"].numpy())
    prediction = np.concatenate(prediction_parts)
    target = np.concatenate(target_parts)
    absolute = np.concatenate(raw_parts)
    calendar = np.concatenate(calendar_parts).astype(np.int64)
    dates = raw.provider.calendar[calendar].normalize().strftime("%Y-%m-%d")
    frame = pd.DataFrame(
        {
            "calendar_index": calendar,
            "date": dates,
            "prediction": prediction,
            "target": target,
            "raw_target": absolute,
        }
    )
    cross, _, daily = cross_sectional_metrics(
        frame,
        block_length=int(contract["shuffled_label"]["day_block_bootstrap"]["block_length_sessions"]),
        bootstrap_replicates=int(contract["shuffled_label"]["day_block_bootstrap"]["replicates"]),
        bootstrap_seed=seed,
    )
    point = point_metrics(target, prediction)
    upper = None
    if cross["daily_rank_ic"] is not None:
        upper = -moving_block_lower_bound(
            -daily["rank_ic"].to_numpy(dtype=np.float64),
            block_length=int(contract["shuffled_label"]["day_block_bootstrap"]["block_length_sessions"]),
            replicates=int(contract["shuffled_label"]["day_block_bootstrap"]["replicates"]),
            seed=seed + 1,
        )
    return {"point": point, "cross_sectional": cross, "daily_rank_ic_upper_95": upper}, daily


def run_shuffle(seed: int) -> Path:
    contract, config, scalers, config_path, output = _contract()
    spec = contract["shuffled_label"]
    if seed not in spec["seeds"] or not torch.cuda.is_available():
        raise CrossSectionalSanityError("unregistered seed or CUDA absent")
    _seed(seed)
    raw_train = _raw(config_path, tuple(contract["scope"]["train"]))
    raw_valid = _raw(config_path, tuple(contract["scope"]["valid"]))
    train = CrossSectionalScaledDataset(raw_train, scalers)
    valid = CrossSectionalScaledDataset(raw_valid, scalers)
    targets = _target_cache(raw_train, scalers, output)
    rng = np.random.default_rng(seed)
    replacement = np.asarray(targets)[rng.permutation(len(targets))]
    shuffled = _ShuffledDataset(train, replacement)
    samples = int(spec["training_steps"]) * int(spec["batch_size"])
    sampler = RandomSampler(
        shuffled,
        replacement=True,
        num_samples=samples,
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(
        shuffled,
        batch_size=int(spec["batch_size"]),
        sampler=sampler,
        num_workers=int(spec["workers"]),
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    valid_loader = DataLoader(
        valid,
        batch_size=int(spec["valid_batch_size"]),
        shuffle=False,
        num_workers=int(spec["workers"]),
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    vocab = int(raw_train.provider.catalog["coverage"]["industry_vocabulary"])
    model = TinyPatchTSTCrossSectional(industry_vocab_size=vocab, horizons=(120,)).to(device)
    started = time.time()
    initialization, init_daily = _evaluate_random_control(
        model, valid_loader, raw_valid, scalers, device, contract, seed + 1000
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(spec["learning_rate"]), weight_decay=float(spec["weight_decay"])
    )
    curve = []
    model.train()
    for step, batch in enumerate(train_loader, start=1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(**_model_inputs(batch, device)).squeeze(1).float()
            target = batch["target"].to(device).float()
            loss = functional.huber_loss(prediction, target, delta=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0:
            curve.append({"global_step": step, "train_shuffled_standardized_huber": float(loss.detach().cpu())})
    trained, trained_daily = _evaluate_random_control(
        model, valid_loader, raw_valid, scalers, device, contract, seed + 2000
    )
    seed_root = output / "shuffled_label" / f"seed_{seed}"
    seed_root.mkdir(parents=True, exist_ok=True)
    init_daily.to_csv(seed_root / "initialization_daily.csv", index=False)
    trained_daily.to_csv(seed_root / "trained_daily.csv", index=False)
    _atomic_json(seed_root / "train_curve.json", curve)
    result = {
        "schema_version": "cross_sectional_alpha_v1_shuffled_seed_v1",
        "decision": "SHUFFLED_SEED_COMPLETE_PENDING_AGGREGATION",
        "seed": seed,
        "initialization_only": initialization,
        "trained_shuffled": trained,
        "training_steps": int(spec["training_steps"]),
        "full_fixed_valid_rows": len(valid),
        "runtime_seconds": time.time() - started,
        "contract_sha256": sha256_file(CONTRACT_PATH),
        "april_or_later_read": False,
    }
    _atomic_json(seed_root / "result.json", result)
    return seed_root / "result.json"


def aggregate() -> Path:
    contract, config, _, _, output = _contract()
    label = json.loads((output / "label_recomputation_result.json").read_text(encoding="utf-8"))
    overfit = json.loads((output / "small_overfit_result.json").read_text(encoding="utf-8"))
    seeds = []
    trained_daily_values = []
    repeat_directions = []
    for seed in contract["shuffled_label"]["seeds"]:
        result = json.loads((output / "shuffled_label" / f"seed_{seed}" / "result.json").read_text(encoding="utf-8"))
        seeds.append(result)
        cross = result["trained_shuffled"]["cross_sectional"]
        lower = cross["daily_rank_ic_block_lower_95"]
        upper = result["trained_shuffled"]["daily_rank_ic_upper_95"]
        direction = 1 if lower is not None and lower > 0 else -1 if upper is not None and upper < 0 else 0
        repeat_directions.append(direction)
        trained_daily_values.extend(
            pd.read_csv(output / "shuffled_label" / f"seed_{seed}" / "trained_daily.csv")["rank_ic"].dropna().tolist()
        )
    positive = repeat_directions.count(1)
    negative = repeat_directions.count(-1)
    values = np.asarray(trained_daily_values, dtype=np.float64)
    rng = np.random.default_rng(20260822)
    boot = np.asarray(
        [rng.choice(values, size=len(values), replace=True).mean() for _ in range(5000)],
        dtype=np.float64,
    )
    cross_seed_interval = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    cross_seed_direction = 1 if cross_seed_interval[0] > 0 else -1 if cross_seed_interval[1] < 0 else 0
    leakage = (positive >= 3 and cross_seed_direction == 1) or (negative >= 3 and cross_seed_direction == -1)
    sanity_pass = (
        label["decision"] == "PASS_LABEL_RECOMPUTATION"
        and overfit["decision"] == "PASS_SMALL_SAMPLE_OVERFIT"
        and not leakage
    )
    manifest = {
        "schema_version": "cross_sectional_alpha_v1_sanity_manifest_v1",
        "decision": "PASS_ALL_SANITY_CHECKS" if sanity_pass else "FAIL_ONE_OR_MORE_SANITY_CHECKS",
        "label_recomputation": label,
        "small_sample_overfit": overfit,
        "shuffled_label": {
            "seed_results": seeds,
            "individual_positive_exclusions": positive,
            "individual_negative_exclusions": negative,
            "cross_seed_daily_rank_ic_95_interval": cross_seed_interval,
            "cross_seed_direction": cross_seed_direction,
            "repeatable_leakage_pattern": leakage,
            "decision": "FAIL_REPEATABLE_LEAKAGE_PATTERN" if leakage else "PASS_NO_REPEATABLE_LEAKAGE_PATTERN",
        },
        "contract_sha256": sha256_file(CONTRACT_PATH),
        "april_or_later_read": False,
        "checkpoint_promoted": False,
    }
    _atomic_json(output / "manifest.json", manifest)
    document = ROOT / config["roots"]["documentation_root"] / "SANITY_CHECK_REPORT.md"
    lines = [
        "# Cross-sectional Alpha V1 Sanity Check Report",
        "",
        f"Decision: `{manifest['decision']}`",
        "",
        f"- Label recomputation: `{label['decision']}`, absolute {label['absolute_bit_exact_rows']}/{label['rows']} and relative {label['relative_bit_exact_rows']}/{label['rows']} float32 bit-exact.",
        f"- Fixed-512 memorization: `{overfit['decision']}`, Huber {overfit['initial_mean_standardized_huber']:.6g} → {overfit['final_mean_standardized_huber']:.6g}.",
        f"- Shuffled-label: `{manifest['shuffled_label']['decision']}`; positive/negative individual exclusions={positive}/{negative}, cross-seed 95% interval={cross_seed_interval}.",
        "",
        "No data at or after 2026-04-01 were read. Sanity checkpoints are never promoted.",
        "",
    ]
    document.parent.mkdir(parents=True, exist_ok=True)
    document.write_text("\n".join(lines), encoding="utf-8")
    return output / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("label", "overfit", "shuffle", "aggregate"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.mode == "label":
        path = run_label_recomputation()
    elif args.mode == "overfit":
        path = run_small_overfit()
    elif args.mode == "shuffle":
        if args.seed is None:
            raise CrossSectionalSanityError("--seed is required")
        path = run_shuffle(args.seed)
    else:
        path = aggregate()
    print(path)


if __name__ == "__main__":
    main()
