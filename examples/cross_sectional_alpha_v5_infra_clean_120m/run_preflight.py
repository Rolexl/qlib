#!/usr/bin/env python3
"""Fail-closed data, population, loader and V2-topology preflight for V5."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.dataset import (
    V5RawDataset,
    V5ScaledDataset,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.provider import (
    sha256_file,
)
from qlib.contrib.model.cross_sectional_alpha_v5_execution import (
    atomic_json,
    build_v5_core_model,
    implementation_code_identity,
    load_formal_config,
    make_train_loader,
    reset_loader_generator,
    reuse_or_reject_gate_output,
    segment_bounds,
    validate_outcome_audit,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"


def main() -> None:
    config = load_formal_config(CONFIG)
    if config.get("contract_state") != "FROZEN_FOR_EXECUTION":
        raise RuntimeError("V5 formal data identities remain pending")
    if config["authority"].get("preflight") is not True:
        raise RuntimeError("V5 preflight authority absent")
    root = Path(config["roots"]["project_root"])
    _, implementation_digest = implementation_code_identity(config, root)
    config_sha = sha256_file(CONFIG)
    output = root / config["roots"]["artifact_root"] / "preflight"
    existing = reuse_or_reject_gate_output(
        output,
        config_sha256=config_sha,
        implementation_code_identity_sha256=implementation_digest,
        terminal_decisions=("PASS_V5_FORMAL_PREFLIGHT",),
    )
    if existing is not None:
        print(json.dumps(existing, ensure_ascii=False, indent=2))
        return
    audit_spec = config["sanity"]["outcome_audit_manifest"]
    immutable = config["immutable_data_inputs"]
    materialization_config = json.loads(
        (root / immutable["materialization_config"]["path"]).read_text(
            encoding="utf-8"
        )
    )
    audit_path, _ = validate_outcome_audit(
        root, audit_spec, materialization_config=materialization_config
    )
    materialization = json.loads(
        (root / immutable["materialization_manifest"]["path"]).read_text(
            encoding="utf-8"
        )
    )
    preparation = json.loads(
        (root / immutable["preparation_manifest"]["path"]).read_text(encoding="utf-8")
    )
    scalers_path = root / immutable["train_scalers"]["path"]
    scalers = json.loads(scalers_path.read_text(encoding="utf-8"))
    if (
        materialization.get("decision")
        != "PASS_V5_FULL_POPULATION_SOURCE_V2_MATERIALIZATION"
        or materialization.get("scalers_reused") is not False
        or preparation.get("decision") != "PASS_V5_FRESH_TRAIN_ONLY_SCALERS"
        or scalers.get("schema_version") != "cross_sectional_alpha_v5_train_scalers_v1"
        or scalers.get("prior_scaler_reused") is not False
    ):
        raise RuntimeError("V5 materialization/preparation gate failed")
    periods = segment_bounds(config)
    raw = V5RawDataset(
        config_path=CONFIG,
        start=periods["train"][0],
        end=periods["train"][1],
        cache_capacity=int(config["training"]["provider_symbol_cache_capacity"]),
    )
    data = V5ScaledDataset(raw, scalers)
    workers = max(2, int(config["runtime_profile"]["minimum_workers_per_rank"]))
    sampler, loader = make_train_loader(
        data,
        world_size=8,
        rank=0,
        seed=int(config["training"]["seed"]),
        workers=workers,
        prefetch_factor=int(config["training"]["prefetch_factor"]),
    )
    reset_loader_generator(loader)
    batch = next(iter(loader))
    signals = torch.unique(batch["calendar_index"])
    if len(signals) != 1:
        raise RuntimeError("real DataLoader returned more than one logical signal")
    signal = int(signals.item())
    global_rows = int((raw.ends == signal).sum())
    expected_local = len(np.arange(global_rows)[0::8])
    if len(batch["target"]) != expected_local or not bool(
        batch["signal_population_member"].all()
    ):
        raise RuntimeError("real full-signal DataLoader shard drift")
    if not bool(torch.isfinite(batch["values"]).all()) or not bool(
        torch.isfinite(batch["slow_values"]).all()
    ):
        raise RuntimeError("scaled V5 model input is non-finite")
    vocabulary = int(raw.provider.catalog["coverage"]["industry_vocabulary"])
    model = build_v5_core_model(config, industry_vocab_size=vocabulary)
    if model.parameter_count <= 0 or model.industry_vocab_size != vocabulary:
        raise RuntimeError("V5 core topology construction failed")
    cells = raw.references.groupby("signal_offset", sort=False).agg(
        rows=("symbol_position", "size"), observed=("target_observed", "sum")
    )
    zero_signals = cells.index[cells["observed"].eq(0)]
    zero_rows = raw.references.loc[
        raw.references["signal_offset"].isin(zero_signals)
    ]
    expected_zero = config["population"]["zero_supervision_signal_contract"]
    state_counts = {
        str(name): int(count)
        for name, count in zero_rows["execution_state"]
        .astype(str)
        .value_counts()
        .items()
    }
    cell_has_entry_missing = zero_rows.groupby(
        "signal_offset", sort=False, observed=True
    )["execution_state"].apply(
        lambda value: value.astype(str)
        .str.contains("ENTRY_MISSING_OR_INVALID", regex=False)
        .any()
    )
    if (
        int(cells["rows"].min()) < 8
        or len(zero_signals) != int(expected_zero["train"])
        or set(zero_rows["minute_slot"].astype(int))
        != {int(expected_zero["minute_slot"])}
        or not bool(cell_has_entry_missing.all())
        or state_counts != expected_zero["execution_state_row_counts"]["train"]
        or raw.references["target_offset"]
        .ge(raw.provider.calendar.searchsorted(np.datetime64(periods["train"][1])))
        .any()
    ):
        raise RuntimeError("V5 Train signal population/maturity drift")
    manifest = {
        "schema_version": "cross_sectional_alpha_v5_preflight_manifest_v1",
        "experiment_id": config["experiment_id"],
        "decision": "PASS_V5_FORMAL_PREFLIGHT",
        "config_sha256": config_sha,
        "implementation_code_identity_sha256": implementation_digest,
        "outcome_audit_manifest_sha256": sha256_file(audit_path),
        "materialization_manifest_sha256": immutable["materialization_manifest"][
            "sha256"
        ],
        "preparation_manifest_sha256": immutable["preparation_manifest"]["sha256"],
        "train_scalers_sha256": immutable["train_scalers"]["sha256"],
        "train_reference_sha256": raw.reference_sha256,
        "train_outcome_sha256": raw.outcome_sha256,
        "train_population_rows": len(raw),
        "train_observed_rows": int(raw.target_observed.sum()),
        "train_logical_signals": len(cells),
        "minimum_signal_population_rows": int(cells["rows"].min()),
        "minimum_signal_observed_rows": int(cells["observed"].min()),
        "zero_supervision_signals": len(zero_signals),
        "zero_supervision_minute_slot": int(expected_zero["minute_slot"]),
        "zero_supervision_reason": expected_zero["reason"],
        "zero_supervision_execution_state_row_counts": state_counts,
        "real_dataloader_workers": workers,
        "real_dataloader_signal": signal,
        "real_dataloader_global_rows": global_rows,
        "real_dataloader_rank0_rows": len(batch["target"]),
        "sampler_population_sha256": sampler.population_sha256,
        "model_identity": config["model"]["identity"],
        "model_parameter_count": model.parameter_count,
        "v3_features_used": False,
        "model_training_executed": False,
        "april_or_later_read": False,
        "refit_strategy_backtest_trading_remote_push_executed": False,
    }
    atomic_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
