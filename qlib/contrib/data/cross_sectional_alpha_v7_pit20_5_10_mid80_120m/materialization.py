"""Pool-dependent V7 materialization with fresh targets and causal overlays."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.materialization import compute_target_components
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c4_features_v1 import (
    SECTOR_FEATURES,
    STOCK_FEATURES,
    compute_sector_features_day_v1,
)
from .provider import V7HybridProvider, build_supplement


EXPERIMENT_ID = "cross_sectional_alpha_v7_pit20_5_10_mid80_120m"
DECISION = "PASS_V7_POOL_DEPENDENT_MATERIALIZATION"


class V7MaterializationError(RuntimeError):
    pass


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_npy(path: Path, value: np.ndarray) -> dict:
    np.save(path, value, allow_pickle=False)
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": _sha(path), "shape": list(value.shape), "dtype": str(value.dtype)}


def _write_parquet(path: Path, frame: pd.DataFrame) -> dict:
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, compression="zstd", row_group_size=250_000)
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": _sha(path), "rows": len(frame)}


def build(config_path: Path) -> Path:
    config_path = config_path.resolve(); root = config_path.parents[2]; config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("experiment_id") != EXPERIMENT_ID or config["scope"].get("april_or_later_read") is not False:
        raise V7MaterializationError("materialization contract drift")
    audit = root / config["roots"]["audit"]
    outcome_manifest = json.loads((audit / "outcome_manifest.json").read_text(encoding="utf-8"))
    if outcome_manifest.get("decision") != "PASS_V7_STAGE2_OUTCOME_AND_PURGE_AUDIT_READY_FOR_FEATURE_MATERIALIZATION":
        raise V7MaterializationError("outcome/purge gate absent")
    membership = pd.read_parquet(audit / "membership_daily.parquet")
    feature_membership = pd.read_parquet(audit / "provider_membership_daily.parquet")
    support_manifest = json.loads((audit / "feature_support_manifest.json").read_text(encoding="utf-8"))
    if support_manifest.get("decision") != "PASS_V7_CAUSAL_480M_FEATURE_SUPPORT_MEMBERSHIP":
        raise V7MaterializationError("causal 480m feature-support gate absent")
    symbols = sorted(feature_membership["instrument"].astype(str).unique())
    supplement = root / config["roots"]["supplement"]
    build_supplement(root=root, membership_path=audit / "provider_membership_daily.parquet", output_root=supplement, base_catalog_sha256=config["provider"]["base_catalog_sha256"])
    provider = V7HybridProvider(root=root, symbols=symbols, base_catalog_sha256=config["provider"]["base_catalog_sha256"], supplement_root=supplement)
    outcome = pd.read_parquet(audit / "population_outcomes_120m.parquet")
    outcome["signal_population_member"] = True
    outcome["period_mature"] = True
    outcome["turnover_mean_60_percent"] = outcome["turnover_mean_20_percent"]
    outcome["symbol_position"] = outcome["instrument"].astype(str).map(provider.symbol_to_position).astype(np.int32)
    outcome["target_observed"] = outcome["price_outcome_observed"].astype(bool)
    references = compute_target_components(outcome, minimum_pool_members=int(config["target"]["minimum_pool_members"]), minimum_industry_members=int(config["target"]["minimum_industry_members"]))
    references = references.sort_values(["signal_offset", "symbol_position"], kind="mergesort").reset_index(drop=True)

    sessions = pd.DatetimeIndex(provider.calendar.normalize().unique())
    starts = np.arange(0, len(provider.calendar), 240, dtype=np.int64)
    vocabulary = json.loads((provider.base.root / "industry_vocabulary.json").read_text(encoding="utf-8"))
    daily_industry = pd.read_parquet(root / "data/absolute_return_direct_v1/source/daily_industry/daily_industry.parquet", columns=["instrument", "session_date", "industry_code", "industry_known"])
    daily_industry["session_date"] = pd.to_datetime(daily_industry["session_date"]).dt.normalize()
    daily_industry["industry_id"] = [int(vocabulary.get(str(code), 0)) if bool(known) else 0 for code, known in zip(daily_industry["industry_code"], daily_industry["industry_known"], strict=True)]
    industry_by_session = daily_industry.pivot(index="instrument", columns="session_date", values="industry_id").reindex(index=provider.symbols, columns=sessions).fillna(0).to_numpy(dtype=np.int16)
    industry_known_by_session = industry_by_session > 0
    membership_sets = {pd.Timestamp(date): set(group["instrument"].astype(str)) for date, group in feature_membership.groupby("session_date", sort=True)}
    pool_sum = np.zeros(len(provider.calendar), dtype=np.float64); pool_positive = np.zeros(len(provider.calendar), dtype=np.int32); pool_count = np.zeros(len(provider.calendar), dtype=np.int32)
    legal = np.asarray(provider.base.array(0, "signal_legal") > .5)
    for position, symbol in enumerate(provider.symbols):
        value = np.asarray(provider.array(position, "stock_ret_1"), dtype=np.float64)
        available = provider.array(position, "stock_ret_1__available") > .5
        missing = provider.array(position, "stock_ret_1__data_missing") > .5
        member = np.zeros(len(provider.calendar), dtype=bool)
        for date, start in zip(sessions, starts, strict=True):
            if symbol in membership_sets.get(date, ()):
                member[start : start + 240] = True
        usable = member & legal & available & ~missing & np.isfinite(value)
        pool_sum[usable] += value[usable]; pool_positive[usable] += value[usable] > 0; pool_count[usable] += 1
    pool_mean = np.divide(pool_sum, pool_count, out=np.full(len(pool_sum), np.nan), where=pool_count >= 100).astype(np.float32)
    pool_breadth = np.divide(pool_positive, pool_count, out=np.full(len(pool_sum), np.nan), where=pool_count >= 100).astype(np.float32)

    # Recompute sector summaries from the V7 daily PIT members.  Copying the
    # old provider's sector arrays would retain the old universe semantics.
    vocabulary_size = int(provider.catalog["coverage"]["industry_vocabulary"])
    sector_names = ("sector_ret_5_median", "sector_positive_breadth_1", "sector_amount_ratio_20_median")
    sector_values = {name: np.zeros((vocabulary_size, len(provider.calendar)), dtype=np.float32) for name in sector_names}
    sector_available = {name: np.zeros((vocabulary_size, len(provider.calendar)), dtype=bool) for name in sector_names}
    sector_missing = {name: np.zeros((vocabulary_size, len(provider.calendar)), dtype=bool) for name in sector_names}
    source_indices = {"stock_ret_1": 0, "stock_ret_5": 1, "stock_amount_ratio_20": 7}
    output_indices = {name: SECTOR_FEATURES.index(name) for name in sector_names}
    for date, group in feature_membership.groupby("session_date", sort=True):
        date = pd.Timestamp(date).normalize()
        if date not in sessions:
            raise V7MaterializationError("feature membership date absent from official axis")
        session_index = int(sessions.get_loc(date)); start = int(starts[session_index]); stop = start + 240
        positions = np.array([provider.symbol_to_position[str(symbol)] for symbol in group["instrument"]], dtype=np.int32)
        values = np.zeros((len(positions), 240, len(STOCK_FEATURES)), dtype=np.float32)
        available = np.zeros_like(values, dtype=bool); missing_mask = np.zeros_like(values, dtype=bool)
        codes = np.zeros(len(positions), dtype=np.int16)
        for row_index, position in enumerate(positions):
            codes[row_index] = int(industry_by_session[int(position), session_index])
            for feature, feature_index in source_indices.items():
                values[row_index, :, feature_index] = provider.array(int(position), feature)[start:stop]
                available[row_index, :, feature_index] = provider.array(int(position), f"{feature}__available")[start:stop] > .5
                missing_mask[row_index, :, feature_index] = provider.array(int(position), f"{feature}__data_missing")[start:stop] > .5
        aggregated = compute_sector_features_day_v1(
            stock_values=values, stock_available=available, stock_missing=missing_mask,
            sector_codes=codes.astype(str), active_symbols=np.ones(len(positions), dtype=bool),
        )
        for code_text, (day_values, day_available, day_missing, _) in aggregated.items():
            code = int(code_text)
            if code <= 0 or code >= vocabulary_size:
                continue
            for name in sector_names:
                index = output_indices[name]
                sector_values[name][code, start:stop] = day_values[:, index]
                sector_available[name][code, start:stop] = day_available[:, index]
                sector_missing[name][code, start:stop] = day_missing[:, index]

    daily = pd.read_parquet(root / "data/absolute_return_direct_v1/source/normalized_daily/normalized_daily.parquet", columns=["instrument", "session_date", "turnover_rate_f_percent", "turnover_rate_f_unit_valid", "strict_t_minus_1_source_use_authorized", "same_session_intraday_use_authorized"])
    daily["session_date"] = pd.to_datetime(daily["session_date"]).dt.normalize()
    valid = daily["turnover_rate_f_unit_valid"].eq(True) & daily["strict_t_minus_1_source_use_authorized"].eq(True) & daily["same_session_intraday_use_authorized"].eq(False)
    pivot = daily.loc[valid].pivot(index="instrument", columns="session_date", values="turnover_rate_f_percent").reindex(index=provider.symbols, columns=sessions)
    same_day = pivot.to_numpy(dtype=np.float32); turnover_t1 = np.full_like(same_day, np.nan); turnover_t1[:, 1:] = same_day[:, :-1]; turnover_available = np.isfinite(turnover_t1)
    session_ordinal = pd.Series(np.arange(len(sessions), dtype=np.int16), index=sessions).reindex(provider.calendar.normalize()).to_numpy(dtype=np.int16)

    output = root / config["roots"]["materialized"]
    if output.exists():
        manifest = output / "manifest.json"
        if manifest.is_file():
            value = json.loads(manifest.read_text(encoding="utf-8"))
            if (
                value.get("decision") == DECISION
                and value.get("config_sha256") == _sha(config_path)
                and value.get("outcome_manifest_sha256") == _sha(audit / "outcome_manifest.json")
                and value.get("membership_sha256") == _sha(audit / "membership_daily.parquet")
                and value.get("feature_support_manifest_sha256") == _sha(audit / "feature_support_manifest.json")
                and value.get("provider_membership_sha256") == _sha(audit / "provider_membership_daily.parquet")
            ):
                for item in value.get("files", ()):
                    path = output / item["path"]
                    if not path.is_file() or path.stat().st_size != int(item["bytes"]) or _sha(path) != item["sha256"]:
                        raise V7MaterializationError(f"existing materialized file drift: {path}")
                return manifest
        raise V7MaterializationError("unaccepted materialization root exists")
    staging = output.parent / f".{output.name}.staging-{uuid.uuid4().hex}"; staging.mkdir(parents=True)
    try:
        files = [
            _write_parquet(staging / "references_120m.parquet", references),
            _write_npy(staging / "pool_ret_1_mean.npy", pool_mean),
            _write_npy(staging / "pool_positive_breadth_1.npy", pool_breadth),
            _write_npy(staging / "pool_state_count.npy", pool_count),
            _write_npy(staging / "turnover_t1_by_session.npy", turnover_t1),
            _write_npy(staging / "turnover_t1_available_by_session.npy", turnover_available),
            _write_npy(staging / "calendar_session_ordinal.npy", session_ordinal),
            _write_npy(staging / "industry_id_by_session.npy", industry_by_session),
            _write_npy(staging / "industry_known_by_session.npy", industry_known_by_session),
        ]
        for name in sector_names:
            files.extend((
                _write_npy(staging / f"{name}.npy", sector_values[name]),
                _write_npy(staging / f"{name}__available.npy", sector_available[name]),
                _write_npy(staging / f"{name}__data_missing.npy", sector_missing[name]),
            ))
        manifest = {"schema_version": "cross_sectional_alpha_v7_materialization_manifest_v1", "experiment_id": EXPERIMENT_ID, "decision": DECISION, "config_sha256": _sha(config_path), "outcome_manifest_sha256": _sha(audit / "outcome_manifest.json"), "membership_sha256": _sha(audit / "membership_daily.parquet"), "feature_support_manifest_sha256": _sha(audit / "feature_support_manifest.json"), "provider_membership_sha256": _sha(audit / "provider_membership_daily.parquet"), "provider_supplement_sha256": _sha(supplement / "manifest.json"), "population_rows": len(references), "observed_rows": int(references["target_observed"].sum()), "population_symbols": int(membership["instrument"].nunique()), "provider_symbols_including_lookback_support": len(symbols), "signals": int(references["signal_offset"].nunique()), "sector_features_recomputed_on_v7_daily_membership": True, "files": files, "scalers_reused": False, "april_or_later_read": False, "model_training_executed": False}
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        output.parent.mkdir(parents=True, exist_ok=True); os.replace(staging, output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True); raise
    return output / "manifest.json"


__all__ = ["DECISION", "EXPERIMENT_ID", "V7MaterializationError", "build"]
