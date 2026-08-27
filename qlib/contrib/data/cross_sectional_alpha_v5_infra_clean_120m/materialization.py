"""Materialize V5 full-population references and causal overlay arrays."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .population import normalize_audit_population, reference_sha256
from .provider import (
    SourceSemanticsV2MinuteProvider,
    canonical_json,
    sha256_file,
)

EXPERIMENT_ID = "cross_sectional_alpha_v5_infra_clean_120m"
CONFIG_SCHEMA = "cross_sectional_alpha_v5_materialization_config_v1"
MANIFEST_SCHEMA = "cross_sectional_alpha_v5_materialization_manifest_v1"
DECISION = "PASS_V5_FULL_POPULATION_SOURCE_V2_MATERIALIZATION"
AUDIT_DECISION = (
    "PASS_V5_NO_TRAINING_OUTCOME_POPULATION_AUDIT_PRICE_RETURN_CONTRACT_READY"
)
AUDIT_MANIFEST_SCHEMA = (
    "cross_sectional_alpha_v5_outcome_population_audit_manifest_v1"
)
V5_REQUIRED_PROVIDER_FIELDS = (
    "daily_ma20_bias",
    "daily_ma20_bias__available",
    "daily_ma20_bias__data_missing",
    "daily_ret_5",
    "daily_ret_5__available",
    "daily_ret_5__data_missing",
    "daily_vol_20",
    "daily_vol_20__available",
    "daily_vol_20__data_missing",
    "industry_id",
    "industry_known",
    "market_cap_log",
    "market_cap_log__available",
    "market_cap_log__data_missing",
    "minute_slot",
    "pit_member",
    "sector_amount_ratio_20_median",
    "sector_amount_ratio_20_median__available",
    "sector_amount_ratio_20_median__data_missing",
    "sector_positive_breadth_1",
    "sector_positive_breadth_1__available",
    "sector_positive_breadth_1__data_missing",
    "sector_ret_5_median",
    "sector_ret_5_median__available",
    "sector_ret_5_median__data_missing",
    "session_id",
    "signal_legal",
    "stock_amount_ratio_20",
    "stock_amount_ratio_20__available",
    "stock_amount_ratio_20__data_missing",
    "stock_high_low_range_20",
    "stock_high_low_range_20__available",
    "stock_high_low_range_20__data_missing",
    "stock_realized_vol_20",
    "stock_realized_vol_20__available",
    "stock_realized_vol_20__data_missing",
    "stock_ret_1",
    "stock_ret_1__available",
    "stock_ret_1__data_missing",
    "stock_ret_5",
    "stock_ret_5__available",
    "stock_ret_5__data_missing",
    "stock_volume_ratio_20",
    "stock_volume_ratio_20__available",
    "stock_volume_ratio_20__data_missing",
    "stock_vwap_bias_20",
    "stock_vwap_bias_20__available",
    "stock_vwap_bias_20__data_missing",
)


class V5MaterializationError(RuntimeError):
    """Raised when the independent V5 data identity cannot be built exactly."""


def _code_identities() -> dict[str, str]:
    here = Path(__file__).resolve()
    return {
        "materialization": sha256_file(here),
        "population_adapter": sha256_file(here.with_name("population.py")),
        "provider_reader": sha256_file(here.with_name("provider.py")),
        "dataset_loader": sha256_file(here.with_name("dataset.py")),
    }


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.partial-{uuid.uuid4().hex}"
    temporary.write_bytes(canonical_json(value))
    os.replace(temporary, path)


def _atomic_npy(path: Path, value: np.ndarray) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.partial-{uuid.uuid4().hex}.npy"
    np.save(temporary, np.asarray(value), allow_pickle=False)
    os.replace(temporary, path)
    return {
        "path": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "shape": list(value.shape),
        "dtype": str(value.dtype),
    }


def _atomic_parquet(path: Path, frame: pd.DataFrame) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.partial-{uuid.uuid4().hex}"
    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(
        table,
        temporary,
        compression="zstd",
        compression_level=5,
        row_group_size=250_000,
        write_statistics=True,
    )
    os.replace(temporary, path)
    return {
        "path": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "rows": len(frame),
        "columns": list(frame.columns),
    }


def _stats_file(path: Path) -> dict[str, Any]:
    return {
        "path": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _load_config(config_path: Path) -> tuple[dict[str, Any], Path]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        config.get("schema_version") != CONFIG_SCHEMA
        or config.get("experiment_id") != EXPERIMENT_ID
        or config.get("scope", {}).get("end_exclusive") != "2026-04-01"
        or config.get("scope", {}).get("april_or_later_read") is not False
        or int(config.get("target", {}).get("horizon", -1)) != 120
        or int(config.get("features", {}).get("lookback", -1)) != 480
    ):
        raise V5MaterializationError("V5 materialization contract drift")
    authority = config.get("authority", {})
    if authority.get("materialization") is not True:
        raise V5MaterializationError("V5 materialization authority absent")
    forbidden = (
        "model_training",
        "checkpoint_selection",
        "april_or_later_read",
        "strategy",
        "backtest",
        "trading",
        "remote_push",
    )
    if any(authority.get(key) is not False for key in forbidden):
        raise V5MaterializationError(
            "materialization contract activates forbidden work"
        )
    root = Path(config["roots"]["project_root"]).resolve()
    expected = root / "examples" / EXPERIMENT_ID / "materialization_config.json"
    if config_path.resolve() != expected:
        raise V5MaterializationError("materialization config path drift")
    return config, root


def _verified_input(root: Path, identity: dict[str, Any], label: str) -> Path:
    path = (root / identity["path"]).resolve()
    if not path.is_file() or sha256_file(path) != identity["sha256"]:
        raise V5MaterializationError(f"V5 immutable input drift: {label}")
    return path


def compute_target_components(
    population: pd.DataFrame,
    *,
    minimum_pool_members: int,
    minimum_industry_members: int,
) -> pd.DataFrame:
    """Attach observed price centers and hierarchical relative-return targets.

    All input population rows survive.  Only ``target_observed`` rows enter a
    center or receive a numeric target.  Limit-locked rows may be observed
    price outcomes; missing, suspended and action-crossing rows remain masked.
    """

    if population.empty or minimum_pool_members < 2 or minimum_industry_members < 2:
        raise V5MaterializationError("invalid target-component input")
    required = {
        "signal_offset",
        "symbol_position",
        "price_return",
        "target_observed",
        "industry_id",
    }
    if required - set(population.columns):
        raise V5MaterializationError("canonical population columns absent")
    result = population.copy()
    observed = result.loc[result["target_observed"]].copy()
    if observed.empty or not np.isfinite(observed["price_return"]).all():
        raise V5MaterializationError("no finite observed price targets")

    pool = observed.groupby("signal_offset", sort=True)["price_return"].agg(
        pool_observed_count="size", pool_price_center="median"
    )
    result = result.join(pool, on="signal_offset")
    result["pool_observed_count"] = (
        result["pool_observed_count"].fillna(0).astype(np.int32)
    )
    pool_active = (
        result["pool_observed_count"].ge(int(minimum_pool_members))
        & result["pool_price_center"].notna()
    )

    known_observed = observed.loc[observed["industry_id"].gt(0)]
    industry = known_observed.groupby(
        ["signal_offset", "industry_id"], sort=True, observed=True
    )["price_return"].agg(
        industry_observed_count="size", observed_industry_price_center="median"
    )
    result = result.join(industry, on=["signal_offset", "industry_id"])
    result["industry_observed_count"] = (
        result["industry_observed_count"].fillna(0).astype(np.int32)
    )
    industry_active = (
        pool_active
        & result["industry_id"].gt(0)
        & result["industry_observed_count"].ge(int(minimum_industry_members))
        & result["observed_industry_price_center"].notna()
    )
    result["industry_component_active"] = industry_active
    result["industry_price_center"] = result["pool_price_center"]
    result.loc[industry_active, "industry_price_center"] = result.loc[
        industry_active, "observed_industry_price_center"
    ]

    target_mask = result["target_observed"] & pool_active
    result["target_observed"] = target_mask
    result["target_pool_relative"] = np.where(
        target_mask,
        result["price_return"] - result["pool_price_center"],
        np.nan,
    ).astype(np.float32)
    result["target_industry_component"] = np.where(
        target_mask,
        result["industry_price_center"] - result["pool_price_center"],
        np.nan,
    ).astype(np.float32)
    result["target_stock_residual"] = np.where(
        target_mask,
        result["price_return"] - result["industry_price_center"],
        np.nan,
    ).astype(np.float32)
    observed_target = result.loc[target_mask, ["signal_offset", "target_pool_relative"]]
    grouped_target = observed_target.groupby("signal_offset", sort=False)[
        "target_pool_relative"
    ]
    rank = grouped_target.rank(method="average")
    count = grouped_target.transform("size")
    percentile = (rank - 1.0) / (count - 1.0)
    percentile.loc[count.eq(1)] = 0.5
    result["target_percentile"] = np.nan
    result.loc[target_mask, "target_percentile"] = percentile.to_numpy(dtype=np.float64)
    result["target_percentile"] = result["target_percentile"].astype(np.float32)

    component_error = np.abs(
        result.loc[target_mask, "target_industry_component"].to_numpy(dtype=np.float64)
        + result.loc[target_mask, "target_stock_residual"].to_numpy(dtype=np.float64)
        - result.loc[target_mask, "target_pool_relative"].to_numpy(dtype=np.float64)
    )
    if len(component_error) and float(component_error.max(initial=0.0)) > 2e-7:
        raise V5MaterializationError("hierarchical target component sum drift")
    percentile_values = result.loc[target_mask, "target_percentile"].to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(percentile_values).all() or np.any(
        (percentile_values < 0) | (percentile_values > 1)
    ):
        raise V5MaterializationError("target percentile escaped [0,1]")
    return result.drop(columns=["observed_industry_price_center"])


def _pool_dynamic(
    provider: SourceSemanticsV2MinuteProvider, minimum_count: int
) -> tuple[np.ndarray, ...]:
    length = len(provider.calendar)
    total = np.zeros(length, dtype=np.float64)
    positive = np.zeros(length, dtype=np.int32)
    count = np.zeros(length, dtype=np.int32)
    for position in range(len(provider.symbols)):
        value = np.asarray(provider.array(position, "stock_ret_1"), dtype=np.float64)
        usable = (
            (provider.array(position, "pit_member") > 0.5)
            & (provider.array(position, "signal_legal") > 0.5)
            & (provider.array(position, "stock_ret_1__available") > 0.5)
            & (provider.array(position, "stock_ret_1__data_missing") <= 0.5)
            & np.isfinite(value)
        )
        total[usable] += value[usable]
        positive[usable] += value[usable] > 0
        count[usable] += 1
    mean = np.divide(
        total,
        count,
        out=np.full(length, np.nan, dtype=np.float64),
        where=count > 0,
    )
    breadth = np.divide(
        positive,
        count,
        out=np.full(length, np.nan, dtype=np.float64),
        where=count > 0,
    )
    inactive = count < int(minimum_count)
    mean[inactive] = np.nan
    breadth[inactive] = np.nan
    return mean.astype(np.float32), breadth.astype(np.float32), count


def _t1_turnover(
    provider: SourceSemanticsV2MinuteProvider, daily_path: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = pd.read_parquet(
        daily_path,
        columns=[
            "instrument",
            "session_date",
            "turnover_rate_f_percent",
            "turnover_rate_f_unit_valid",
            "strict_t_minus_1_source_use_authorized",
            "same_session_intraday_use_authorized",
        ],
    )
    valid = (
        frame["turnover_rate_f_unit_valid"].eq(True)
        & frame["strict_t_minus_1_source_use_authorized"].eq(True)
        & frame["same_session_intraday_use_authorized"].eq(False)
    )
    frame = frame.loc[
        valid, ["instrument", "session_date", "turnover_rate_f_percent"]
    ].copy()
    frame["session_date"] = pd.to_datetime(frame["session_date"]).dt.normalize()
    if frame.duplicated(["instrument", "session_date"]).any():
        raise V5MaterializationError("normalized daily turnover is duplicated")
    sessions = pd.DatetimeIndex(provider.calendar.normalize().unique())
    pivot = frame.pivot(
        index="instrument", columns="session_date", values="turnover_rate_f_percent"
    )
    same_day = pivot.reindex(index=provider.symbols, columns=sessions).to_numpy(
        dtype=np.float32
    )
    lagged = np.full_like(same_day, np.nan)
    lagged[:, 1:] = same_day[:, :-1]
    available = np.isfinite(lagged) & (lagged >= 0)
    lookup = pd.Series(np.arange(len(sessions), dtype=np.int16), index=sessions)
    ordinal = lookup.reindex(provider.calendar.normalize()).to_numpy(dtype=np.int16)
    if len(ordinal) != len(provider.calendar) or np.any(ordinal < 0):
        raise V5MaterializationError("calendar/session ordinal drift")
    return lagged, available, ordinal


def _verify_existing(output: Path, config_sha256: str) -> Path | None:
    manifest_path = output / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA
        or manifest.get("experiment_id") != EXPERIMENT_ID
        or manifest.get("decision") != DECISION
        or manifest.get("config_sha256") != config_sha256
        or manifest.get("april_or_later_read") is not False
        or manifest.get("scalers_reused") is not False
        or manifest.get("code_sha256") != _code_identities()
        or manifest.get("source_semantics_v2_used_bins_verification", {}).get(
            "actual_file_hashes_verified"
        )
        is not True
        or tuple(
            manifest.get("source_semantics_v2_used_bins_verification", {}).get(
                "fields", ()
            )
        )
        != V5_REQUIRED_PROVIDER_FIELDS
    ):
        raise V5MaterializationError("existing V5 materialization identity drift")
    files = manifest.get("files", [])
    if (
        manifest.get("file_set_sha256")
        != hashlib.sha256(
            canonical_json(sorted(files, key=lambda item: item["path"]))
        ).hexdigest()
    ):
        raise V5MaterializationError("existing V5 file-set digest drift")
    expected_names = {"manifest.json", *(item["path"] for item in files)}
    observed_names = {path.name for path in output.iterdir() if path.is_file()}
    if observed_names != expected_names:
        raise V5MaterializationError(
            "existing V5 materialization file membership drift"
        )
    for item in files:
        path = output / item["path"]
        if (
            not path.is_file()
            or path.stat().st_size != int(item["bytes"])
            or sha256_file(path) != item["sha256"]
        ):
            raise V5MaterializationError(f"existing materialized byte drift: {path}")
    return manifest_path


def build_v5_materialization(config_path: Path) -> Path:
    config, root = _load_config(Path(config_path).resolve())
    config_sha = sha256_file(Path(config_path).resolve())
    output = (root / config["roots"]["materialized_root"]).resolve()
    existing = _verify_existing(output, config_sha)
    if existing is not None:
        return existing
    if output.exists():
        raise V5MaterializationError(
            "unaccepted V5 materialization root already exists"
        )

    inputs = config["inputs"]
    provider_catalog = _verified_input(
        root, inputs["source_semantics_v2_catalog"], "provider catalog"
    )
    audit_contract_path = _verified_input(
        root, inputs["outcome_population_audit_contract"], "audit contract"
    )
    audit_runner_path = _verified_input(
        root, inputs["outcome_population_audit_runner"], "audit runner"
    )
    audit_manifest_path = _verified_input(
        root, inputs["outcome_population_audit_manifest"], "audit manifest"
    )
    audit_population_path = _verified_input(
        root, inputs["outcome_population_parquet"], "audit population"
    )
    daily_path = _verified_input(root, inputs["normalized_daily"], "normalized daily")
    audit_manifest = json.loads(audit_manifest_path.read_text(encoding="utf-8"))
    if (
        audit_manifest.get("schema_version") != AUDIT_MANIFEST_SCHEMA
        or audit_manifest.get("experiment_id") != EXPERIMENT_ID
        or audit_manifest.get("decision") != AUDIT_DECISION
        or audit_manifest.get("config_sha256") != sha256_file(audit_contract_path)
        or audit_manifest.get("runner_sha256") != sha256_file(audit_runner_path)
        or audit_manifest.get("scope", {}).get("end_exclusive") != "2026-04-01"
        or audit_manifest.get("scope", {}).get("april_or_later_read") is not False
        or audit_manifest.get("execution", {}).get("model_training") is not False
        or audit_manifest.get("execution", {}).get("checkpoint_selection") is not False
        or audit_manifest.get("execution", {}).get(
            "feature_or_sequence_materialization"
        )
        is not False
        or audit_manifest.get("execution", {}).get("april_or_later_read") is not False
        or audit_manifest.get("execution", {}).get("strategy_backtest_trading")
        is not False
        or audit_manifest.get("execution", {}).get("remote_push") is not False
    ):
        raise V5MaterializationError("audit manifest boundary drift")
    audit_items = {item["path"]: item for item in audit_manifest.get("files", [])}
    relative_audit_name = audit_manifest.get("row_level_artifact", {}).get("path")
    if (
        relative_audit_name != audit_population_path.name
        or relative_audit_name not in audit_items
        or audit_items[relative_audit_name].get("sha256")
        != inputs["outcome_population_parquet"]["sha256"]
        or audit_items[relative_audit_name].get("rows")
        != audit_manifest.get("row_level_artifact", {}).get("rows")
    ):
        raise V5MaterializationError("audit manifest does not bind population parquet")

    provider_root = (root / config["roots"]["provider_root"]).resolve()
    if provider_catalog != provider_root / "_courage_strict_v1_qlib_catalog.json":
        raise V5MaterializationError(
            "configured source-v2 catalog/provider path mismatch"
        )
    provider = SourceSemanticsV2MinuteProvider(
        provider_root,
        expected_catalog_sha256=inputs["source_semantics_v2_catalog"]["sha256"],
    )
    configured_fields = tuple(config["features"]["required_provider_fields"])
    if configured_fields != V5_REQUIRED_PROVIDER_FIELDS:
        raise V5MaterializationError("required provider-field contract drift")
    provider_verification = provider.verify_required_fields(
        configured_fields, workers=int(config["resources"]["hash_workers"])
    )
    audit_frame = pd.read_parquet(
        audit_population_path,
        columns=[
            "instrument",
            "symbol_position",
            "period",
            "signal_offset",
            "entry_offset",
            "target_offset",
            "minute_slot",
            "industry_id",
            "turnover_mean_60_percent",
            "period_mature",
            "signal_time_population_member",
            "execution_state",
            "action_crossing",
            "entry_suspended",
            "target_suspended",
            "entry_locked",
            "target_locked",
            "price_outcome_observed",
            "price_return",
            "raw_price_outcome_observed",
            "entry_vwap1",
            "target_vwap1",
            "raw_price_return",
            "original_label_valid",
            "original_label_return",
            "original_label_status",
        ],
    )
    canonical = normalize_audit_population(
        audit_frame,
        provider=provider,
        periods={
            key: tuple(value) for key, value in config["scope"]["periods"].items()
        },
    )
    references = compute_target_components(
        canonical,
        minimum_pool_members=int(config["target"]["minimum_pool_members"]),
        minimum_industry_members=int(config["target"]["minimum_industry_members"]),
    )
    references = references.sort_values(
        ["signal_offset", "symbol_position"], kind="mergesort"
    ).reset_index(drop=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}.staging-{uuid.uuid4().hex}"
    staging.mkdir()
    try:
        files: list[dict[str, Any]] = []
        files.append(_atomic_parquet(staging / "references_120m.parquet", references))
        pool_mean, pool_breadth, pool_count = _pool_dynamic(
            provider, int(config["features"]["minimum_pool_members"])
        )
        files.extend(
            (
                _atomic_npy(staging / "pool_ret_1_mean.npy", pool_mean),
                _atomic_npy(staging / "pool_positive_breadth_1.npy", pool_breadth),
                _atomic_npy(staging / "pool_state_count.npy", pool_count),
            )
        )
        turnover, turnover_available, session_ordinal = _t1_turnover(
            provider, daily_path
        )
        files.extend(
            (
                _atomic_npy(staging / "turnover_t1_by_session.npy", turnover),
                _atomic_npy(
                    staging / "turnover_t1_available_by_session.npy",
                    turnover_available,
                ),
                _atomic_npy(staging / "calendar_session_ordinal.npy", session_ordinal),
            )
        )
        ref_sha = reference_sha256(
            references["symbol_position"].to_numpy(),
            references["signal_offset"].to_numpy(),
        )
        target_rows = references["target_observed"].to_numpy(dtype=bool)
        outcome_values = np.where(
            target_rows,
            references["price_return"].to_numpy(dtype=np.float32),
            np.float32(0.0),
        ).astype(np.float32, copy=False)
        outcome_sha = hashlib.sha256(
            outcome_values.tobytes(order="C")
            + target_rows.tobytes(order="C")
            + references["execution_state"]
            .astype(str)
            .str.cat(sep="\n")
            .encode("utf-8")
        ).hexdigest()
        cells = references.groupby("signal_offset", sort=False).agg(
            rows=("symbol_position", "size"), observed=("target_observed", "sum")
        )
        manifest = {
            "schema_version": MANIFEST_SCHEMA,
            "experiment_id": EXPERIMENT_ID,
            "decision": DECISION,
            "config_path": str(Path(config_path).resolve().relative_to(root)),
            "config_sha256": config_sha,
            "code_sha256": _code_identities(),
            "source_semantics_v2_provider_root": config["roots"]["provider_root"],
            "source_semantics_v2_catalog_sha256": inputs["source_semantics_v2_catalog"][
                "sha256"
            ],
            "source_semantics_v2_used_bins_verification": provider_verification,
            "outcome_population_audit_decision": AUDIT_DECISION,
            "outcome_population_audit_contract_sha256": inputs[
                "outcome_population_audit_contract"
            ]["sha256"],
            "outcome_population_audit_runner_sha256": inputs[
                "outcome_population_audit_runner"
            ]["sha256"],
            "outcome_population_audit_manifest_sha256": inputs[
                "outcome_population_audit_manifest"
            ]["sha256"],
            "outcome_population_parquet_sha256": inputs["outcome_population_parquet"][
                "sha256"
            ],
            "reference_sha256": ref_sha,
            "outcome_sha256": outcome_sha,
            "population_rows": len(references),
            "observed_target_rows": int(target_rows.sum()),
            "unobserved_population_rows": int((~target_rows).sum()),
            "signal_times": len(cells),
            "minimum_signal_population": int(cells["rows"].min()),
            "minimum_observed_targets": int(cells["observed"].min()),
            "period_rows": {
                str(key): int(value)
                for key, value in references.groupby("period", observed=True)
                .size()
                .items()
            },
            "population_identity": "full_segment_mature_signal_time_PIT_population_independent_of_future_execution_state",
            "target_identity": "observed_source_semantics_v2_VWAP1_price_return_120m_minus_same_signal_observed_pool_median",
            "locked_price_outcomes_included": True,
            "missing_suspended_action_crossing_imputed": False,
            "feature_identity": "V2_core_dynamic12_slow5_effective_dated_industry",
            "lookback": int(config["features"]["lookback"]),
            "scalers_reused": False,
            "files": sorted(files, key=lambda item: item["path"]),
            "file_set_sha256": hashlib.sha256(
                canonical_json(sorted(files, key=lambda item: item["path"]))
            ).hexdigest(),
            "model_training_executed": False,
            "april_or_later_read": False,
            "strategy_backtest_trading_remote_push_executed": False,
        }
        _atomic_json(staging / "manifest.json", manifest)
        os.replace(staging, output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return output / "manifest.json"


__all__ = [
    "CONFIG_SCHEMA",
    "DECISION",
    "EXPERIMENT_ID",
    "MANIFEST_SCHEMA",
    "V5MaterializationError",
    "build_v5_materialization",
    "compute_target_components",
]
