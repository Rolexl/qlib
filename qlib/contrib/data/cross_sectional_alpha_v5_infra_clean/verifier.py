"""Fail-closed independent verifier for V5 cross-sectional prediction artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.evaluation import (
    IDENTITY_COLUMNS,
    BootstrapSpec,
    EvaluationBundle,
    V5EvaluationError,
    bootstrap_spec_from_mapping,
    evaluate_comparator,
    evaluate_gate,
    evaluate_prediction_frame,
    noncircular_moving_block_summary,
    select_checkpoint,
)


class V5VerificationError(RuntimeError):
    """Raised when a formal V5 artifact violates its frozen contract."""


FORMAL_CONFIG_SCHEMA = "cross_sectional_alpha_v5_infra_clean_120m_config_v1"
FORMAL_EXPERIMENT_ID = "cross_sectional_alpha_v5_infra_clean_120m"
MATERIALIZATION_MANIFEST_SCHEMA = "cross_sectional_alpha_v5_materialization_manifest_v1"
TRAINING_CONTRACT_SCHEMA = "cross_sectional_alpha_v5_training_contract_v2"
TRAINING_MANIFEST_SCHEMA = "cross_sectional_alpha_v5_training_manifest_v1"
CHECKPOINT_SCHEMA = "cross_sectional_alpha_v5_exact_resume_v1"
NO_SELECTABLE_DECISION = "FAIL_V5_NO_SELECTABLE_JANUARY_CHECKPOINT_STOP"
FORMAL_AUTHORITY = {
    "preflight": True,
    "same_population_baselines": True,
    "sanity": True,
    "runtime_profile": True,
    "fresh_resume_probe": True,
    "single_120m_training": True,
    "february_march_frozen_transfer": True,
    "multi_horizon": False,
    "april_or_later_read": False,
    "refit_strategy_backtest_trading_remote_push": False,
}

# These paths are part of the executable scientific identity.  In particular,
# the V5 model wrapper inherits topology constants through V2/V1 rather than
# defining all of them locally, so those transitive dependencies must be pinned.
REQUIRED_IMPLEMENTATION_PATHS = {
    "sampler": "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean/sampler.py",
    "model": "qlib/contrib/model/cross_sectional_alpha_v5.py",
    "execution": "qlib/contrib/model/cross_sectional_alpha_v5_execution.py",
    "evaluation": "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean/evaluation.py",
    "verifier": "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean/verifier.py",
    "dataset": "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean_120m/dataset.py",
    "provider": "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean_120m/provider.py",
    "materialization_implementation": "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean_120m/materialization.py",
    "population_implementation": "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean_120m/population.py",
    "baseline_model": "qlib/contrib/model/cross_sectional_alpha_v5_baseline.py",
    "preflight_runner": "examples/cross_sectional_alpha_v5_infra_clean_120m/run_preflight.py",
    "sanity_runner": "examples/cross_sectional_alpha_v5_infra_clean_120m/run_sanity.py",
    "runtime_profile_runner": "examples/cross_sectional_alpha_v5_infra_clean_120m/profile_runtime.py",
    "fresh_resume_runner": "examples/cross_sectional_alpha_v5_infra_clean_120m/fresh_resume_probe.py",
    "baseline_runner": "examples/cross_sectional_alpha_v5_infra_clean_120m/evaluate_baselines.py",
    "training_runner": "examples/cross_sectional_alpha_v5_infra_clean_120m/train.py",
    "verification_runner": "examples/cross_sectional_alpha_v5_infra_clean_120m/verify.py",
    "backbone": "qlib/contrib/model/cross_sectional_alpha_v5_backbone.py",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise V5VerificationError(message)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _exact_tree_equal(left: Any, right: Any) -> bool:
    """Independently compare serialized checkpoint trees with no tolerance."""

    import torch

    if isinstance(left, torch.Tensor):
        return (
            isinstance(right, torch.Tensor)
            and left.dtype == right.dtype
            and tuple(left.shape) == tuple(right.shape)
            and torch.equal(left.detach().cpu(), right.detach().cpu())
        )
    if isinstance(left, np.ndarray):
        return (
            isinstance(right, np.ndarray)
            and left.dtype == right.dtype
            and tuple(left.shape) == tuple(right.shape)
            and left.tobytes(order="C") == right.tobytes(order="C")
        )
    if isinstance(left, np.generic):
        return isinstance(right, type(left)) and left.tobytes() == right.tobytes()
    if isinstance(left, Mapping):
        return (
            isinstance(right, Mapping)
            and list(left.keys()) == list(right.keys())
            and all(_exact_tree_equal(left[key], right[key]) for key in left)
        )
    if isinstance(left, (list, tuple)):
        return (
            isinstance(right, type(left))
            and len(left) == len(right)
            and all(_exact_tree_equal(a, b) for a, b in zip(left, right, strict=True))
        )
    return type(left) is type(right) and left == right


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"value is not JSON serializable: {type(value)!r}")


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=_json_default,
    ).encode("utf-8")
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(payload + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def _decode_statistic(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def parquet_date_bounds_without_data_read(path: Path) -> tuple[str, str]:
    """Read only Parquet metadata and fail if date statistics are unavailable."""

    parquet = pq.ParquetFile(path)
    names = parquet.schema_arrow.names
    if "date" not in names:
        raise V5VerificationError(f"Parquet file has no date boundary column: {path}")
    column_index = names.index("date")
    minima: list[str] = []
    maxima: list[str] = []
    for row_group in range(parquet.metadata.num_row_groups):
        statistics = (
            parquet.metadata.row_group(row_group).column(column_index).statistics
        )
        if statistics is None or not statistics.has_min_max:
            raise V5VerificationError(
                f"Parquet date statistics are unavailable; refusing data read: {path}"
            )
        minima.append(_decode_statistic(statistics.min))
        maxima.append(_decode_statistic(statistics.max))
    if not minima:
        raise V5VerificationError(f"Parquet file has no row groups: {path}")
    return min(minima), max(maxima)


def _find_segment_bounds(value: object, segment: str) -> tuple[str, str] | None:
    if not isinstance(value, Mapping):
        return None
    if segment in value:
        candidate = value[segment]
        if (
            isinstance(candidate, Sequence)
            and not isinstance(candidate, str)
            and len(candidate) == 2
        ):
            return str(candidate[0]), str(candidate[1])
    for candidate in value.values():
        result = _find_segment_bounds(candidate, segment)
        if result is not None:
            return result
    return None


def _resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _canonical_digest(value: object) -> str:
    # This is deliberately byte-identical to provider.canonical_json, which is
    # used by the execution runners when they bind this mapping into gates,
    # contracts and checkpoints.
    payload = (
        json.dumps(
            value,
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=_json_default,
        )
        + "\n"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _path_beneath(root: Path, relative: str, *, label: str) -> Path:
    root = root.resolve()
    path = (root / str(relative)).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise V5VerificationError(f"{label} escaped the formal project root") from error
    return path


def _assert_identity_file(
    root: Path, identity: Mapping[str, Any], *, label: str
) -> Path:
    _require(
        isinstance(identity, Mapping)
        and isinstance(identity.get("path"), str)
        and isinstance(identity.get("sha256"), str),
        f"{label} identity is incomplete",
    )
    path = _path_beneath(root, str(identity["path"]), label=label)
    _require(path.is_file(), f"{label} file is absent: {path}")
    _require(
        _sha256_file(path) == str(identity["sha256"]),
        f"{label} byte identity drift",
    )
    return path


def _assert_implementation_code(
    config: Mapping[str, Any], root: Path
) -> tuple[dict[str, dict[str, str]], str]:
    supplied = config.get("implementation_code_sha256")
    _require(
        isinstance(supplied, Mapping),
        "formal config omitted implementation_code_sha256",
    )
    _require(
        set(supplied) == set(REQUIRED_IMPLEMENTATION_PATHS),
        "formal implementation code label set drift",
    )
    normalized: dict[str, dict[str, str]] = {}
    for label, identity in supplied.items():
        _require(
            isinstance(identity, Mapping) and set(identity) == {"path", "sha256"},
            f"implementation identity is not a mapping: {label}",
        )
        path = _assert_identity_file(root, identity, label=f"implementation/{label}")
        expected_relative = REQUIRED_IMPLEMENTATION_PATHS.get(str(label))
        assert expected_relative is not None
        expected = _path_beneath(
            root, expected_relative, label=f"implementation/{label}"
        )
        _require(
            path == expected and identity["path"] == expected_relative,
            f"implementation label/path substitution: {label}",
        )
        normalized[str(label)] = {
            "path": str(path.relative_to(root.resolve())),
            "sha256": _sha256_file(path),
        }
    return normalized, _canonical_digest(normalized)


def _assert_code_binding(
    value: Mapping[str, Any],
    *,
    normalized: Mapping[str, Mapping[str, str]],
    digest: str,
    label: str,
) -> None:
    embedded = value.get("implementation_code_sha256")
    embedded_digest = value.get("implementation_code_identity_sha256")
    _require(
        embedded_digest == digest and (embedded is None or embedded == normalized),
        f"{label} does not bind the formal implementation bytes",
    )


def _read_pre_april_predictions(
    path: Path,
    *,
    start: str,
    end: str,
    unread_cutoff: str,
) -> pd.DataFrame:
    _require(path.is_file(), f"prediction file is absent: {path}")
    minimum, maximum = parquet_date_bounds_without_data_read(path)
    _require(minimum >= start, f"prediction starts before segment contract: {path}")
    _require(maximum < end, f"prediction reaches segment end or later: {path}")
    _require(
        maximum < unread_cutoff, f"refusing April-or-later prediction read: {path}"
    )
    return pd.read_parquet(path)


def _read_comparator(
    path: Path,
    *,
    start: str,
    end: str,
    unread_cutoff: str,
) -> pd.DataFrame:
    _require(path.is_file(), f"comparator prediction file is absent: {path}")
    schema = pq.read_schema(path)
    _require(
        "date" in schema.names,
        f"comparator lacks a metadata-auditable date boundary: {path}",
    )
    minimum, maximum = parquet_date_bounds_without_data_read(path)
    _require(minimum >= start, f"comparator starts before segment contract: {path}")
    _require(maximum < end, f"comparator reaches segment end or later: {path}")
    _require(
        maximum < unread_cutoff, f"refusing April-or-later comparator read: {path}"
    )
    return pd.read_parquet(path)


def _load_formal_reference_context(
    config: Mapping[str, Any], root: Path
) -> dict[str, Any]:
    immutable = config.get("immutable_data_inputs")
    _require(isinstance(immutable, Mapping), "formal immutable_data_inputs are absent")
    required = (
        "materialization_config",
        "materialization_manifest",
        "preparation_manifest",
        "train_scalers",
    )
    paths = {
        name: _assert_identity_file(root, immutable.get(name, {}), label=name)
        for name in required
    }
    materialization_config = json.loads(
        paths["materialization_config"].read_text(encoding="utf-8")
    )
    materialization = json.loads(
        paths["materialization_manifest"].read_text(encoding="utf-8")
    )
    _require(
        materialization_config.get("schema_version")
        == "cross_sectional_alpha_v5_materialization_config_v1"
        and materialization_config.get("experiment_id") == FORMAL_EXPERIMENT_ID
        and materialization_config.get("authority", {}).get("april_or_later_read")
        is False
        and materialization_config.get("authority", {}).get("model_training") is False
        and materialization.get("schema_version") == MATERIALIZATION_MANIFEST_SCHEMA
        and materialization.get("experiment_id") == FORMAL_EXPERIMENT_ID
        and materialization.get("decision")
        == "PASS_V5_FULL_POPULATION_SOURCE_V2_MATERIALIZATION"
        and materialization.get("config_sha256")
        == str(immutable["materialization_config"]["sha256"])
        and materialization.get("april_or_later_read") is False,
        "formal materialization manifest contract drift",
    )
    files = materialization.get("files")
    _require(isinstance(files, list), "materialization file inventory is absent")
    materialized_root = paths["materialization_manifest"].parent
    materialized_names: set[str] = set()
    for item in files:
        _require(
            isinstance(item, Mapping)
            and isinstance(item.get("path"), str)
            and Path(str(item["path"])).name == str(item["path"])
            and isinstance(item.get("sha256"), str),
            "materialization file inventory item is incomplete",
        )
        artifact = materialized_root / str(item["path"])
        _require(
            artifact.is_file()
            and artifact.stat().st_size == int(item["bytes"])
            and _sha256_file(artifact) == str(item["sha256"]),
            f"materialized artifact byte drift: {item['path']}",
        )
        materialized_names.add(str(item["path"]))
    _require(
        {path.name for path in materialized_root.iterdir() if path.is_file()}
        == {"manifest.json", *materialized_names},
        "materialization file membership drift",
    )
    references_item = next(
        (
            item
            for item in files
            if isinstance(item, Mapping)
            and item.get("path") == "references_120m.parquet"
        ),
        None,
    )
    _require(
        isinstance(references_item, Mapping),
        "materialization omitted authoritative references_120m.parquet",
    )
    references_path = materialized_root / str(references_item["path"])
    _require(
        references_path.is_file()
        and references_path.stat().st_size == int(references_item["bytes"]),
        "authoritative materialized reference byte drift",
    )

    catalog_identity = materialization_config.get("inputs", {}).get(
        "source_semantics_v2_catalog", {}
    )
    catalog_path = _assert_identity_file(
        root, catalog_identity, label="source-semantics-v2 catalog"
    )
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    calendar_item = next(
        (
            item
            for item in catalog.get("files", [])
            if item.get("path") == "calendars/1min.txt"
        ),
        None,
    )
    _require(isinstance(calendar_item, Mapping), "provider catalog omitted calendar")
    provider_root = _path_beneath(
        root,
        str(materialization_config.get("roots", {}).get("provider_root", "")),
        label="source-semantics-v2 provider root",
    )
    calendar_path = provider_root / "calendars/1min.txt"
    _require(
        calendar_path.is_file()
        and calendar_path.stat().st_size == int(calendar_item["bytes"])
        and _sha256_file(calendar_path) == str(calendar_item["sha256"]),
        "provider calendar byte identity drift",
    )
    calendar = pd.DatetimeIndex(
        pd.to_datetime(calendar_path.read_text(encoding="utf-8").splitlines())
    )
    _require(
        not calendar.empty
        and calendar.is_monotonic_increasing
        and not calendar.has_duplicates
        and calendar.max() < pd.Timestamp("2026-04-01"),
        "provider calendar escaped the sealed April boundary",
    )

    preparation = json.loads(paths["preparation_manifest"].read_text(encoding="utf-8"))
    scalers = json.loads(paths["train_scalers"].read_text(encoding="utf-8"))
    _require(
        preparation.get("schema_version")
        == "cross_sectional_alpha_v5_preparation_manifest_v1"
        and preparation.get("experiment_id") == FORMAL_EXPERIMENT_ID
        and preparation.get("decision") == "PASS_V5_FRESH_TRAIN_ONLY_SCALERS"
        and preparation.get("materialization_config_sha256")
        == str(immutable["materialization_config"]["sha256"])
        and preparation.get("materialization_manifest_sha256")
        == str(immutable["materialization_manifest"]["sha256"])
        and preparation.get("train_scalers_sha256")
        == str(immutable["train_scalers"]["sha256"])
        and preparation.get("april_or_later_read") is False
        and scalers.get("schema_version") == "cross_sectional_alpha_v5_train_scalers_v1"
        and scalers.get("experiment_id") == FORMAL_EXPERIMENT_ID
        and scalers.get("materialization_config_sha256")
        == str(immutable["materialization_config"]["sha256"])
        and scalers.get("materialization_manifest_sha256")
        == str(immutable["materialization_manifest"]["sha256"])
        and scalers.get("prior_scaler_reused") is False
        and scalers.get("april_or_later_read") is False,
        "fresh Train-only scaler identity drift",
    )
    return {
        "paths": paths,
        "materialization_config": materialization_config,
        "materialization_manifest": materialization,
        "references_path": references_path,
        "references_sha256": str(references_item["sha256"]),
        "calendar": calendar,
        "scalers": scalers,
    }


def _array_exact(left: pd.Series, right: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(left.dtype) or pd.api.types.is_numeric_dtype(
        right.dtype
    ):
        a = pd.to_numeric(left, errors="coerce").to_numpy()
        b = pd.to_numeric(right, errors="coerce").to_numpy()
        return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))
    return bool(
        np.array_equal(left.astype(str).to_numpy(), right.astype(str).to_numpy())
    )


def _assert_authoritative_materialized_reference(
    candidate: pd.DataFrame,
    reference_path: Path,
    *,
    calendar: pd.DatetimeIndex,
    start: str,
    end: str,
    expected_zero_supervision_signals: int | None = None,
    expected_zero_minute_slot: int | None = None,
    reference_sha256: str | None = None,
) -> dict[str, Any]:
    """Bind every scientific outcome field to the accepted materialized bytes."""

    left_offset = int(calendar.searchsorted(pd.Timestamp(start), side="left"))
    right_offset = int(calendar.searchsorted(pd.Timestamp(end), side="left"))
    columns = (
        "symbol_position",
        "signal_offset",
        "industry_id",
        "target_pool_relative",
        "target_industry_component",
        "target_stock_residual",
        "price_return",
        "raw_price_outcome_observed",
        "target_observed",
        "execution_state",
        "minute_slot",
    )
    reference = pd.read_parquet(
        reference_path,
        columns=list(columns),
        filters=[
            ("signal_offset", ">=", left_offset),
            ("signal_offset", "<", right_offset),
        ],
    ).sort_values(["signal_offset", "symbol_position"], ignore_index=True)
    current = candidate.sort_values(list(IDENTITY_COLUMNS), ignore_index=True).copy()
    required_candidate = {
        "calendar_index",
        "symbol_position",
        "date",
        "industry_id",
        "target",
        "industry_target",
        "residual_target",
        "raw_target",
        "raw_price_outcome_observed",
        "target_observed",
        "signal_population_member",
        "price_outcome_observed",
        "execution_state",
        "minute_slot",
    }
    missing = sorted(required_candidate - set(current.columns))
    _require(not missing, f"formal prediction omitted authoritative fields: {missing}")
    _require(
        len(current) == len(reference),
        "formal prediction/materialized reference row count drift",
    )
    expected = pd.DataFrame(
        {
            "calendar_index": reference["signal_offset"].to_numpy(),
            "symbol_position": reference["symbol_position"].to_numpy(),
            "date": calendar[reference["signal_offset"].to_numpy(dtype=np.int64)]
            .normalize()
            .strftime("%Y-%m-%d"),
            "industry_id": reference["industry_id"].to_numpy(),
            "target": reference["target_pool_relative"].to_numpy(),
            "industry_target": reference["target_industry_component"].to_numpy(),
            "residual_target": reference["target_stock_residual"].to_numpy(),
            "raw_target": np.where(
                reference["target_observed"].to_numpy(dtype=bool),
                reference["price_return"].to_numpy(),
                np.nan,
            ),
            "raw_price_outcome_observed": reference[
                "raw_price_outcome_observed"
            ].to_numpy(dtype=bool),
            "target_observed": reference["target_observed"].to_numpy(dtype=bool),
            "signal_population_member": np.ones(len(reference), dtype=bool),
            # Formal model evaluation uses the effective relative-target mask.
            "price_outcome_observed": reference["target_observed"].to_numpy(dtype=bool),
            "execution_state": reference["execution_state"].astype(str).to_numpy(),
            "minute_slot": reference["minute_slot"].to_numpy(),
        }
    )
    for name in expected.columns:
        _require(
            _array_exact(current[name], expected[name]),
            f"formal prediction drift from materialized reference: {name}",
        )
    _require(
        not current.duplicated(list(IDENTITY_COLUMNS)).any(),
        "formal prediction contains duplicate materialized identities",
    )
    signal_observed = reference.groupby("signal_offset", sort=False)[
        "target_observed"
    ].sum()
    zero_signal_offsets = signal_observed.index[signal_observed.eq(0)]
    zero_rows = reference.loc[reference["signal_offset"].isin(zero_signal_offsets)]
    if expected_zero_supervision_signals is not None:
        _require(
            len(zero_signal_offsets) == int(expected_zero_supervision_signals),
            "formal zero-supervision signal count drift",
        )
    if expected_zero_minute_slot is not None:
        _require(
            set(zero_rows["minute_slot"].astype(int))
            == {int(expected_zero_minute_slot)},
            "formal zero-supervision minute-slot drift",
        )
    return {
        "rows": len(reference),
        "observed_rows": int(reference["target_observed"].sum()),
        "zero_supervision_signals": len(zero_signal_offsets),
        "zero_supervision_minute_slots": sorted(
            {int(value) for value in zero_rows["minute_slot"]}
        ),
        "zero_supervision_execution_state_row_counts": {
            str(name): int(count)
            for name, count in zero_rows["execution_state"]
            .astype(str)
            .value_counts()
            .items()
            if int(count) > 0
        },
        "authoritative_reference_path": str(reference_path),
        "authoritative_reference_sha256": reference_sha256
        if reference_sha256 is not None
        else _sha256_file(reference_path),
        "exact_outcome_and_population_fields": True,
    }


def _assert_population_reference(
    candidate: pd.DataFrame,
    reference_path: Path,
    *,
    filters: Sequence[tuple[str, str, object]] | None = None,
    identity_mapping: Mapping[str, str] | None = None,
    signal_reference_column: str | None = None,
) -> dict[str, Any]:
    _require(
        reference_path.is_file(), f"full PIT reference is absent: {reference_path}"
    )
    mapping = {
        name: str((identity_mapping or {}).get(name, name)) for name in IDENTITY_COLUMNS
    }
    reference_columns = list(dict.fromkeys(mapping.values()))
    reference = pd.read_parquet(
        reference_path,
        columns=reference_columns,
        filters=list(filters) if filters else None,
    ).rename(columns={source: target for target, source in mapping.items()})
    current = candidate.loc[:, IDENTITY_COLUMNS].sort_values(
        list(IDENTITY_COLUMNS), ignore_index=True
    )
    expected = reference.sort_values(list(IDENTITY_COLUMNS), ignore_index=True)
    _require(
        not current.duplicated(list(IDENTITY_COLUMNS)).any(),
        "candidate population contains duplicate identities",
    )
    _require(
        not expected.duplicated(list(IDENTITY_COLUMNS)).any(),
        "full PIT reference contains duplicate identities",
    )
    _require(
        len(current) == len(expected)
        and np.array_equal(current.to_numpy(), expected.to_numpy()),
        "prediction population is not the exact full signal-time PIT reference",
    )
    maturity = {
        "audited": False,
        "dropped_rows": 0,
        "dropped_signal_cells": 0,
        "all_signal_cells_maturity_uniform": None,
    }
    maturity_filter = next(
        (
            item
            for item in (filters or [])
            if item[0] == "period_mature" and item[1] in ("==", "=") and item[2] is True
        ),
        None,
    )
    if maturity_filter is not None:
        reference_signal = signal_reference_column or mapping["calendar_index"]
        base_filters = [item for item in (filters or []) if item is not maturity_filter]
        all_reference = pd.read_parquet(
            reference_path,
            columns=list(
                dict.fromkeys([*reference_columns, "period_mature", reference_signal])
            ),
            filters=base_filters or None,
        )
        uniform = all_reference.groupby(reference_signal, sort=False)[
            "period_mature"
        ].nunique(dropna=False)
        _require(
            bool((uniform == 1).all()),
            "maturity purge is not made of complete signal cells",
        )
        dropped = all_reference.loc[~all_reference["period_mature"].astype(bool)]
        _require(
            not bool(dropped["period_mature"].astype(bool).any()),
            "maturity-purge reference is internally inconsistent",
        )
        maturity = {
            "audited": True,
            "dropped_rows": len(dropped),
            "dropped_signal_cells": int(dropped[reference_signal].nunique()),
            "all_signal_cells_maturity_uniform": True,
            "drop_reason": "complete_period_nonmature_signal_cells_only",
        }
    return {
        "rows": len(current),
        "reference_path": str(reference_path),
        "reference_sha256": _sha256_file(reference_path),
        "reference_filters": [list(value) for value in filters] if filters else [],
        "reference_identity_mapping": mapping,
        "maturity_purge": maturity,
        "exact_identity": True,
    }


def _metric_close(expected: object, observed: object, tolerance: float) -> bool:
    if expected is None or observed is None:
        return expected is None and observed is None
    if isinstance(expected, str) or isinstance(observed, str):
        return expected == observed
    if isinstance(expected, bool) or isinstance(observed, bool):
        return bool(expected) is bool(observed)
    try:
        return bool(
            np.isclose(
                float(expected),
                float(observed),
                rtol=tolerance,
                atol=tolerance,
                equal_nan=False,
            )
        )
    except (TypeError, ValueError):
        return expected == observed


def _verify_reported_segment(
    reported: Mapping[str, Any],
    recomputed: EvaluationBundle,
    *,
    tolerance: float,
) -> None:
    fields = {
        "outcome_population": (
            "rows",
            "observed_rows",
            "censored_rows",
            "blocked_rows",
            "non_normal_rows",
            "observed_rate",
            "censored_rate",
            "blocked_rate",
            "non_normal_rate",
        ),
        "global": (
            "daily_rank_ic",
            "daily_rank_ic_block_lower_95",
            "top10_minus_middle",
            "top20_minus_middle",
            "top10_coverage",
            "top20_coverage",
        ),
        "residual_global": (
            "daily_rank_ic",
            "daily_rank_ic_block_lower_95",
            "top10_minus_middle",
            "top20_minus_middle",
        ),
        "within_industry": (
            "daily_rank_ic",
            "daily_rank_ic_block_lower_95",
            "eligible_rows",
            "eligible_industry_cells",
        ),
    }
    for component, names in fields.items():
        _require(
            component in reported, f"training manifest omitted component: {component}"
        )
        actual = recomputed.summary[component]
        for name in names:
            _require(
                name in reported[component],
                f"training manifest omitted metric: {component}/{name}",
            )
            _require(
                _metric_close(reported[component][name], actual[name], tolerance),
                f"training metric drift: {component}/{name}",
            )


def _comparison_identity(
    reported: Sequence[Mapping[str, Any]],
    recomputed: pd.DataFrame,
    *,
    tolerance: float,
) -> None:
    expected = pd.DataFrame(reported)
    keys = ["comparator", "segment", "metric"]
    fields = [
        "candidate_mean",
        "comparator_mean",
        "mean_delta",
        "block_lower_95",
        "block_two_sided_lower_95",
        "block_two_sided_upper_95",
    ]
    _require(not expected.empty, "training manifest omitted comparator results")
    left = expected.sort_values(keys, ignore_index=True)
    right = recomputed.sort_values(keys, ignore_index=True)
    _require(
        len(left) == len(right) and left[keys].equals(right[keys]),
        "training comparator result identity drift",
    )
    for field in fields:
        _require(
            field in left and field in right, f"comparator field is missing: {field}"
        )
        _require(
            bool(
                np.allclose(
                    left[field].to_numpy(dtype=np.float64),
                    right[field].to_numpy(dtype=np.float64),
                    rtol=tolerance,
                    atol=tolerance,
                )
            ),
            f"training comparator metric drift: {field}",
        )


def _assert_baseline_file_identity(
    config: Mapping[str, Any],
    root: Path,
    manifest_path: Path,
    manifest: Mapping[str, Any],
    *,
    immutable: Mapping[str, Any],
) -> dict[str, Any]:
    _require(
        manifest.get("schema_version")
        == "cross_sectional_alpha_v5_baseline_manifest_v1"
        and manifest.get("experiment_id") == FORMAL_EXPERIMENT_ID
        and manifest.get("decision") == "PASS_V5_EXACT_FULL_PIT_RIDGE_BASELINE"
        and manifest.get("config_sha256")
        == _sha256_file(
            root / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"
        )
        and manifest.get("preparation_manifest_sha256")
        == str(immutable["preparation_manifest"]["sha256"])
        and manifest.get("train_scalers_sha256")
        == str(immutable["train_scalers"]["sha256"])
        and manifest.get("gate_eligible") is True
        and manifest.get("population_policy") == "exact"
        and manifest.get("april_or_later_read") is False,
        "same-population Ridge manifest identity drift",
    )
    files = manifest.get("files")
    _require(isinstance(files, list) and files, "Ridge file inventory is absent")
    expected_names = {"manifest.json"}
    hashes: dict[str, str] = {}
    for item in files:
        _require(
            isinstance(item, Mapping)
            and isinstance(item.get("path"), str)
            and isinstance(item.get("sha256"), str),
            "Ridge file inventory item is incomplete",
        )
        name = str(item["path"])
        _require(Path(name).name == name, "Ridge inventory contains a nested path")
        path = manifest_path.parent / name
        _require(
            path.is_file()
            and path.stat().st_size == int(item["bytes"])
            and _sha256_file(path) == str(item["sha256"]),
            f"same-population Ridge byte drift: {name}",
        )
        expected_names.add(name)
        hashes[name] = str(item["sha256"])
    observed_names = {
        path.name for path in manifest_path.parent.iterdir() if path.is_file()
    }
    _require(
        observed_names == expected_names,
        "same-population Ridge file membership drift",
    )
    required_names = {
        "january_alpha_selection.csv",
        "diagnostic_baselines.json",
        *{
            f"{segment}_{suffix}"
            for segment in ("select_valid", "february", "march")
            for suffix in (
                "predictions.parquet",
                "signal_metrics.csv",
                "daily_metrics.csv",
            )
        },
    }
    _require(
        set(hashes) == required_names,
        "same-population Ridge required file set drift",
    )
    comparator = (
        config.get("evaluation", {})
        .get("comparators", {})
        .get("same_population_Ridge", {})
    )
    _require(
        comparator.get("population_policy") == "exact"
        and comparator.get("gate_eligible") is True,
        "formal Ridge comparator role drift",
    )
    for segment, value in comparator.get("prediction_files", {}).items():
        path = _path_beneath(root, str(value), label=f"Ridge/{segment}")
        _require(
            path.parent == manifest_path.parent
            and path.name in hashes
            and _sha256_file(path) == hashes[path.name],
            f"formal Ridge comparator is not bound by its manifest: {segment}",
        )
    # The producer writes Python float reprs to CSV.  Pandas' default C-parser
    # may shorten the final significant digits while parsing those bytes, which
    # makes a subsequently reconstructed selection key differ from the JSON
    # manifest even though both originated from the same float.  Preserve the
    # serialized float identity so the exact comparison below diagnoses real
    # selection drift rather than a CSV-parser round-trip artifact.
    alpha_table = pd.read_csv(
        manifest_path.parent / "january_alpha_selection.csv",
        float_precision="round_trip",
    )
    _require(
        len(alpha_table) > 0
        and alpha_table["global_step"].tolist()
        == alpha_table["supervised_update_step"].tolist()
        and alpha_table["supervised_update_step"].tolist()
        == list(range(1, len(alpha_table) + 1))
        and alpha_table["alpha"].tolist()
        == [
            float(value)
            for value in config["baselines"]["ridge"]["alpha_grid_mean_objective"]
        ],
        "Ridge January selector/supervised-step table drift",
    )
    alpha_rows = alpha_table.to_dict("records")
    try:
        selected, selection_key = select_checkpoint(
            alpha_rows, config["training"]["selection"]
        )
        fallback_used = False
        selection_mode = "strict_candidate_selector"
    except V5EvaluationError as error:
        _require(
            "no checkpoint satisfies" in str(error),
            "Ridge strict selector failed for an unexpected reason",
        )
        fallback = config["baselines"]["ridge"].get("no_positive_rank_ic_fallback")
        expected_fallback = {
            "enabled": True,
            "primary_field": "valid_top20_minus_middle",
            "top10_tiebreak_field": "valid_top10_minus_middle",
            "final_tiebreak": "smaller_alpha",
            "role": "baseline_identity_only_not_candidate_or_upstream_performance_gate",
        }
        _require(
            fallback == expected_fallback,
            "Ridge baseline-only fallback contract drift",
        )
        eligible: list[tuple[tuple[float, float, float], Mapping[str, Any]]] = []
        for row in alpha_rows:
            try:
                key = (
                    float(row["valid_top20_minus_middle"]),
                    float(row["valid_top10_minus_middle"]),
                    -float(row["alpha"]),
                )
            except (KeyError, TypeError, ValueError) as fallback_error:
                raise V5VerificationError(
                    "Ridge fallback row is incomplete"
                ) from fallback_error
            _require(
                bool(np.isfinite(key).all()) and float(row["alpha"]) > 0,
                "Ridge fallback row is non-finite",
            )
            eligible.append((key, row))
        _require(bool(eligible), "Ridge fallback has no alpha candidates")
        selection_key, selected = max(eligible, key=lambda value: value[0])
        fallback_used = True
        selection_mode = "baseline_only_top20_top10_smaller_alpha_fallback"
    _require(
        float(manifest.get("selected_alpha", float("nan"))) == float(selected["alpha"])
        and manifest.get("selection_key") == list(selection_key)
        and manifest.get("fallback_due_no_positive_rank_ic") is fallback_used
        and manifest.get("selection_mode") == selection_mode
        and manifest.get("baseline_performance_is_not_an_upstream_gate") is True
        and manifest.get("selection_period") == "select_valid_January_only",
        "Ridge selected alpha does not match independent supervised-step selection",
    )
    return {
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "files": hashes,
        "selected_alpha": float(selected["alpha"]),
        "selection_key": list(selection_key),
        "selection_mode": selection_mode,
    }


def _assert_supporting_file_inventory(
    directory: Path,
    manifest: Mapping[str, Any],
    *,
    required_paths: Sequence[str],
    label: str,
) -> dict[str, str]:
    """Verify every non-manifest supporting byte and exact directory membership."""

    directory = directory.resolve()
    supplied = manifest.get("files")
    _require(isinstance(supplied, list), f"{label} supporting file inventory is absent")
    identities: dict[str, str] = {}
    for item in supplied:
        _require(
            isinstance(item, Mapping)
            and set(item) == {"path", "bytes", "sha256"}
            and isinstance(item.get("path"), str)
            and isinstance(item.get("bytes"), int)
            and int(item["bytes"]) >= 0
            and isinstance(item.get("sha256"), str),
            f"{label} supporting file identity is incomplete",
        )
        relative = str(item["path"])
        _require(
            relative != "manifest.json"
            and not Path(relative).is_absolute()
            and Path(relative).as_posix() == relative
            and relative not in identities,
            f"{label} supporting file path is invalid or duplicated: {relative}",
        )
        path = _path_beneath(directory, relative, label=f"{label}/{relative}")
        _require(
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_size == int(item["bytes"])
            and _sha256_file(path) == str(item["sha256"]),
            f"{label} supporting file byte drift: {relative}",
        )
        identities[relative] = str(item["sha256"])
    actual = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path.relative_to(directory).as_posix() != "manifest.json"
    }
    _require(
        actual == set(identities),
        f"{label} supporting file membership drift",
    )
    _require(
        {str(value) for value in required_paths}.issubset(identities),
        f"{label} omitted a required supporting file",
    )
    return identities


def _assert_metric_mapping(
    reported: object,
    recomputed: Mapping[str, Any],
    *,
    tolerance: float,
    label: str,
) -> None:
    _require(isinstance(reported, Mapping), f"{label} metric mapping is absent")
    _require(set(reported) == set(recomputed), f"{label} metric field set drift")
    for name, expected in recomputed.items():
        if isinstance(expected, Mapping):
            _assert_metric_mapping(
                reported[name],
                expected,
                tolerance=tolerance,
                label=f"{label}/{name}",
            )
            continue
        _require(
            _metric_close(reported[name], expected, tolerance),
            f"{label} metric drift: {name}",
        )


def _sanity_daily_metrics(
    path: Path,
    *,
    stage: str,
    start: str,
    end: str,
    bootstrap: BootstrapSpec,
) -> tuple[dict[str, Any], dict[str, int]]:
    frame = pd.read_csv(path)
    required = {
        "date",
        "rank_ic",
        "balanced_accuracy",
        "balanced_accuracy_centered",
        "stage",
    }
    _require(
        not frame.empty and required.issubset(frame.columns),
        f"sanity {stage} daily CSV schema drift",
    )
    _require(
        not frame["date"].duplicated().any()
        and frame["date"].astype(str).tolist()
        == sorted(frame["date"].astype(str).tolist())
        and bool(frame["date"].astype(str).ge(start).all())
        and bool(frame["date"].astype(str).lt(end).all())
        and set(frame["stage"].astype(str)) == {stage},
        f"sanity {stage} daily date/stage identity drift",
    )
    rank = pd.to_numeric(frame["rank_ic"], errors="coerce").to_numpy(dtype=np.float64)
    balanced = pd.to_numeric(frame["balanced_accuracy"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    centered = pd.to_numeric(
        frame["balanced_accuracy_centered"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    _require(
        bool(np.isfinite(rank).all())
        and bool(np.isfinite(balanced).all())
        and bool(np.isfinite(centered).all())
        and bool(np.allclose(centered, balanced - 0.5, rtol=1e-12, atol=1e-12)),
        f"sanity {stage} daily metric identity drift",
    )
    rank_null = noncircular_moving_block_summary(rank, spec=bootstrap)
    balanced_null = noncircular_moving_block_summary(
        centered,
        spec=BootstrapSpec(**{**bootstrap.__dict__, "seed": bootstrap.seed + 1}),
    )
    metrics = {
        "daily_rank_ic": float(rank.mean()),
        "rank_ic_null": rank_null,
        "daily_balanced_accuracy": float(balanced.mean()),
        "balanced_accuracy_minus_half_null": balanced_null,
    }

    def direction(summary: Mapping[str, Any]) -> int:
        if float(summary["one_sided_lower_95"]) > 0:
            return 1
        if float(summary["one_sided_upper_95"]) < 0:
            return -1
        return 0

    return metrics, {
        "rank_ic_null": direction(rank_null),
        "balanced_accuracy_minus_half_null": direction(balanced_null),
    }


def _assert_sanity_gate(
    config: Mapping[str, Any],
    root: Path,
    manifest_path: Path,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Recompute both sanity controls from immutable supporting artifacts."""

    sanity = config.get("sanity")
    _require(isinstance(sanity, Mapping), "formal sanity contract is absent")
    null_spec = sanity.get("shuffled_label_null")
    overfit_spec = sanity.get("small_sample_overfit")
    _require(
        isinstance(null_spec, Mapping) and isinstance(overfit_spec, Mapping),
        "formal sanity subcontracts are absent",
    )
    seeds = [int(value) for value in null_spec.get("seeds", [])]
    _require(
        len(seeds) == 8
        and len(set(seeds)) == 8
        and null_spec.get("include_initialization_only") is True,
        "formal eight-seed/initialization-only null contract drift",
    )
    required_paths = ["small_sample_overfit_curve.json"] + [
        name
        for seed in seeds
        for name in (
            f"seed_{seed}.json",
            f"seed_{seed}_initial_daily.csv",
            f"seed_{seed}_trained_daily.csv",
        )
    ]
    file_hashes = _assert_supporting_file_inventory(
        manifest_path.parent,
        manifest,
        required_paths=required_paths,
        label="sanity",
    )

    audit_spec = sanity.get("outcome_audit_manifest")
    _require(isinstance(audit_spec, Mapping), "sanity outcome-audit contract is absent")
    audit_path = _assert_identity_file(root, audit_spec, label="sanity outcome audit")
    label_recomputation = manifest.get("label_recomputation")
    _require(
        isinstance(label_recomputation, Mapping)
        and label_recomputation.get("decision") == audit_spec.get("decision")
        and label_recomputation.get("manifest_sha256") == _sha256_file(audit_path)
        and label_recomputation.get("full_population_recomputation") is True,
        "sanity label recomputation identity drift",
    )

    curve_path = manifest_path.parent / "small_sample_overfit_curve.json"
    curve = json.loads(curve_path.read_text(encoding="utf-8"))
    _require(isinstance(curve, list) and len(curve) >= 2, "small-sample curve is empty")
    metric_names = (
        "total",
        "final_huber",
        "industry_huber",
        "residual_huber",
        "pairwise",
    )
    previous_step = -1
    for row in curve:
        _require(isinstance(row, Mapping), "small-sample curve row is invalid")
        step = row.get("step")
        values = np.asarray([row.get(name) for name in metric_names], dtype=np.float64)
        _require(
            isinstance(step, int)
            and step > previous_step
            and bool(np.isfinite(values).all())
            and bool((values >= 0).all()),
            "small-sample curve step/metric drift",
        )
        previous_step = step
    _require(
        int(curve[0]["step"]) == 0
        and int(curve[-1]["step"]) <= int(overfit_spec["maximum_steps"]),
        "small-sample curve bound drift",
    )
    initial = {name: float(curve[0][name]) for name in metric_names}
    final = {
        "step": int(curve[-1]["step"]),
        **{name: float(curve[-1][name]) for name in metric_names},
    }
    overfit = manifest.get("small_sample_overfit")
    _require(isinstance(overfit, Mapping), "small-sample overfit result is absent")
    _assert_metric_mapping(
        overfit.get("initial"), initial, tolerance=1e-12, label="small-sample initial"
    )
    _assert_metric_mapping(
        overfit.get("final"), final, tolerance=1e-12, label="small-sample final"
    )
    overfit_pass = bool(
        final["total"]
        < initial["total"]
        * float(overfit_spec["final_total_fraction_of_initial_maximum"])
        and final["final_huber"] < float(overfit_spec["final_final_huber_maximum"])
        and final["industry_huber"]
        < float(overfit_spec["final_industry_huber_maximum"])
        and final["residual_huber"]
        < float(overfit_spec["final_residual_huber_maximum"])
    )
    expected_overfit_decision = (
        "PASS_V5_SMALL_SAMPLE_OVERFIT"
        if overfit_pass
        else "FAIL_V5_SMALL_SAMPLE_OVERFIT_IMPLEMENTATION_INVESTIGATION"
    )
    _require(
        overfit.get("decision") == expected_overfit_decision
        and overfit.get("rows") == int(overfit_spec["fixed_observed_rows"])
        and float(overfit.get("dropout", float("nan")))
        == float(overfit_spec["dropout"])
        and overfit.get("steps") == final["step"]
        and float(overfit.get("runtime_seconds", 0.0)) > 0,
        "small-sample overfit decision/contract drift",
    )

    bootstrap_config = config.get("evaluation", {}).get("bootstrap", {})
    base_bootstrap = bootstrap_spec_from_mapping(bootstrap_config)
    _require(
        base_bootstrap.block_length == 5
        and _metric_close(
            base_bootstrap.lower_quantile,
            null_spec.get("one_sided_alpha"),
            1e-15,
        )
        and null_spec.get("block_identity")
        == "ordinary_noncircular_moving_block_by_trading_day",
        "sanity shuffled-label bootstrap contract drift",
    )
    bounds = _find_segment_bounds(config.get("time_protocol", {}), "select_valid")
    _require(bounds is not None, "sanity January bounds are absent")
    start, end = bounds
    stage_directions: dict[str, dict[str, list[int]]] = {
        stage: {
            "rank_ic_null": [],
            "balanced_accuracy_minus_half_null": [],
        }
        for stage in ("initialization_only", "shuffled_label_trained")
    }
    seed_results: list[dict[str, Any]] = []
    for seed in seeds:
        seed_path = manifest_path.parent / f"seed_{seed}.json"
        seed_result = json.loads(seed_path.read_text(encoding="utf-8"))
        _require(
            isinstance(seed_result, Mapping)
            and seed_result.get("seed") == seed
            and seed_result.get("training_rows") == int(null_spec["training_rows"])
            and seed_result.get("training_steps") == int(null_spec["training_steps"])
            and float(seed_result.get("runtime_seconds", 0.0)) > 0,
            f"sanity seed contract drift: {seed}",
        )
        bootstrap = BootstrapSpec(**{**base_bootstrap.__dict__, "seed": seed})
        for stage, suffix in (
            ("initialization_only", "initial"),
            ("shuffled_label_trained", "trained"),
        ):
            metrics, directions = _sanity_daily_metrics(
                manifest_path.parent / f"seed_{seed}_{suffix}_daily.csv",
                stage=stage,
                start=start,
                end=end,
                bootstrap=bootstrap,
            )
            _assert_metric_mapping(
                seed_result.get(stage),
                metrics,
                tolerance=float(config["evaluation"].get("metric_tolerance", 1e-10)),
                label=f"sanity seed {seed}/{stage}",
            )
            for metric, direction in directions.items():
                stage_directions[stage][metric].append(direction)
        seed_results.append(dict(seed_result))

    null_manifest = manifest.get("shuffled_label_null")
    _require(
        isinstance(null_manifest, Mapping)
        and null_manifest.get("initialization_only_included") is True
        and null_manifest.get("seeds") == seeds
        and null_manifest.get("seed_results") == seed_results
        and null_manifest.get("block_identity") == null_spec.get("block_identity")
        and null_manifest.get("horizon_minutes") == 120,
        "sanity shuffled-label manifest identity drift",
    )
    minimum = int(null_spec["repeatable_leakage_minimum_seeds_same_direction"])
    repeatability: dict[str, dict[str, dict[str, Any]]] = {}
    for stage, metrics in stage_directions.items():
        repeatability[stage] = {}
        for metric, directions in metrics.items():
            positive = directions.count(1)
            negative = directions.count(-1)
            repeatable = max(positive, negative) >= minimum
            repeatability[stage][metric] = {
                "positive_significant_seeds": positive,
                "negative_significant_seeds": negative,
                "repeatable_same_direction": repeatable,
            }
    _require(
        null_manifest.get("repeatable_direction_test")
        == repeatability["shuffled_label_trained"],
        "sanity trained shuffled-label repeatability drift",
    )
    trained_leak = any(
        value["repeatable_same_direction"]
        for value in repeatability["shuffled_label_trained"].values()
    )
    null_decision = (
        "FAIL_V5_REPEATABLE_SHUFFLED_LABEL_LEAKAGE_INVESTIGATION"
        if trained_leak
        else "PASS_V5_NO_REPEATABLE_SHUFFLED_LABEL_LEAKAGE"
    )
    _require(
        null_manifest.get("decision") == null_decision,
        "sanity shuffled-label decision drift (trained-only gate; initialization-only audited)",
    )
    sanity_pass = (
        label_recomputation.get("decision") == audit_spec.get("decision")
        and overfit_pass
        and not trained_leak
    )
    expected_decision = "PASS_V5_SANITY" if sanity_pass else "FAIL_V5_SANITY_STOP"
    _require(
        manifest.get("schema_version") == "cross_sectional_alpha_v5_sanity_manifest_v1"
        and manifest.get("experiment_id") == FORMAL_EXPERIMENT_ID
        and manifest.get("decision") == expected_decision
        and manifest.get("formal_model_training_executed") is False
        and manifest.get("refit_strategy_backtest_trading_remote_push_executed")
        is False,
        "sanity manifest decision drift",
    )
    return {
        "supporting_file_sha256": file_hashes,
        "small_sample_overfit_decision": expected_overfit_decision,
        "shuffled_label_null_decision": null_decision,
        "repeatability_by_stage": repeatability,
        "independently_recomputed_from_daily_csv": True,
    }


def _fresh_rank_comparable(value: Mapping[str, Any]) -> dict[str, Any]:
    names = (
        "config_sha256",
        "implementation_code_identity_sha256",
        "probe_runner_sha256",
        "data_identity",
        "world_size",
        "workers_per_rank",
        "probe_offset",
        "probe_signal_sequence",
        "signals_advanced_before_boundary",
        "boundary_clocks",
        "steps",
        "after_clocks",
        "reducer_ready_before_probe",
        "april_or_later_read",
    )
    return {name: value.get(name) for name in names}


def _is_sha256(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _fresh_clock(value: object, *, label: str) -> dict[str, int]:
    names = {
        "consumed_signal_count",
        "supervised_update_step",
        "zero_supervision_signals",
    }
    _require(
        isinstance(value, Mapping)
        and set(value) == names
        and all(
            isinstance(value[name], int)
            and not isinstance(value[name], bool)
            and value[name] >= 0
            for name in names
        ),
        f"fresh-resume {label} clock schema drift",
    )
    result = {name: int(value[name]) for name in names}
    _require(
        result["consumed_signal_count"]
        == result["supervised_update_step"] + result["zero_supervision_signals"],
        f"fresh-resume {label} dual-clock arithmetic drift",
    )
    return result


def _assert_fresh_rng_states(checkpoint: Mapping[str, Any], *, label: str) -> None:
    import torch

    states = checkpoint.get("rank_rng_states")
    _require(
        isinstance(states, list) and len(states) == 8,
        f"{label} rank RNG population drift",
    )
    for rank, state in enumerate(states):
        _require(
            isinstance(state, Mapping)
            and isinstance(state.get("python"), tuple)
            and isinstance(state.get("numpy"), tuple)
            and isinstance(state.get("torch_cpu"), torch.Tensor)
            and state["torch_cpu"].dtype == torch.uint8
            and state["torch_cpu"].ndim == 1
            and int(state["torch_cpu"].numel()) > 0
            and state.get("torch_cuda_device") == rank
            and isinstance(state.get("torch_cuda"), torch.Tensor)
            and state["torch_cuda"].dtype == torch.uint8
            and state["torch_cuda"].ndim == 1
            and int(state["torch_cuda"].numel()) > 0,
            f"{label} rank RNG content drift: {rank}",
        )


def _assert_fresh_step_sequence(
    value: Mapping[str, Any], *, phase: str, rank: int
) -> None:
    steps = value.get("steps")
    probe_offset = value.get("probe_offset")
    probe_signals = value.get("probe_signal_sequence")
    _require(
        isinstance(probe_offset, int)
        and not isinstance(probe_offset, bool)
        and probe_offset >= 0
        and isinstance(probe_signals, list)
        and len(probe_signals) == 2
        and all(
            isinstance(signal, int) and not isinstance(signal, bool)
            for signal in probe_signals
        )
        and probe_signals[0] != probe_signals[1]
        and isinstance(steps, list)
        and len(steps) == 2
        and [step.get("supervised") for step in steps] == [False, True]
        and [step.get("signal_id") for step in steps] == probe_signals,
        f"fresh-resume {phase} step sequence drift: {rank}",
    )
    boundary = _fresh_clock(
        value.get("boundary_clocks"), label=f"{phase}/rank-{rank}/boundary"
    )
    after = _fresh_clock(value.get("after_clocks"), label=f"{phase}/rank-{rank}/after")
    _require(
        boundary["consumed_signal_count"]
        == value.get("signals_advanced_before_boundary")
        == probe_offset,
        f"fresh-resume {phase} boundary offset drift: {rank}",
    )
    prior = boundary
    for index, step in enumerate(steps):
        _require(
            isinstance(step, Mapping),
            f"fresh-resume {phase} step payload drift: {rank}/{index}",
        )
        before = _fresh_clock(
            step.get("clocks_before"),
            label=f"{phase}/rank-{rank}/step-{index}/before",
        )
        current = _fresh_clock(
            step.get("clocks_after"),
            label=f"{phase}/rank-{rank}/step-{index}/after",
        )
        supervised = bool(step["supervised"])
        _require(
            before == prior
            and current["consumed_signal_count"] == before["consumed_signal_count"] + 1
            and current["supervised_update_step"]
            == before["supervised_update_step"] + int(supervised)
            and current["zero_supervision_signals"]
            == before["zero_supervision_signals"] + int(not supervised),
            f"fresh-resume {phase} clock transition drift: {rank}/{index}",
        )
        observed = step.get("global_observed_rows")
        loss = step.get("loss")
        loss_hex = step.get("loss_hex")
        gradient_hex = step.get("gradient_norm_hex")
        gradient_tree_sha = step.get("gradient_tree_sha256")
        if supervised:
            _require(
                isinstance(observed, int)
                and not isinstance(observed, bool)
                and observed > 0
                and isinstance(loss, (int, float))
                and not isinstance(loss, (bool, np.bool_))
                and np.isfinite(float(loss))
                and loss_hex == float(loss).hex()
                and isinstance(gradient_hex, str)
                and np.isfinite(float.fromhex(gradient_hex))
                and _is_sha256(gradient_tree_sha),
                f"fresh-resume {phase} supervised evidence drift: {rank}",
            )
        else:
            _require(
                observed == 0
                and loss is None
                and loss_hex is None
                and gradient_hex is None
                and gradient_tree_sha is None,
                f"fresh-resume {phase} zero-supervision evidence drift: {rank}",
            )
        batch = step.get("batch")
        _require(
            isinstance(batch, Mapping)
            and isinstance(batch.get("field_sha256"), Mapping)
            and batch.get("field_count") == len(batch["field_sha256"])
            and int(batch.get("field_count", 0)) > 0
            and all(_is_sha256(item) for item in batch["field_sha256"].values())
            and batch.get("all_fields_sha256")
            == _canonical_digest(batch["field_sha256"]),
            f"fresh-resume {phase} batch digest drift: {rank}",
        )
        prior = current
    _require(
        prior == after,
        f"fresh-resume {phase} terminal clock drift: {rank}",
    )


def _assert_fresh_resume_probe(config: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Independently verify the two-job bitwise checkpoint replay gate."""

    profile = config.get("runtime_profile")
    _require(isinstance(profile, Mapping), "fresh-resume profile contract is absent")
    _require(
        config.get("authority") == FORMAL_AUTHORITY,
        "fresh-resume execution authority drift",
    )
    spec = profile.get("fresh_process_resume_probe")
    _require(
        isinstance(spec, Mapping)
        and set(spec) == {"path", "decision"}
        and spec.get("decision") == "PASS_V5_FRESH_PROCESS_EXACT_RESUME_PROBE",
        "fresh-resume gate spec drift",
    )
    manifest_path = _path_beneath(
        root, str(spec["path"]), label="fresh-resume/manifest"
    )
    _require(manifest_path.is_file(), "fresh-resume manifest is absent")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    implementation = config.get("implementation_code_sha256")
    _require(isinstance(implementation, Mapping), "implementation identity is absent")
    implementation_digest = _canonical_digest(implementation)
    config_sha = _sha256_file(
        root / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"
    )
    _assert_code_binding(
        manifest,
        normalized=implementation,
        digest=implementation_digest,
        label="fresh-resume manifest",
    )
    world = int(config.get("training", {}).get("world_size", -1))
    workers = int(config.get("training", {}).get("workers_per_rank", -1))
    _require(world == 8 and workers == 8, "fresh-resume topology contract drift")
    required = [
        "resume_probe.pt",
        "reference_after.pt",
        "replay_after.pt",
        "replay_restored_boundary.pt",
        "reference_evidence.json",
        "replay_evidence.json",
        *[f"ranks/reference_rank_{rank}.json" for rank in range(world)],
        *[f"ranks/replay_rank_{rank}.json" for rank in range(world)],
    ]
    files = _assert_supporting_file_inventory(
        manifest_path.parent,
        manifest,
        required_paths=required,
        label="fresh-resume probe",
    )
    reference_path = manifest_path.parent / "reference_evidence.json"
    replay_path = manifest_path.parent / "replay_evidence.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    immutable = config.get("immutable_data_inputs")
    _require(isinstance(immutable, Mapping), "fresh-resume immutable identity absent")
    preparation_path = _path_beneath(
        root,
        str(immutable.get("preparation_manifest", {}).get("path", "")),
        label="fresh-resume/preparation",
    )
    preflight_path = _path_beneath(
        root,
        str(config.get("upstream_gates", {}).get("preflight", {}).get("path", "")),
        label="fresh-resume/preflight",
    )
    _require(
        preparation_path.is_file() and preflight_path.is_file(),
        "fresh-resume data/preflight evidence absent",
    )
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    preflight_spec = config["upstream_gates"]["preflight"]
    _require(
        _sha256_file(preparation_path)
        == str(immutable["preparation_manifest"]["sha256"])
        and preflight.get("decision") == preflight_spec["decision"]
        and preflight.get("config_sha256") == config_sha,
        "fresh-resume preparation/preflight identity drift",
    )
    _assert_code_binding(
        preflight,
        normalized=implementation,
        digest=implementation_digest,
        label="fresh-resume preflight",
    )
    expected_data_identity = {
        "materialization_config_sha256": immutable["materialization_config"]["sha256"],
        "materialization_manifest_sha256": immutable["materialization_manifest"][
            "sha256"
        ],
        "preparation_manifest_sha256": immutable["preparation_manifest"]["sha256"],
        "train_scalers_sha256": immutable["train_scalers"]["sha256"],
        "train_reference_sha256": preparation.get("train_reference_sha256"),
        "train_outcome_sha256": preparation.get("train_outcome_sha256"),
        "sampler_population_sha256": preflight.get("sampler_population_sha256"),
    }
    data_identity = reference.get("data_identity")
    _require(
        isinstance(data_identity, Mapping)
        and set(data_identity) == {*expected_data_identity, "calendar_size"}
        and all(
            data_identity.get(name) == expected
            for name, expected in expected_data_identity.items()
        )
        and isinstance(data_identity.get("calendar_size"), int)
        and int(data_identity["calendar_size"]) > 0,
        "fresh-resume accepted data identity drift",
    )
    expected_deterministic = {
        "cublas_workspace_config": config["training"]["cublas_workspace_config"],
        "torch_deterministic_algorithms": config["training"][
            "torch_deterministic_algorithms"
        ],
        "torch_deterministic_warn_only": config["training"][
            "torch_deterministic_warn_only"
        ],
        "cudnn_benchmark": config["training"]["cudnn_benchmark"],
        "bitwise_exact_resume": config["training"]["bitwise_exact_resume"],
    }
    reducer_priming_contract = config["training"]["distributed_execution"][
        "fresh_resume_reducer_priming"
    ]
    expected_replay_priming = {
        "applied": True,
        "forward_backward_passes": int(
            reducer_priming_contract["forward_backward_passes"]
        ),
        "synthetic_rows_per_rank": int(
            reducer_priming_contract["synthetic_rows_per_rank"]
        ),
        "precision": str(reducer_priming_contract["precision"]),
        "optimizer_steps": int(reducer_priming_contract["optimizer_steps"]),
        "before_has_rebuilt_buckets": False,
        "after_has_rebuilt_buckets": True,
        "model_state_unchanged": True,
        "optimizer_state_empty": True,
        "all_gradients_none": True,
        "scheduler_steps": 0,
        "sampler_advances": 0,
        "consumed_signal_clock_advances": 0,
        "supervised_update_clock_advances": 0,
        "restore_required_after_priming": True,
        "checkpoint_and_rank_rng_restored_after_priming": True,
        "post_restore_full_checkpoint_tree_exact": True,
    }
    runner_sha = str(implementation["fresh_resume_runner"]["sha256"])
    train_period = list(config["time_protocol"]["train"])
    _require(
        manifest.get("schema_version")
        == "cross_sectional_alpha_v5_fresh_resume_manifest_v2"
        and manifest.get("experiment_id") == FORMAL_EXPERIMENT_ID
        and manifest.get("config_sha256") == config_sha
        and manifest.get("implementation_code_identity_sha256") == implementation_digest
        and manifest.get("probe_runner_sha256") == runner_sha
        and manifest.get("deterministic_execution") == expected_deterministic
        and manifest.get("world_size_each_job") == world == 8
        and manifest.get("workers_per_rank") == workers == 8
        and manifest.get("precision") == "BF16"
        and manifest.get("probe_sequence") == ["zero_supervision", "supervised"]
        and manifest.get("fresh_resume_reducer_priming_all_ranks") is True
        and manifest.get("fresh_resume_reducer_priming_contract")
        == reducer_priming_contract
        and manifest.get("restored_boundary_tree_exact") is True
        and manifest.get("reducer_ready_before_probe") is True
        and isinstance(manifest.get("reference_job_uuid"), str)
        and isinstance(manifest.get("replay_job_uuid"), str)
        and manifest.get("reference_job_uuid") != manifest.get("replay_job_uuid")
        and manifest.get("train_period") == train_period
        and manifest.get("april_or_later_read") is False
        and manifest.get("bounded_resume_probe_updates_executed") is True
        and manifest.get("formal_candidate_training_executed") is False
        and manifest.get("refit_strategy_backtest_trading_remote_push_executed")
        is False
        and manifest.get("reference_evidence_sha256") == _sha256_file(reference_path)
        and manifest.get("replay_evidence_sha256") == _sha256_file(replay_path),
        "fresh-resume manifest identity drift",
    )
    _assert_code_binding(
        reference,
        normalized=implementation,
        digest=implementation_digest,
        label="fresh-resume reference",
    )
    _require(
        reference.get("schema_version")
        == "cross_sectional_alpha_v5_fresh_resume_reference_v2"
        and reference.get("decision") == "READY_FOR_V5_FRESH_PROCESS_REPLAY"
        and reference.get("config_sha256") == config_sha
        and reference.get("implementation_code_identity_sha256")
        == implementation_digest
        and reference.get("probe_runner_sha256") == runner_sha
        and reference.get("deterministic_execution") == expected_deterministic
        and reference.get("world_size") == world
        and reference.get("workers_per_rank") == workers
        and reference.get("train_period") == train_period
        and reference.get("reducer_priming") == {"applied": False}
        and reference.get("reducer_ready_before_probe") is True
        and reference.get("reducer_maturity_source")
        == "natural_supervised_backward"
        and reference.get("april_or_later_read") is False,
        "fresh-resume reference identity drift",
    )
    _assert_code_binding(
        replay,
        normalized=implementation,
        digest=implementation_digest,
        label="fresh-resume replay",
    )
    _require(
        replay.get("schema_version")
        == "cross_sectional_alpha_v5_fresh_resume_replay_v2"
        and replay.get("decision") == spec["decision"]
        and replay.get("experiment_id") == FORMAL_EXPERIMENT_ID
        and replay.get("reference_job_uuid") == reference.get("job_uuid")
        and replay.get("job_uuid") == manifest.get("replay_job_uuid")
        and replay.get("config_sha256") == config_sha
        and replay.get("implementation_code_identity_sha256") == implementation_digest
        and replay.get("probe_runner_sha256") == runner_sha
        and replay.get("deterministic_execution") == expected_deterministic
        and replay.get("world_size") == world
        and replay.get("workers_per_rank") == workers
        and replay.get("train_period") == train_period
        and replay.get("fresh_resume_reducer_priming_all_ranks") is True
        and replay.get("fresh_resume_reducer_priming_contract")
        == reducer_priming_contract
        and replay.get("restored_boundary_tree_exact") is True
        and replay.get("reducer_ready_before_probe") is True
        and replay.get("april_or_later_read") is False,
        "fresh-resume replay identity drift",
    )
    checkpoint_names = (
        "resume_probe.pt",
        "reference_after.pt",
        "replay_after.pt",
        "replay_restored_boundary.pt",
    )
    expected_checkpoint_hashes = (
        manifest.get("boundary_checkpoint_sha256"),
        manifest.get("reference_after_sha256"),
        manifest.get("replay_after_sha256"),
        manifest.get("replay_restored_boundary_sha256"),
    )
    for name, digest in zip(checkpoint_names, expected_checkpoint_hashes, strict=True):
        _require(
            files[name] == digest,
            f"fresh-resume checkpoint hash drift: {name}",
        )
    _require(
        reference.get("resume_probe_sha256") == files["resume_probe.pt"]
        and reference.get("reference_after_sha256") == files["reference_after.pt"]
        and replay.get("replay_after_sha256") == files["replay_after.pt"]
        and replay.get("replay_restored_boundary_sha256")
        == files["replay_restored_boundary.pt"],
        "fresh-resume nested checkpoint hash drift",
    )
    reference_ranks: list[Mapping[str, Any]] = []
    replay_ranks: list[Mapping[str, Any]] = []
    for phase, destination in (
        ("reference", reference_ranks),
        ("replay", replay_ranks),
    ):
        for rank in range(world):
            path = manifest_path.parent / "ranks" / f"{phase}_rank_{rank}.json"
            value = json.loads(path.read_text(encoding="utf-8"))
            _require(
                value.get("schema_version")
                == "cross_sectional_alpha_v5_fresh_resume_rank_evidence_v2"
                and value.get("phase") == phase
                and value.get("rank") == rank
                and value.get("world_size") == world
                and value.get("workers_per_rank") == workers
                and value.get("config_sha256") == config_sha
                and value.get("implementation_code_identity_sha256")
                == implementation_digest
                and value.get("probe_runner_sha256") == runner_sha
                and value.get("reducer_ready_before_probe") is True
                and value.get("april_or_later_read") is False,
                f"fresh-resume {phase} rank evidence drift: {rank}",
            )
            process = value.get("process_identity")
            process_keys = {
                "rank",
                "local_rank",
                "pid",
                "parent_pid",
                "process_start_time_ticks",
                "boot_id",
                "hostname",
                "python_executable",
                "cmdline_sha256",
                "torchelastic_run_id",
            }
            _require(
                value.get("job_uuid")
                == (reference if phase == "reference" else replay).get("job_uuid")
                and isinstance(process, Mapping)
                and set(process) == process_keys
                and process.get("rank") == rank
                and process.get("local_rank") == rank
                and isinstance(process.get("pid"), int)
                and not isinstance(process.get("pid"), bool)
                and int(process["pid"]) > 0
                and isinstance(process.get("parent_pid"), int)
                and not isinstance(process.get("parent_pid"), bool)
                and int(process["parent_pid"]) > 0
                and isinstance(process.get("process_start_time_ticks"), int)
                and not isinstance(process.get("process_start_time_ticks"), bool)
                and int(process["process_start_time_ticks"]) > 0
                and isinstance(process.get("hostname"), str)
                and bool(process["hostname"])
                and isinstance(process.get("boot_id"), str)
                and bool(process["boot_id"])
                and isinstance(process.get("python_executable"), str)
                and Path(process["python_executable"]).is_absolute()
                and _is_sha256(process.get("cmdline_sha256"))
                and (
                    process.get("torchelastic_run_id") is None
                    or isinstance(process.get("torchelastic_run_id"), str)
                ),
                f"fresh-resume {phase} process identity drift: {rank}",
            )
            _assert_fresh_step_sequence(value, phase=phase, rank=rank)
            expected_priming = (
                {"applied": False}
                if phase == "reference"
                else expected_replay_priming
            )
            _require(
                value.get("reducer_priming") == expected_priming,
                f"fresh-resume {phase} reducer priming evidence drift: {rank}",
            )
            destination.append(value)
    expected_reference_rank_hashes = {
        str(rank): files[f"ranks/reference_rank_{rank}.json"] for rank in range(world)
    }
    expected_replay_rank_hashes = {
        str(rank): files[f"ranks/replay_rank_{rank}.json"] for rank in range(world)
    }
    _require(
        reference.get("rank_evidence_sha256") == expected_reference_rank_hashes
        and replay.get("rank_evidence_sha256") == expected_replay_rank_hashes,
        "fresh-resume nested rank evidence hash drift",
    )
    evidence_exact = all(
        _fresh_rank_comparable(old) == _fresh_rank_comparable(new)
        for old, new in zip(reference_ranks, replay_ranks, strict=True)
    )
    _require(
        evidence_exact,
        "fresh-resume per-rank batch/loss/clock replay drift",
    )
    reference_rank_zero = reference_ranks[0]
    replay_rank_zero = replay_ranks[0]
    shared_summary_fields = (
        "data_identity",
        "probe_offset",
        "probe_signal_sequence",
        "boundary_clocks",
        "after_clocks",
        "reducer_ready_before_probe",
    )
    _require(
        all(
            reference.get(name) == reference_rank_zero.get(name)
            and replay.get(name) == replay_rank_zero.get(name)
            and manifest.get(name) == reference_rank_zero.get(name)
            for name in shared_summary_fields
        )
        and all(
            _fresh_rank_comparable(reference_rank_zero).get(name)
            == _fresh_rank_comparable(value).get(name)
            for value in reference_ranks[1:]
            for name in (
                "data_identity",
                "world_size",
                "workers_per_rank",
                "probe_offset",
                "probe_signal_sequence",
                "signals_advanced_before_boundary",
                "boundary_clocks",
                "after_clocks",
                "reducer_ready_before_probe",
                "april_or_later_read",
            )
        ),
        "fresh-resume summary/rank identity drift",
    )
    process_fields = ("hostname", "boot_id", "pid", "process_start_time_ticks")
    reference_processes = {
        tuple(value["process_identity"].get(name) for name in process_fields)
        for value in reference_ranks
    }
    replay_processes = {
        tuple(value["process_identity"].get(name) for name in process_fields)
        for value in replay_ranks
    }
    process_disjoint = bool(
        len(reference_processes) == world
        and len(replay_processes) == world
        and reference_processes.isdisjoint(replay_processes)
        and reference.get("job_uuid") != replay.get("job_uuid")
    )
    reference_cmdline_hashes = {
        value["process_identity"]["cmdline_sha256"] for value in reference_ranks
    }
    replay_cmdline_hashes = {
        value["process_identity"]["cmdline_sha256"] for value in replay_ranks
    }
    _require(
        len(reference_cmdline_hashes) == 1
        and len(replay_cmdline_hashes) == 1
        and reference_cmdline_hashes.isdisjoint(replay_cmdline_hashes),
        "fresh-resume phase command identity drift",
    )
    _require(
        manifest.get("reference_job_uuid") == reference.get("job_uuid")
        and reference.get("rank_process_identities")
        == [value["process_identity"] for value in reference_ranks]
        and replay.get("rank_process_identities")
        == [value["process_identity"] for value in replay_ranks],
        "fresh-resume aggregate process identity drift",
    )
    boundary_checkpoint = _load_checkpoint(manifest_path.parent / "resume_probe.pt")
    replay_restored_boundary = _load_checkpoint(
        manifest_path.parent / "replay_restored_boundary.pt"
    )
    reference_after = _load_checkpoint(manifest_path.parent / "reference_after.pt")
    replay_after = _load_checkpoint(manifest_path.parent / "replay_after.pt")
    checkpoint_contract = {
        "data_identity": reference.get("data_identity"),
        "world_size": world,
        "full_population_signals_per_epoch": preflight.get("train_logical_signals"),
    }
    boundary_clock = _fresh_clock(
        reference.get("boundary_clocks"), label="aggregate/boundary"
    )
    after_clock = _fresh_clock(reference.get("after_clocks"), label="aggregate/after")
    _require(
        after_clock["consumed_signal_count"]
        == boundary_clock["consumed_signal_count"] + 2
        and after_clock["supervised_update_step"]
        == boundary_clock["supervised_update_step"] + 1
        and after_clock["zero_supervision_signals"]
        == boundary_clock["zero_supervision_signals"] + 1,
        "fresh-resume aggregate checkpoint transition drift",
    )
    probe_offset = int(reference["probe_offset"])
    sampler_seed = int(config["training"]["seed"])
    for label, checkpoint, expected_offset in (
        ("boundary", boundary_checkpoint, probe_offset),
        ("reference-after", reference_after, probe_offset + 2),
        ("replay-after", replay_after, probe_offset + 2),
    ):
        sampler = checkpoint.get("sampler_state")
        _require(
            isinstance(sampler, Mapping)
            and sampler.get("seed") == sampler_seed
            and sampler.get("epoch") == 0
            and sampler.get("next_signal_offset") == expected_offset,
            f"fresh-resume {label} sampler boundary drift",
        )
    _assert_checkpoint(
        boundary_checkpoint,
        config_sha256=config_sha,
        implementation_digest=implementation_digest,
        contract=checkpoint_contract,
        expected_supervised_step=boundary_clock["supervised_update_step"],
        expected_consumed=boundary_clock["consumed_signal_count"],
        expected_history=[],
        label="fresh-resume boundary",
    )
    _assert_fresh_rng_states(
        boundary_checkpoint, label="fresh-resume boundary checkpoint"
    )
    _assert_checkpoint(
        replay_restored_boundary,
        config_sha256=config_sha,
        implementation_digest=implementation_digest,
        contract=checkpoint_contract,
        expected_supervised_step=boundary_clock["supervised_update_step"],
        expected_consumed=boundary_clock["consumed_signal_count"],
        expected_history=[],
        label="fresh-resume replay-restored-boundary",
    )
    _assert_fresh_rng_states(
        replay_restored_boundary,
        label="fresh-resume replay-restored-boundary checkpoint",
    )
    for label, checkpoint in (
        ("fresh-resume reference-after", reference_after),
        ("fresh-resume replay-after", replay_after),
    ):
        _assert_checkpoint(
            checkpoint,
            config_sha256=config_sha,
            implementation_digest=implementation_digest,
            contract=checkpoint_contract,
            expected_supervised_step=after_clock["supervised_update_step"],
            expected_consumed=after_clock["consumed_signal_count"],
            expected_history=[],
            label=label,
        )
        _assert_fresh_rng_states(checkpoint, label=f"{label} checkpoint")
    checkpoint_exact = _exact_tree_equal(reference_after, replay_after)
    restored_boundary_exact = _exact_tree_equal(
        boundary_checkpoint, replay_restored_boundary
    )
    reducer_priming_exact = bool(
        all(
            value.get("reducer_priming") == {"applied": False}
            for value in reference_ranks
        )
        and all(
            value.get("reducer_priming") == expected_replay_priming
            for value in replay_ranks
        )
    )
    expected_decision = (
        "PASS_V5_FRESH_PROCESS_EXACT_RESUME_PROBE"
        if checkpoint_exact
        and restored_boundary_exact
        and evidence_exact
        and reducer_priming_exact
        and process_disjoint
        else "FAIL_V5_FRESH_PROCESS_EXACT_RESUME_PROBE"
    )
    two_jobs = bool(
        process_disjoint and reference.get("job_uuid") != replay.get("job_uuid")
    )
    _require(
        manifest.get("decision") == expected_decision == spec["decision"]
        and manifest.get("checkpoint_tree_exact") is checkpoint_exact
        and manifest.get("restored_boundary_tree_exact")
        is restored_boundary_exact
        and manifest.get("per_rank_batch_loss_clock_evidence_exact") is True
        and manifest.get("fresh_resume_reducer_priming_all_ranks")
        is reducer_priming_exact
        and manifest.get("process_identities_disjoint") is process_disjoint
        and manifest.get("two_independent_torchrun_jobs") is two_jobs
        and replay.get("checkpoint_tree_exact") is checkpoint_exact
        and replay.get("restored_boundary_tree_exact") is restored_boundary_exact
        and replay.get("per_rank_batch_loss_clock_evidence_exact") is True
        and replay.get("fresh_resume_reducer_priming_all_ranks")
        is reducer_priming_exact
        and replay.get("process_identities_disjoint") is process_disjoint,
        "fresh-resume terminal decision/evidence drift",
    )
    return {
        "decision": expected_decision,
        "manifest_sha256": _sha256_file(manifest_path),
        "supporting_file_sha256": files,
        "checkpoint_resume_exact": checkpoint_exact,
        "restored_boundary_tree_exact": restored_boundary_exact,
        "per_rank_batch_loss_clock_evidence_exact": evidence_exact,
        "fresh_resume_reducer_priming_all_ranks": reducer_priming_exact,
        "fresh_resume_reducer_priming_contract": reducer_priming_contract,
        "process_identities_disjoint": process_disjoint,
        "two_independent_torchrun_jobs": two_jobs,
    }


def _assert_runtime_profile_gate(
    config: Mapping[str, Any],
    root: Path,
    manifest_path: Path,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit the real eight-GPU BF16/resume and steady-host profile."""

    profile = config.get("runtime_profile")
    training = config.get("training")
    _require(
        isinstance(profile, Mapping) and isinstance(training, Mapping),
        "runtime profile contract is absent",
    )
    fresh_resume = _assert_fresh_resume_probe(config, root)
    file_hashes = _assert_supporting_file_inventory(
        manifest_path.parent,
        manifest,
        required_paths=("resume_probe.pt",),
        label="runtime profile",
    )
    world = int(profile.get("required_world_size", -1))
    workers = int(training.get("workers_per_rank", -1))
    loader_pools = 2
    total_profile_workers = workers * loader_pools * world
    precision = str(profile.get("required_precision", ""))
    minimum_workers = int(profile.get("minimum_workers_per_rank", -1))
    _require(
        world == 8
        and int(training.get("world_size", -1)) == world
        and manifest.get("world_size") == world
        and precision == "BF16"
        and training.get("precision") == precision
        and manifest.get("precision") == precision
        and workers >= 2
        and workers >= minimum_workers
        and manifest.get("workers_per_rank") == workers
        and manifest.get("persistent_loader_pools_per_rank") == loader_pools
        and manifest.get("total_worker_processes") == total_profile_workers,
        "runtime eight-GPU/BF16/DataLoader topology drift",
    )
    warmup = int(profile.get("warmup_logical_signals", -1))
    measured = int(profile.get("measured_logical_signals", -1))
    minimum_batches = int(
        profile.get("minimum_train_batches_per_worker_before_measurement", -1)
    )
    probe_sequence = profile.get("exact_resume_probe_sequence")
    _require(
        warmup > 0
        and measured > 0
        and minimum_batches > 0
        and warmup >= workers * minimum_batches
        and manifest.get("warmup_logical_signals") == warmup
        and manifest.get("measured_logical_signals") == measured
        and manifest.get("minimum_train_batches_per_worker_before_measurement")
        == minimum_batches
        and profile.get("profile_one_full_fixed_january_validation") is True
        and profile.get("require_train_and_validation_worker_pools_alive") is True
        and profile.get("exact_resume_probe_next_signals") == 2
        and probe_sequence == ["zero_supervision", "supervised"]
        and isinstance(manifest.get("resume_probe_zero_signal"), int)
        and isinstance(manifest.get("resume_probe_following_supervised_signal"), int)
        and manifest.get("resume_probe_zero_signal")
        != manifest.get("resume_probe_following_supervised_signal"),
        "runtime warmup/measurement/resume-probe contract drift",
    )

    preflight_spec = config.get("upstream_gates", {}).get("preflight")
    _require(
        isinstance(preflight_spec, Mapping), "runtime preflight contract is absent"
    )
    preflight_path = _path_beneath(
        root, str(preflight_spec.get("path", "")), label="runtime/preflight"
    )
    _require(preflight_path.is_file(), "runtime preflight manifest is absent")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    materialization_identity = config.get("immutable_data_inputs", {}).get(
        "materialization_manifest"
    )
    materialization_path = _assert_identity_file(
        root, materialization_identity, label="runtime materialization manifest"
    )
    materialization = json.loads(materialization_path.read_text(encoding="utf-8"))
    logical_per_epoch = int(manifest.get("formal_logical_signals_per_epoch", -1))
    supervised_per_epoch = int(manifest.get("formal_supervised_updates_per_epoch", -1))
    zero_per_epoch = int(manifest.get("formal_zero_supervision_signals_per_epoch", -1))
    expected_zero = int(
        config.get("population", {})
        .get("zero_supervision_signal_contract", {})
        .get("train", -1)
    )
    _require(
        preflight.get("decision") == preflight_spec.get("decision")
        and logical_per_epoch == int(preflight.get("train_logical_signals", -1))
        and zero_per_epoch == int(preflight.get("zero_supervision_signals", -1))
        and zero_per_epoch == expected_zero
        and supervised_per_epoch == logical_per_epoch - zero_per_epoch
        and logical_per_epoch > 0
        and supervised_per_epoch > 0,
        "runtime formal logical/supervised/zero count drift",
    )

    environment = manifest.get("environment")
    environment_fields = {
        "python",
        "python_implementation",
        "python_executable",
        "torch",
        "cuda_runtime",
        "cudnn",
        "numpy",
        "pandas",
        "pyarrow",
        "gpu_models",
        "world_size",
        "workers_per_rank_per_loader",
        "persistent_loader_pools_per_rank",
        "total_worker_processes",
        "provider_symbol_cache_capacity",
        "provider_arrays_per_cached_symbol",
        "estimated_vm_maps_per_worker",
        "host_vm_max_map_count",
        "estimated_vm_map_margin_per_worker",
        "estimated_vm_map_fraction_per_worker",
        "nofile_soft_limit",
        "nofile_hard_limit",
        "cublas_workspace_config",
        "torch_deterministic_algorithms",
        "torch_deterministic_warn_only",
        "cudnn_benchmark",
    }
    _require(
        isinstance(environment, Mapping) and environment_fields.issubset(environment),
        "runtime host/environment evidence is incomplete",
    )
    cache = int(training.get("provider_symbol_cache_capacity", -1))
    arrays = int(environment.get("provider_arrays_per_cached_symbol", -1))
    vm_max = int(environment.get("host_vm_max_map_count", -1))
    estimated_maps = int(environment.get("estimated_vm_maps_per_worker", -1))
    margin = int(environment.get("estimated_vm_map_margin_per_worker", -1))
    fraction = float(environment.get("estimated_vm_map_fraction_per_worker", np.nan))
    nofile_soft = int(environment.get("nofile_soft_limit", -1))
    nofile_hard = int(environment.get("nofile_hard_limit", -1))
    estimated_safe = bool(
        cache > 0
        and arrays > 0
        and estimated_maps == cache * arrays
        and vm_max > 0
        and margin == vm_max - estimated_maps
        and margin > 0
        and np.isfinite(fraction)
        and 0 < fraction < 1
        and np.isclose(fraction, estimated_maps / vm_max, rtol=1e-12, atol=1e-12)
        and nofile_soft > 0
        and nofile_hard >= nofile_soft
    )
    deterministic_execution = {
        "cublas_workspace_config": training.get("cublas_workspace_config"),
        "torch_deterministic_algorithms": training.get(
            "torch_deterministic_algorithms"
        ),
        "torch_deterministic_warn_only": training.get("torch_deterministic_warn_only"),
        "cudnn_benchmark": training.get("cudnn_benchmark"),
        "bitwise_exact_resume": training.get("bitwise_exact_resume"),
    }
    _require(
        environment.get("world_size") == world
        and environment.get("workers_per_rank_per_loader") == workers
        and environment.get("persistent_loader_pools_per_rank") == loader_pools
        and environment.get("total_worker_processes") == total_profile_workers
        and environment.get("provider_symbol_cache_capacity") == cache
        and all(
            environment.get(name) == value
            for name, value in deterministic_execution.items()
            if name != "bitwise_exact_resume"
        )
        and manifest.get("deterministic_execution") == deterministic_execution
        and isinstance(environment.get("gpu_models"), list)
        and len(environment["gpu_models"]) >= world
        and manifest.get("estimated_vm_map_headroom_safe") is estimated_safe,
        "runtime estimated host-resource identity/safety drift",
    )

    resources = manifest.get("steady_state_process_resources_by_rank")
    expected_direct_workers = workers * loader_pools
    _require(
        isinstance(resources, list)
        and len(resources) == world
        and manifest.get("expected_direct_worker_processes_per_rank")
        == expected_direct_workers,
        "runtime steady-state rank resource inventory drift",
    )
    ranks: list[int] = []
    vma_fraction_limit = float(profile.get("maximum_process_vma_fraction", np.nan))
    fd_fraction_limit = float(profile.get("maximum_process_fd_fraction", np.nan))
    minimum_host_available_contract = int(
        profile.get("minimum_host_available_bytes", -1)
    )
    minimum_host_ratio = float(
        profile.get("minimum_host_available_to_profiled_tree_pss_ratio", np.nan)
    )
    page_size = int(manifest.get("smaps_page_size_bytes", -1))
    _require(
        np.isfinite(vma_fraction_limit)
        and 0 < vma_fraction_limit < 1
        and np.isfinite(fd_fraction_limit)
        and 0 < fd_fraction_limit < 1
        and minimum_host_available_contract > 0
        and np.isfinite(minimum_host_ratio)
        and minimum_host_ratio >= 1
        and page_size == int(os.sysconf("SC_PAGE_SIZE"))
        and manifest.get("maximum_process_vma_fraction") == vma_fraction_limit
        and manifest.get("maximum_process_fd_fraction") == fd_fraction_limit
        and manifest.get("minimum_host_available_bytes")
        == minimum_host_available_contract
        and manifest.get("minimum_host_available_to_profiled_tree_pss_ratio")
        == minimum_host_ratio,
        "runtime steady-state resource threshold contract drift",
    )
    actual_safe = True
    all_process_pids: list[int] = []
    event_fields = {"low", "high", "max", "oom", "oom_kill"}
    for value in resources:
        _require(isinstance(value, Mapping), "runtime rank resource row is invalid")
        processes = value.get("processes")
        worker_pids = value.get("direct_worker_pids")
        _require(
            isinstance(value.get("rank"), int)
            and isinstance(value.get("rank_pid"), int)
            and isinstance(worker_pids, list)
            and len(worker_pids) == expected_direct_workers
            and value.get("direct_worker_processes") == expected_direct_workers
            and isinstance(processes, list)
            and len(processes) == expected_direct_workers + 1,
            "runtime steady-state process topology drift",
        )
        ranks.append(int(value["rank"]))
        process_pids: list[int] = []
        rss_values: list[int] = []
        pss_values: list[int] = []
        uss_values: list[int] = []
        pss_anon_values: list[int] = []
        pss_file_values: list[int] = []
        pss_shmem_values: list[int] = []
        vma_values: list[int] = []
        fd_values: list[int] = []
        for process in processes:
            _require(
                isinstance(process, Mapping)
                and all(
                    isinstance(process.get(name), int)
                    for name in (
                        "pid",
                        "rss_bytes",
                        "pss_bytes",
                        "uss_bytes",
                        "pss_anon_bytes",
                        "pss_file_bytes",
                        "pss_shmem_bytes",
                        "private_hugetlb_bytes",
                        "status_vm_rss_bytes",
                        "virtual_bytes",
                        "threads",
                        "fd_count",
                        "vma_count",
                    )
                )
                and int(process["pid"]) > 0
                and int(process["rss_bytes"]) > 0
                and int(process["pss_bytes"]) > 0
                and int(process["uss_bytes"]) >= 0
                and int(process["pss_anon_bytes"]) >= 0
                and int(process["pss_file_bytes"]) >= 0
                and int(process["pss_shmem_bytes"]) >= 0
                and int(process["private_hugetlb_bytes"]) == 0
                and int(process["status_vm_rss_bytes"]) > 0
                and int(process["virtual_bytes"]) > 0
                and int(process["threads"]) > 0
                and int(process["fd_count"]) > 0
                and int(process["vma_count"]) > 0,
                "runtime steady-state process resource field drift",
            )
            _require(
                isinstance(process.get("cgroup_v2_path"), str)
                and str(process["cgroup_v2_path"]).startswith("/"),
                "runtime process cgroup v2 identity is missing",
            )
            process_pids.append(int(process["pid"]))
            rss_values.append(int(process["rss_bytes"]))
            pss_values.append(int(process["pss_bytes"]))
            uss_values.append(int(process["uss_bytes"]))
            pss_anon_values.append(int(process["pss_anon_bytes"]))
            pss_file_values.append(int(process["pss_file_bytes"]))
            pss_shmem_values.append(int(process["pss_shmem_bytes"]))
            vma_values.append(int(process["vma_count"]))
            fd_values.append(int(process["fd_count"]))
            actual_safe = actual_safe and bool(
                int(process["uss_bytes"]) <= int(process["pss_bytes"]) + page_size
                and int(process["pss_bytes"]) <= int(process["rss_bytes"]) + page_size
                and abs(
                    int(process["pss_bytes"])
                    - int(process["pss_anon_bytes"])
                    - int(process["pss_file_bytes"])
                    - int(process["pss_shmem_bytes"])
                )
                <= page_size
            )
        all_process_pids.extend(process_pids)
        cgroup = value.get("cgroup_v2")
        _require(
            isinstance(cgroup, Mapping)
            and cgroup.get("version") == 2
            and isinstance(cgroup.get("leaf_path"), str)
            and str(cgroup["leaf_path"]).startswith("/")
            and isinstance(cgroup.get("levels"), list)
            and bool(cgroup["levels"])
            and isinstance(cgroup.get("effective_headroom_bytes"), int)
            and isinstance(cgroup.get("effective_headroom_source"), str)
            and isinstance(cgroup.get("maximum_swap_current_bytes"), int)
            and isinstance(cgroup.get("events_local_deltas_zero"), bool),
            "runtime cgroup v2 evidence is incomplete",
        )
        levels = cgroup["levels"]
        _require(
            levels[0].get("path") == cgroup["leaf_path"]
            and all(
                process.get("cgroup_v2_path") == cgroup["leaf_path"]
                for process in processes
            ),
            "runtime process/cgroup v2 leaf identity drift",
        )
        level_paths: list[str] = []
        headroom_candidates = [
            (int(value.get("host_mem_available_bytes", -1)), "host_mem_available")
        ]
        maximum_swap = 0
        events_zero = True
        for level in levels:
            _require(
                isinstance(level, Mapping)
                and isinstance(level.get("path"), str)
                and str(level["path"]).startswith("/")
                and isinstance(level.get("memory_current_bytes"), int)
                and int(level["memory_current_bytes"]) >= 0
                and (
                    level.get("memory_max_bytes") is None
                    or isinstance(level.get("memory_max_bytes"), int)
                )
                and (
                    level.get("memory_high_bytes") is None
                    or isinstance(level.get("memory_high_bytes"), int)
                )
                and isinstance(level.get("memory_swap_current_bytes"), int)
                and int(level["memory_swap_current_bytes"]) >= 0
                and (
                    level.get("memory_swap_max_bytes") is None
                    or isinstance(level.get("memory_swap_max_bytes"), int)
                ),
                "runtime cgroup v2 level fields are incomplete",
            )
            level_paths.append(str(level["path"]))
            current = int(level["memory_current_bytes"])
            for field in ("memory_max_bytes", "memory_high_bytes"):
                limit = level.get(field)
                if limit is not None:
                    headroom_candidates.append(
                        (int(limit) - current, f"{level['path']}:{field}")
                    )
            maximum_swap = max(maximum_swap, int(level["memory_swap_current_bytes"]))
            before_events = level.get("events_local_before")
            after_events = level.get("events_local_after")
            delta_events = level.get("events_local_delta")
            _require(
                isinstance(before_events, Mapping)
                and isinstance(after_events, Mapping)
                and isinstance(delta_events, Mapping)
                and set(before_events) == event_fields
                and set(after_events) == event_fields
                and set(delta_events) == event_fields
                and all(
                    isinstance(before_events[name], int)
                    and isinstance(after_events[name], int)
                    and isinstance(delta_events[name], int)
                    and before_events[name] >= 0
                    and after_events[name] >= before_events[name]
                    and delta_events[name] == after_events[name] - before_events[name]
                    for name in event_fields
                ),
                "runtime cgroup v2 event evidence drift",
            )
            events_zero = events_zero and all(
                int(delta_events[name]) == 0 for name in event_fields
            )
        _require(
            len(level_paths) == len(set(level_paths)),
            "runtime cgroup v2 level path duplication",
        )
        _require(
            all(
                Path(level_paths[index]).parent.as_posix() == level_paths[index + 1]
                for index in range(len(level_paths) - 1)
            )
            and Path(level_paths[-1]).parent.as_posix() == "/",
            "runtime cgroup v2 ancestor chain drift",
        )
        effective_headroom, effective_source = min(
            headroom_candidates, key=lambda item: item[0]
        )
        _require(
            cgroup.get("effective_headroom_bytes") == effective_headroom
            and cgroup.get("effective_headroom_source") == effective_source
            and cgroup.get("maximum_swap_current_bytes") == maximum_swap
            and cgroup.get("events_local_deltas_zero") is events_zero,
            "runtime cgroup v2 aggregation drift",
        )
        _require(
            len(set(process_pids)) == len(process_pids)
            and int(value["rank_pid"]) in process_pids
            and {int(pid) for pid in worker_pids}
            == set(process_pids) - {int(value["rank_pid"])}
            and value.get("tree_rss_bytes") == sum(rss_values)
            and value.get("tree_pss_bytes") == sum(pss_values)
            and value.get("tree_uss_bytes") == sum(uss_values)
            and value.get("tree_pss_anon_bytes") == sum(pss_anon_values)
            and value.get("tree_pss_file_bytes") == sum(pss_file_values)
            and value.get("tree_pss_shmem_bytes") == sum(pss_shmem_values)
            and value.get("maximum_process_vma_count") == max(vma_values)
            and value.get("maximum_process_fd_count") == max(fd_values)
            and isinstance(value.get("host_mem_total_bytes"), int)
            and int(value["host_mem_total_bytes"]) > 0
            and isinstance(value.get("host_mem_available_bytes"), int)
            and 0
            < int(value["host_mem_available_bytes"])
            <= int(value["host_mem_total_bytes"]),
            "runtime steady-state process resource aggregation drift",
        )
        actual_safe = actual_safe and bool(
            max(vma_values) <= vma_fraction_limit * vm_max
            and max(fd_values) <= fd_fraction_limit * nofile_soft
            and events_zero
            and maximum_swap == 0
        )
    total_tree_rss = sum(int(value["tree_rss_bytes"]) for value in resources)
    total_tree_pss = sum(int(value["tree_pss_bytes"]) for value in resources)
    total_tree_uss = sum(int(value["tree_uss_bytes"]) for value in resources)
    total_tree_pss_anon = sum(int(value["tree_pss_anon_bytes"]) for value in resources)
    total_tree_pss_file = sum(int(value["tree_pss_file_bytes"]) for value in resources)
    total_tree_pss_shmem = sum(
        int(value["tree_pss_shmem_bytes"]) for value in resources
    )
    minimum_observed_available = min(
        int(value["host_mem_available_bytes"]) for value in resources
    )
    minimum_cgroup_headroom = min(
        int(value["cgroup_v2"]["effective_headroom_bytes"]) for value in resources
    )
    maximum_cgroup_swap = max(
        int(value["cgroup_v2"]["maximum_swap_current_bytes"]) for value in resources
    )
    cgroup_events_zero = all(
        bool(value["cgroup_v2"]["events_local_deltas_zero"]) for value in resources
    )
    smaps_invariants_safe = all(
        int(process["uss_bytes"]) <= int(process["pss_bytes"]) + page_size
        and int(process["pss_bytes"]) <= int(process["rss_bytes"]) + page_size
        and abs(
            int(process["pss_bytes"])
            - int(process["pss_anon_bytes"])
            - int(process["pss_file_bytes"])
            - int(process["pss_shmem_bytes"])
        )
        <= page_size
        for value in resources
        for process in value["processes"]
    )
    _require(
        len(all_process_pids) == len(set(all_process_pids)),
        "runtime global process identity duplication",
    )
    actual_safe = actual_safe and bool(
        minimum_observed_available >= minimum_host_available_contract
        and minimum_observed_available >= minimum_host_ratio * total_tree_pss
        and minimum_cgroup_headroom >= minimum_host_available_contract
        and minimum_cgroup_headroom >= minimum_host_ratio * total_tree_pss
        and maximum_cgroup_swap == 0
        and cgroup_events_zero
        and smaps_invariants_safe
    )
    _require(
        sorted(ranks) == list(range(world))
        and manifest.get("total_profiled_process_tree_rss_bytes") == total_tree_rss
        and manifest.get("total_profiled_process_tree_pss_bytes") == total_tree_pss
        and manifest.get("total_profiled_process_tree_uss_bytes") == total_tree_uss
        and manifest.get("total_profiled_process_tree_pss_anon_bytes")
        == total_tree_pss_anon
        and manifest.get("total_profiled_process_tree_pss_file_bytes")
        == total_tree_pss_file
        and manifest.get("total_profiled_process_tree_pss_shmem_bytes")
        == total_tree_pss_shmem
        and manifest.get("minimum_observed_host_available_bytes")
        == minimum_observed_available
        and manifest.get("minimum_observed_effective_cgroup_headroom_bytes")
        == minimum_cgroup_headroom
        and manifest.get("maximum_observed_cgroup_swap_current_bytes")
        == maximum_cgroup_swap
        and manifest.get("cgroup_memory_event_deltas_zero") is cgroup_events_zero
        and manifest.get("smaps_uss_pss_rss_invariants_safe") is smaps_invariants_safe
        and manifest.get("steady_state_host_resource_safe") is actual_safe,
        "runtime steady-state host-resource safety drift",
    )

    checkpoint_path = manifest_path.parent / "resume_probe.pt"
    checkpoint = _load_checkpoint(checkpoint_path)
    checkpoint_consumed = manifest.get("resume_probe_checkpoint_consumed_signal_count")
    checkpoint_supervised = manifest.get(
        "resume_probe_checkpoint_supervised_update_step"
    )
    sampler = checkpoint.get("sampler_state")
    expected_data_identity = {
        "train_reference_sha256": str(preflight.get("train_reference_sha256")),
        "train_outcome_sha256": str(preflight.get("train_outcome_sha256")),
        "sampler_population_sha256": str(preflight.get("sampler_population_sha256")),
        "materialization_manifest_sha256": str(materialization_identity["sha256"]),
    }
    rank_rng_states = checkpoint.get("rank_rng_states")
    _require(
        checkpoint.get("schema_version") == CHECKPOINT_SCHEMA
        and checkpoint.get("experiment_id") == FORMAL_EXPERIMENT_ID
        and checkpoint.get("config_sha256") == manifest.get("config_sha256")
        and checkpoint.get("implementation_code_identity_sha256")
        == manifest.get("implementation_code_identity_sha256")
        and checkpoint.get("world_size") == world
        and checkpoint.get("data_identity") == expected_data_identity
        and checkpoint.get("global_step") == checkpoint_supervised
        and checkpoint.get("supervised_update_step") == checkpoint_supervised
        and checkpoint.get("consumed_signal_count") == checkpoint_consumed
        and isinstance(checkpoint_consumed, int)
        and isinstance(checkpoint_supervised, int)
        and checkpoint_consumed >= checkpoint_supervised >= 0
        and isinstance(sampler, Mapping)
        and sampler.get("world_size") == world
        and sampler.get("schema_version")
        == "cross_sectional_alpha_v5_full_signal_sampler_v1"
        and sampler.get("seed") == int(training.get("seed", -1))
        and sampler.get("signal_count") == logical_per_epoch
        and sampler.get("population_sha256")
        == preflight.get("sampler_population_sha256")
        and int(sampler.get("epoch", -1)) * logical_per_epoch
        + int(sampler.get("next_signal_offset", -1))
        == checkpoint_consumed
        and isinstance(rank_rng_states, list)
        and len(rank_rng_states) == world
        and all(
            isinstance(value, Mapping)
            and set(value)
            == {"python", "numpy", "torch_cpu", "torch_cuda_device", "torch_cuda"}
            for value in rank_rng_states
        )
        and isinstance(checkpoint.get("model_state"), Mapping)
        and bool(checkpoint.get("model_state"))
        and isinstance(checkpoint.get("optimizer_state"), Mapping)
        and bool(checkpoint.get("optimizer_state"))
        and isinstance(checkpoint.get("scheduler_state"), Mapping)
        and bool(checkpoint.get("scheduler_state"))
        and checkpoint.get("history") == []
        and checkpoint.get("april_or_later_read") is False,
        "runtime exact-resume checkpoint state drift",
    )
    _require(
        manifest.get("train_reference_sha256")
        == preflight.get("train_reference_sha256"),
        "runtime Train reference identity drift",
    )
    rows_per_second = float(manifest.get("global_rows_per_second", np.nan))
    signals_per_second = float(manifest.get("logical_signal_steps_per_second", np.nan))
    train_seconds = float(
        manifest.get("estimated_train_epoch_seconds_before_validation", np.nan)
    )
    validation_seconds = float(
        manifest.get("full_fixed_january_validation_seconds", np.nan)
    )
    validation_runs = int(manifest.get("formal_full_fixed_january_validation_runs", -1))
    validation_total = float(manifest.get("estimated_validation_seconds_total", np.nan))
    train_plus_validation = float(
        manifest.get("estimated_train_plus_validation_seconds_before_transfer", np.nan)
    )
    total_supervised = supervised_per_epoch * int(training.get("epochs", -1))
    validation_interval = int(
        training.get("validation_interval_logical_signal_steps", -1)
    )
    expected_validation_runs = (
        total_supervised + validation_interval - 1
    ) // validation_interval
    expected_january_rows = int(
        materialization.get("period_rows", {}).get("january", -1)
    )
    finite_positive = (
        rows_per_second,
        signals_per_second,
        train_seconds,
        validation_seconds,
        validation_total,
        train_plus_validation,
        float(manifest.get("peak_memory_bytes_per_gpu_max", np.nan)),
    )
    _require(
        all(np.isfinite(value) and value > 0 for value in finite_positive)
        and np.isclose(
            train_seconds,
            logical_per_epoch / signals_per_second,
            rtol=1e-10,
            atol=1e-10,
        )
        and validation_interval > 0
        and validation_runs == expected_validation_runs
        and np.isclose(
            validation_total,
            validation_seconds * validation_runs,
            rtol=1e-10,
            atol=1e-10,
        )
        and np.isclose(
            train_plus_validation,
            train_seconds + validation_total,
            rtol=1e-10,
            atol=1e-10,
        )
        and manifest.get("full_fixed_january_population_rows") == expected_january_rows
        and manifest.get("eta_excludes_final_transfer_and_artifact_serialization")
        is True,
        "runtime throughput/validation/ETA arithmetic drift",
    )
    validation_loss = manifest.get("full_fixed_january_validation_loss")
    expected_loss_fields = {
        "total",
        "final_huber",
        "industry_huber",
        "residual_huber",
        "pairwise",
        "logical_signals",
        "population_logical_signals",
        "supervised_logical_signals",
        "zero_supervision_logical_signals",
        "population_rows",
        "observed_rows",
    }
    _require(
        isinstance(validation_loss, Mapping)
        and set(validation_loss) == expected_loss_fields
        and all(
            np.isfinite(float(validation_loss[name]))
            and float(validation_loss[name]) >= 0
            for name in expected_loss_fields
        )
        and validation_loss.get("population_rows") == expected_january_rows
        and validation_loss.get("zero_supervision_logical_signals")
        == int(config["population"]["zero_supervision_signal_contract"]["select_valid"])
        and validation_loss.get("population_logical_signals")
        == validation_loss.get("supervised_logical_signals")
        + validation_loss.get("zero_supervision_logical_signals"),
        "runtime full-January validation loss identity drift",
    )
    selection = manifest.get("full_fixed_january_selection_metrics")
    selection_fields = (
        "daily_rank_ic",
        "daily_rank_ic_block_lower_95",
        "top10_minus_middle",
        "top20_minus_middle",
        "top10_coverage",
        "top20_coverage",
    )
    _require(
        isinstance(selection, Mapping)
        and all(name in selection for name in selection_fields)
        and all(np.isfinite(float(selection[name])) for name in selection_fields)
        and 0 <= float(selection["top10_coverage"]) <= 1
        and 0 <= float(selection["top20_coverage"]) <= 1,
        "runtime full-January selection metric drift",
    )
    same_process_exact = manifest.get("same_process_rewind_exact") is True
    fresh_process_exact = bool(fresh_resume["checkpoint_resume_exact"])
    resume_exact = manifest.get("checkpoint_resume_exact") is True
    _require(
        manifest.get("fresh_process_checkpoint_resume_exact") is fresh_process_exact
        and manifest.get("fresh_process_independently_verified") is True
        and manifest.get("same_process_reducer_priming_applied") is False
        and manifest.get("same_process_reducer_state_preserved") is True
        and manifest.get("distributed_execution")
        == training.get("distributed_execution")
        and manifest.get("fresh_process_resume_probe_manifest_sha256")
        == fresh_resume["manifest_sha256"]
        and resume_exact is (same_process_exact and fresh_process_exact),
        "runtime fresh-process resume binding drift",
    )
    combined_safe = bool(actual_safe and estimated_safe)
    expected_decision = (
        "PASS_V5_8GPU_BF16_RUNTIME_PROFILE"
        if resume_exact and combined_safe
        else "FAIL_V5_RUNTIME_RESOURCE_OR_EXACT_RESUME"
    )
    _require(
        manifest.get("schema_version") == "cross_sectional_alpha_v5_runtime_profile_v1"
        and manifest.get("experiment_id") == FORMAL_EXPERIMENT_ID
        and manifest.get("decision") == expected_decision
        and manifest.get("full_fixed_january_validation_profiled") is True
        and int(manifest.get("full_fixed_january_population_rows", 0)) > 0
        and float(manifest.get("full_fixed_january_validation_seconds", 0.0)) > 0
        and isinstance(manifest.get("full_fixed_january_validation_loss"), Mapping)
        and manifest.get("formal_model_training_executed") is False
        and manifest.get("refit_strategy_backtest_trading_remote_push_executed")
        is False,
        "runtime profile decision/evidence drift",
    )
    return {
        "supporting_file_sha256": file_hashes,
        "world_size": world,
        "precision": precision,
        "workers_per_rank": workers,
        "warmup_logical_signals": warmup,
        "measured_logical_signals": measured,
        "resume_probe_sequence": list(probe_sequence),
        "checkpoint_resume_exact": resume_exact,
        "same_process_rewind_exact": same_process_exact,
        "fresh_process_resume": fresh_resume,
        "steady_state_host_resource_safe": combined_safe,
        "decision": expected_decision,
    }


def _assert_formal_upstream_gates(
    config: Mapping[str, Any],
    root: Path,
    *,
    implementation: Mapping[str, Mapping[str, str]],
    implementation_digest: str,
) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
    gates = config.get("upstream_gates")
    immutable = config.get("immutable_data_inputs", {})
    _require(isinstance(gates, Mapping), "formal upstream gates are absent")
    _require(
        set(gates)
        == {"preflight", "sanity", "runtime_profile", "same_population_ridge"},
        "formal upstream gate set drift",
    )
    config_sha = _sha256_file(
        root / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"
    )
    hashes: dict[str, str] = {}
    ridge: dict[str, Any] = {}
    audits: dict[str, Any] = {}
    for name, spec in gates.items():
        _require(isinstance(spec, Mapping), f"invalid upstream gate mapping: {name}")
        path = _path_beneath(root, str(spec.get("path", "")), label=f"gate/{name}")
        _require(path.is_file(), f"upstream gate is absent: {name}")
        value = json.loads(path.read_text(encoding="utf-8"))
        _require(
            value.get("decision") == spec.get("decision")
            and value.get("config_sha256") == config_sha
            and value.get("april_or_later_read") is False,
            f"upstream gate identity drift: {name}",
        )
        _assert_code_binding(
            value,
            normalized=implementation,
            digest=implementation_digest,
            label=f"upstream gate/{name}",
        )
        hashes[str(name)] = _sha256_file(path)
        if name == "sanity":
            audits[name] = _assert_sanity_gate(config, root, path, value)
        if name == "runtime_profile":
            audits[name] = _assert_runtime_profile_gate(config, root, path, value)
            _require(
                audits[name]["supporting_file_sha256"]["resume_probe.pt"]
                == str(value.get("resume_probe_checkpoint_sha256")),
                "runtime-profile exact-resume checkpoint byte drift",
            )
        if name == "same_population_ridge":
            ridge = _assert_baseline_file_identity(
                config, root, path, value, immutable=immutable
            )
    _require(bool(ridge), "formal same-population Ridge gate is absent")
    _require(
        set(audits) == {"sanity", "runtime_profile"},
        "formal upstream detailed gate audits are incomplete",
    )
    return hashes, ridge, audits


def _assert_hash_field(
    manifest: Mapping[str, Any], field: str, path: Path, *, label: str
) -> str:
    _require(path.is_file(), f"{label} is absent: {path}")
    observed = _sha256_file(path)
    _require(manifest.get(field) == observed, f"{label} hash drift")
    return observed


def _assert_curve_dual_clocks(
    curve: object,
    *,
    contract: Mapping[str, Any],
    config: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    _require(isinstance(curve, list) and curve, "loss curve is empty")
    rows: list[Mapping[str, Any]] = []
    previous_step = 0
    previous_consumed = 0
    for value in curve:
        _require(isinstance(value, Mapping), "loss curve row is not a mapping")
        step = value.get("supervised_update_step")
        consumed = value.get("consumed_signal_count")
        _require(
            isinstance(step, int)
            and value.get("global_step") == step
            and isinstance(consumed, int)
            and isinstance(value.get("selectable"), bool)
            and isinstance(value.get("selected_best"), bool)
            and step > previous_step
            and consumed >= previous_consumed
            and consumed >= step
            and value.get("zero_supervision_signals_consumed") == consumed - step,
            "loss curve dual-clock identity drift",
        )
        previous_step, previous_consumed = step, consumed
        rows.append(value)
    total_steps = int(contract.get("total_supervised_update_steps", -1))
    interval = int(
        config.get("training", {}).get("validation_interval_logical_signal_steps", -1)
    )
    expected_steps = list(range(interval, total_steps + 1, interval))
    if not expected_steps or expected_steps[-1] != total_steps:
        expected_steps.append(total_steps)
    _require(
        [int(row["supervised_update_step"]) for row in rows] == expected_steps,
        "loss curve validation cadence/supervised clock drift",
    )
    selected_flags = [row for row in rows if row["selected_best"] is True]
    selectable = [row for row in rows if row["selectable"] is True]
    try:
        selected, _ = select_checkpoint(selectable, config["training"]["selection"])
    except V5EvaluationError as error:
        _require(
            "no checkpoint satisfies" in str(error) and not selected_flags,
            "loss curve selected-best flag contradicts a no-selectable run",
        )
    else:
        _require(
            len(selected_flags) == 1
            and selected_flags[0]["supervised_update_step"]
            == selected["supervised_update_step"],
            "loss curve selected-best flag does not match the independent selector",
        )
    return rows


def _load_checkpoint(path: Path) -> Mapping[str, Any]:
    _require(path.is_file(), f"checkpoint is absent: {path}")
    import torch

    value = torch.load(path, map_location="cpu", weights_only=False)
    _require(isinstance(value, Mapping), f"checkpoint payload is invalid: {path}")
    return value


def _assert_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    config_sha256: str,
    implementation_digest: str,
    contract: Mapping[str, Any],
    expected_supervised_step: int,
    expected_consumed: int | None,
    expected_history: Sequence[Mapping[str, Any]],
    label: str,
) -> dict[str, int]:
    step = checkpoint.get("supervised_update_step")
    consumed = checkpoint.get("consumed_signal_count")
    sampler = checkpoint.get("sampler_state")
    _require(
        checkpoint.get("schema_version") == CHECKPOINT_SCHEMA
        and checkpoint.get("experiment_id") == FORMAL_EXPERIMENT_ID
        and checkpoint.get("config_sha256") == config_sha256
        and checkpoint.get("implementation_code_identity_sha256")
        == implementation_digest
        and checkpoint.get("data_identity") == contract.get("data_identity")
        and checkpoint.get("world_size") == int(contract.get("world_size", -1))
        and checkpoint.get("global_step") == step
        and isinstance(step, int)
        and not isinstance(step, bool)
        and step == int(expected_supervised_step)
        and isinstance(consumed, int)
        and not isinstance(consumed, bool)
        and consumed >= step
        and checkpoint.get("april_or_later_read") is False
        and checkpoint.get("history") == list(expected_history)
        and isinstance(checkpoint.get("model_state"), Mapping)
        and bool(checkpoint.get("model_state"))
        and isinstance(checkpoint.get("optimizer_state"), Mapping)
        and isinstance(checkpoint.get("scheduler_state"), Mapping)
        and isinstance(checkpoint.get("rank_rng_states"), list)
        and len(checkpoint.get("rank_rng_states"))
        == int(contract.get("world_size", -1))
        and isinstance(sampler, Mapping),
        f"{label} checkpoint identity/state drift",
    )
    rng_keys = {"python", "numpy", "torch_cpu", "torch_cuda_device", "torch_cuda"}
    _require(
        all(
            isinstance(value, Mapping) and set(value) == rng_keys
            for value in checkpoint["rank_rng_states"]
        ),
        f"{label} checkpoint RNG state schema drift",
    )
    if expected_consumed is not None:
        _require(consumed == int(expected_consumed), f"{label} consumed cursor drift")
    signal_count_value = contract.get("full_population_signals_per_epoch")
    _require(
        sampler.get("schema_version")
        == "cross_sectional_alpha_v5_full_signal_sampler_v1"
        and isinstance(signal_count_value, int)
        and not isinstance(signal_count_value, bool)
        and signal_count_value > 0
        and isinstance(sampler.get("seed"), int)
        and not isinstance(sampler.get("seed"), bool)
        and isinstance(sampler.get("epoch"), int)
        and not isinstance(sampler.get("epoch"), bool)
        and int(sampler["epoch"]) >= 0
        and isinstance(sampler.get("next_signal_offset"), int)
        and not isinstance(sampler.get("next_signal_offset"), bool)
        and 0 <= int(sampler["next_signal_offset"]) <= signal_count_value
        and isinstance(sampler.get("signal_count"), int)
        and not isinstance(sampler.get("signal_count"), bool)
        and sampler.get("world_size") == int(contract.get("world_size", -1)),
        f"{label} sampler clock schema drift",
    )
    signal_count = int(signal_count_value)
    expected_from_sampler = int(sampler["epoch"]) * signal_count + int(
        sampler["next_signal_offset"]
    )
    _require(
        sampler.get("signal_count") == signal_count
        and sampler.get("population_sha256")
        == contract.get("data_identity", {}).get("sampler_population_sha256")
        and expected_from_sampler == consumed,
        f"{label} sampler/consumed cursor drift",
    )
    import torch

    def scalar(value: object, *, field: str) -> float:
        if isinstance(value, torch.Tensor):
            _require(value.numel() == 1, f"{label} {field} is not scalar")
            result = float(value.item())
        else:
            _require(
                isinstance(value, (int, float, np.integer, np.floating))
                and not isinstance(value, (bool, np.bool_)),
                f"{label} {field} is not numeric",
            )
            result = float(value)
        _require(np.isfinite(result), f"{label} {field} is nonfinite")
        return result

    optimizer = checkpoint["optimizer_state"]
    optimizer_states = optimizer.get("state")
    parameter_groups = optimizer.get("param_groups")
    _require(
        isinstance(optimizer_states, Mapping)
        and isinstance(parameter_groups, list)
        and bool(parameter_groups),
        f"{label} AdamW checkpoint schema drift",
    )
    parameter_ids: list[object] = []
    optimizer_lrs: list[float] = []
    for index, group in enumerate(parameter_groups):
        _require(
            isinstance(group, Mapping) and isinstance(group.get("params"), list),
            f"{label} AdamW parameter-group schema drift",
        )
        parameter_ids.extend(group["params"])
        optimizer_lrs.append(scalar(group.get("lr"), field=f"AdamW lr/{index}"))
    _require(
        len(parameter_ids) == len(set(parameter_ids))
        and set(optimizer_states).issubset(parameter_ids)
        and (
            (step == 0 and not optimizer_states)
            or (step > 0 and bool(optimizer_states))
        ),
        f"{label} AdamW parameter/state identity drift",
    )
    for parameter_id, state in optimizer_states.items():
        _require(
            isinstance(state, Mapping) and "step" in state,
            f"{label} AdamW updated-parameter step is absent",
        )
        parameter_step = scalar(
            state["step"], field=f"AdamW parameter step/{parameter_id}"
        )
        _require(
            parameter_step.is_integer() and int(parameter_step) == step,
            f"{label} AdamW/supervised clock drift",
        )

    scheduler = checkpoint["scheduler_state"]
    last_epoch = scheduler.get("last_epoch")
    step_count = scheduler.get("_step_count")
    last_lrs = scheduler.get("_last_lr")
    _require(
        isinstance(last_epoch, int)
        and not isinstance(last_epoch, bool)
        and last_epoch == step
        and isinstance(step_count, int)
        and not isinstance(step_count, bool)
        and step_count == step + 1
        and isinstance(last_lrs, list)
        and len(last_lrs) == len(optimizer_lrs)
        and [
            scalar(value, field=f"scheduler _last_lr/{index}")
            for index, value in enumerate(last_lrs)
        ]
        == optimizer_lrs,
        f"{label} scheduler/optimizer/supervised clock drift",
    )
    return {"supervised_update_step": int(step), "consumed_signal_count": int(consumed)}


def _assert_curve_artifacts(
    config: Mapping[str, Any],
    root: Path,
    output: Path,
    training: Mapping[str, Any],
) -> dict[str, str]:
    expected = training.get("training_curve_sha256")
    _require(isinstance(expected, Mapping), "training curve hash mapping is absent")
    hashes: dict[str, str] = {}
    documentation = _resolve_path(root, str(config["roots"]["documentation_root"]))
    for name in ("TRAIN_VALID_LOSS_CURVE.png", "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png"):
        artifact = output / name
        copy = documentation / name
        _require(
            artifact.is_file()
            and copy.is_file()
            and _sha256_file(artifact) == str(expected.get(name))
            and _sha256_file(copy) == str(expected.get(name)),
            f"mandatory training curve byte drift: {name}",
        )
        hashes[name] = str(expected[name])
    return hashes


def _assert_documentation_artifacts(
    config: Mapping[str, Any],
    root: Path,
    training: Mapping[str, Any],
) -> dict[str, str]:
    expected = training.get("documentation_artifact_sha256")
    required = {
        "TRAINING_REPORT.md",
        "TRAIN_VALID_LOSS_CURVE.png",
        "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
    }
    _require(
        isinstance(expected, Mapping) and set(expected) == required,
        "training documentation hash mapping drift",
    )
    documentation = _resolve_path(root, str(config["roots"]["documentation_root"]))
    hashes: dict[str, str] = {}
    for name in sorted(required):
        path = documentation / name
        _require(
            path.is_file() and _sha256_file(path) == str(expected[name]),
            f"mandatory training documentation byte drift: {name}",
        )
        hashes[name] = str(expected[name])
    return hashes


def _assert_prediction_hashes(
    training: Mapping[str, Any],
    *,
    paths: Mapping[str, Path],
) -> dict[str, str]:
    supplied = training.get("prediction_file_sha256")
    _require(
        isinstance(supplied, Mapping) and set(supplied) == set(paths),
        "training manifest prediction hash set drift",
    )
    hashes: dict[str, str] = {}
    for segment, path in paths.items():
        identity = supplied.get(segment)
        expected = identity.get("sha256") if isinstance(identity, Mapping) else identity
        observed = _sha256_file(path)
        _require(
            isinstance(expected, str) and expected == observed,
            f"training prediction hash drift: {segment}",
        )
        hashes[segment] = observed
    return hashes


def _assert_best_select_binding(
    best_select: pd.DataFrame,
    final_select: pd.DataFrame,
    *,
    selected_curve_row: Mapping[str, Any],
    bootstrap: BootstrapSpec,
    minimum_industry_rows: int,
    normal_states: Sequence[str],
    blocked_states: Sequence[str],
    tolerance: float,
) -> dict[str, Any]:
    """Bind selection-time January evidence to the frozen final replay."""

    _require(
        set(best_select.columns) == set(final_select.columns),
        "best-select/final January prediction column drift",
    )
    left = best_select.sort_values(list(IDENTITY_COLUMNS), ignore_index=True)
    right = final_select.sort_values(list(IDENTITY_COLUMNS), ignore_index=True)
    _require(len(left) == len(right), "best-select/final January row-count drift")
    for name in sorted(left.columns):
        _require(
            _array_exact(left[name], right[name]),
            f"best-select/final January prediction replay drift: {name}",
        )
    step = int(selected_curve_row["supervised_update_step"])
    selection_bundle = evaluate_prediction_frame(
        left,
        bootstrap=BootstrapSpec(
            **{**bootstrap.__dict__, "seed": bootstrap.seed + step}
        ),
        minimum_rows_per_industry_cell=minimum_industry_rows,
        within_industry_score_column="residual_prediction",
        within_industry_target_column="residual_target",
        normal_execution_states=normal_states,
        blocked_execution_states=blocked_states,
    )
    metric_fields = {
        "valid_daily_rank_ic": "daily_rank_ic",
        "valid_top10_minus_middle": "top10_minus_middle",
        "valid_top20_minus_middle": "top20_minus_middle",
        "valid_top20_coverage": "top20_coverage",
    }
    for curve_field, summary_field in metric_fields.items():
        _require(
            curve_field in selected_curve_row
            and _metric_close(
                selected_curve_row[curve_field],
                selection_bundle.summary["global"][summary_field],
                tolerance,
            ),
            f"selected curve metric does not match best-select January: {curve_field}",
        )
    return {
        "supervised_update_step": step,
        "exact_final_january_replay": True,
        "selector_metrics_recomputed": {
            name: selection_bundle.summary["global"][summary]
            for name, summary in metric_fields.items()
        },
    }


def _assert_training_resume_events(
    config: Mapping[str, Any],
    output: Path,
    training: Mapping[str, Any],
    *,
    config_sha256: str,
    implementation_digest: str,
    expected_data_identity: Mapping[str, Any],
) -> list[dict[str, Any]]:
    requested = training.get("resume_requested_at_start")
    entries = training.get("resume_events")
    priming = training.get("resume_reducer_priming")
    _require(
        isinstance(requested, bool) and isinstance(entries, list),
        "formal training resume-event schema drift",
    )
    event_paths = sorted((output / "resume_events").glob("event-*/manifest.json"))
    if not requested:
        _require(
            entries == []
            and event_paths == []
            and priming == {"applied": False},
            "fresh formal training contains a forged resume event",
        )
        return []
    _require(
        bool(entries) and len(entries) == len(event_paths),
        "resumed formal training omitted an immutable resume event",
    )
    spec = config["training"]["distributed_execution"][
        "fresh_resume_reducer_priming"
    ]
    expected_priming = {
        "applied": True,
        "forward_backward_passes": int(spec["forward_backward_passes"]),
        "synthetic_rows_per_rank": int(spec["synthetic_rows_per_rank"]),
        "precision": str(spec["precision"]),
        "optimizer_steps": 0,
        "before_has_rebuilt_buckets": False,
        "after_has_rebuilt_buckets": True,
        "model_state_unchanged": True,
        "optimizer_state_empty": True,
        "all_gradients_none": True,
        "scheduler_steps": 0,
        "sampler_advances": 0,
        "consumed_signal_clock_advances": 0,
        "supervised_update_clock_advances": 0,
        "restore_required_after_priming": True,
        "checkpoint_and_rank_rng_restored_after_priming": True,
        "post_restore_full_checkpoint_tree_exact": True,
    }
    audited: list[dict[str, Any]] = []
    for entry, manifest_path in zip(entries, event_paths, strict=True):
        _require(
            isinstance(entry, Mapping)
            and entry.get("path") == manifest_path.relative_to(output).as_posix()
            and entry.get("sha256") == _sha256_file(manifest_path),
            "formal resume-event manifest identity drift",
        )
        event = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = _assert_supporting_file_inventory(
            manifest_path.parent,
            event,
            required_paths=("input_boundary.pt", "restored_boundary.pt"),
            label="formal training resume event",
        )
        input_boundary = _load_checkpoint(manifest_path.parent / "input_boundary.pt")
        restored_boundary = _load_checkpoint(
            manifest_path.parent / "restored_boundary.pt"
        )
        exact = _exact_tree_equal(input_boundary, restored_boundary)
        rank_evidence = event.get("rank_priming_evidence")
        _require(
            event.get("schema_version")
            == "cross_sectional_alpha_v5_training_resume_event_v1"
            and event.get("decision") == "PASS_V5_TRAINING_RESUME_EVENT"
            and event.get("config_sha256") == config_sha256
            and event.get("implementation_code_identity_sha256")
            == implementation_digest
            and event.get("data_identity") == dict(expected_data_identity)
            and event.get("world_size") == int(config["training"]["world_size"])
            and event.get("input_boundary_sha256") == files["input_boundary.pt"]
            and event.get("restored_boundary_sha256")
            == files["restored_boundary.pt"]
            and event.get("post_restore_full_checkpoint_tree_exact") is exact is True
            and isinstance(rank_evidence, list)
            and len(rank_evidence) == int(config["training"]["world_size"])
            and {value.get("rank") for value in rank_evidence}
            == set(range(int(config["training"]["world_size"])))
            and all(
                isinstance(value, Mapping)
                and isinstance(value.get("pid"), int)
                and value.get("reducer_priming") == expected_priming
                for value in rank_evidence
            )
            and event.get("april_or_later_read") is False,
            "formal training resume-event evidence drift",
        )
        audited.append(event)
    _require(
        priming == expected_priming,
        "formal training terminal resume priming evidence drift",
    )
    return audited


def _expected_formal_training_data_identity(
    config: Mapping[str, Any],
    root: Path,
    reference_context: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind a training run to the Train slice, not the four-segment aggregate."""

    immutable = config["immutable_data_inputs"]
    preflight_path = _path_beneath(
        root,
        str(config["upstream_gates"]["preflight"]["path"]),
        label="gate/preflight",
    )
    preparation_path = _path_beneath(
        root,
        str(immutable["preparation_manifest"]["path"]),
        label="immutable/preparation_manifest",
    )
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    scalers = reference_context.get("scalers")
    _require(isinstance(scalers, Mapping), "formal Train scaler identity is absent")
    train_fields = ("train_reference_sha256", "train_outcome_sha256")
    _require(
        all(
            _is_sha256(preflight.get(field))
            and preflight.get(field) == preparation.get(field) == scalers.get(field)
            for field in train_fields
        ),
        "formal Train-slice identity disagrees across preflight/preparation/scalers",
    )
    return {
        "materialization_config_sha256": str(
            immutable["materialization_config"]["sha256"]
        ),
        "materialization_manifest_sha256": str(
            immutable["materialization_manifest"]["sha256"]
        ),
        "preparation_manifest_sha256": str(
            immutable["preparation_manifest"]["sha256"]
        ),
        "train_scalers_sha256": str(immutable["train_scalers"]["sha256"]),
        "train_reference_sha256": str(preflight["train_reference_sha256"]),
        "train_outcome_sha256": str(preflight["train_outcome_sha256"]),
        "sampler_population_sha256": str(preflight["sampler_population_sha256"]),
        "calendar_size": len(reference_context["calendar"]),
    }


def _assert_formal_training_identity(
    config: Mapping[str, Any],
    root: Path,
    output: Path,
    training: Mapping[str, Any],
    curve: object,
    *,
    config_sha256: str,
    implementation: Mapping[str, Mapping[str, str]],
    implementation_digest: str,
    upstream_hashes: Mapping[str, str],
    reference_context: Mapping[str, Any],
) -> dict[str, Any]:
    _require(
        training.get("schema_version") == TRAINING_MANIFEST_SCHEMA
        and training.get("experiment_id") == FORMAL_EXPERIMENT_ID
        and training.get("config_sha256") == config_sha256
        and training.get("april_or_later_read") is False
        and training.get(
            "multi_horizon_refit_strategy_backtest_trading_remote_push_executed"
        )
        is False,
        "formal training manifest identity drift",
    )
    _assert_code_binding(
        training,
        normalized=implementation,
        digest=implementation_digest,
        label="training manifest",
    )
    contract_path = output / "training_contract.json"
    _require(contract_path.is_file(), "formal training contract is absent")
    contract_sha = _sha256_file(contract_path)
    _require(
        training.get("training_contract_sha256") == contract_sha,
        "training contract hash drift",
    )
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    expected_deterministic = {
        "cublas_workspace_config": config["training"]["cublas_workspace_config"],
        "torch_deterministic_algorithms": config["training"][
            "torch_deterministic_algorithms"
        ],
        "torch_deterministic_warn_only": config["training"][
            "torch_deterministic_warn_only"
        ],
        "cudnn_benchmark": config["training"]["cudnn_benchmark"],
        "bitwise_exact_resume": config["training"]["bitwise_exact_resume"],
    }
    contract_environment = contract.get("environment")
    terminal_environment = training.get("environment")
    expected_data_identity = _expected_formal_training_data_identity(
        config, root, reference_context
    )
    _require(
        contract.get("schema_version") == TRAINING_CONTRACT_SCHEMA
        and contract.get("experiment_id") == FORMAL_EXPERIMENT_ID
        and contract.get("config_sha256") == config_sha256
        and contract.get("upstream_gate_sha256") == dict(upstream_hashes)
        and contract.get("data_identity") == expected_data_identity
        and contract.get("world_size") == int(config["training"]["world_size"])
        and contract.get("precision") == config["training"]["precision"]
        and contract.get("consumed_signal_clock")
        == config["training"]["consumed_signal_clock"]
        and contract.get("supervised_update_clock")
        == config["training"]["supervised_update_clock"]
        and contract.get("zero_supervision_forward")
        == config["training"]["zero_supervision_forward"]
        and contract.get("validation_interval")
        == int(config["training"]["validation_interval_logical_signal_steps"])
        and contract.get("selection") == config["training"]["selection"]
        and isinstance(contract_environment, Mapping)
        and isinstance(terminal_environment, Mapping)
        and contract.get("deterministic_execution") == expected_deterministic
        and contract.get("distributed_execution")
        == config["training"]["distributed_execution"]
        and contract.get("resume_execution")
        == {
            "fresh_start_reducer_priming": False,
            "resume_reducer_priming": True,
            "post_restore_full_checkpoint_tree_exact_required": True,
            "immutable_resume_event_required_when_applied": True,
        }
        and training.get("distributed_execution")
        == config["training"]["distributed_execution"]
        and training.get("deterministic_execution") == expected_deterministic
        and all(
            contract_environment.get(name) == expected
            and terminal_environment.get(name) == expected
            for name, expected in expected_deterministic.items()
            if name != "bitwise_exact_resume"
        )
        and dict(contract_environment) == dict(terminal_environment)
        and contract.get("april_or_later_read") is False,
        "formal training contract drift",
    )
    _assert_code_binding(
        contract,
        normalized=implementation,
        digest=implementation_digest,
        label="training contract",
    )
    resume_events = _assert_training_resume_events(
        config,
        output,
        training,
        config_sha256=config_sha256,
        implementation_digest=implementation_digest,
        expected_data_identity=expected_data_identity,
    )
    rows = _assert_curve_dual_clocks(curve, contract=contract, config=config)
    curve_path = output / str(config["evaluation"].get("loss_curve", "loss_curve.json"))
    _assert_hash_field(training, "loss_curve_sha256", curve_path, label="loss curve")
    curves = _assert_curve_artifacts(config, root, output, training)
    documentation_hashes = _assert_documentation_artifacts(config, root, training)

    full_per_epoch = int(contract.get("full_population_signals_per_epoch", -1))
    supervised_per_epoch = int(contract.get("supervised_update_steps_per_epoch", -1))
    zero_per_epoch = int(contract.get("zero_supervision_signals_per_epoch", -1))
    epochs = int(config["training"]["epochs"])
    total_supervised = supervised_per_epoch * epochs
    total_consumed = full_per_epoch * epochs
    total_zero = zero_per_epoch * epochs
    expected_zero = int(
        config["population"]["zero_supervision_signal_contract"]["train"]
    )
    _require(
        full_per_epoch > 0
        and supervised_per_epoch > 0
        and zero_per_epoch == expected_zero
        and full_per_epoch == supervised_per_epoch + zero_per_epoch
        and int(contract.get("total_supervised_update_steps", -1)) == total_supervised
        and int(rows[-1]["supervised_update_step"]) == total_supervised
        and training.get("full_population_signals_per_epoch") in (None, full_per_epoch)
        and training.get("supervised_update_steps_per_epoch")
        in (None, supervised_per_epoch)
        and training.get("zero_supervision_signals_per_epoch") in (None, zero_per_epoch)
        and training.get("latest_supervised_update_step") == total_supervised
        and training.get("latest_step") in (None, total_supervised)
        and training.get("consumed_signal_count") == total_consumed
        and training.get("zero_supervision_signals") == total_zero,
        "formal terminal dual-clock accounting drift",
    )

    latest_path = output / "latest.pt"
    _assert_hash_field(
        training, "latest_checkpoint_sha256", latest_path, label="latest checkpoint"
    )
    latest = _load_checkpoint(latest_path)
    latest_clock = _assert_checkpoint(
        latest,
        config_sha256=config_sha256,
        implementation_digest=implementation_digest,
        contract=contract,
        expected_supervised_step=total_supervised,
        expected_consumed=total_consumed,
        expected_history=rows,
        label="latest",
    )

    selection_spec = config["training"]["selection"]
    selectable = [row for row in rows if row.get("selectable") is True]
    try:
        selected, selection_key = select_checkpoint(selectable, selection_spec)
    except V5EvaluationError as error:
        if training.get("decision") != NO_SELECTABLE_DECISION:
            raise V5VerificationError(
                "training claims a transferable checkpoint but selector found none"
            ) from error
        forbidden = [
            output / "best.pt",
            output / "best_select_valid_predictions.parquet",
            *[
                output / str(name)
                for name in config["evaluation"].get("prediction_files", {}).values()
            ],
        ]
        _require(
            training.get("best_step") is None
            and training.get("transfer_periods_read") == []
            and training.get("prediction_file_sha256") in (None, {})
            and not any(path.exists() for path in forbidden),
            "no-selectable terminal state contains a best/transfer artifact",
        )
        mandatory = set(config.get("mandatory_training_artifacts", ())) - {"best.pt"}
        _require(
            all((output / name).is_file() for name in mandatory),
            "no-selectable terminal state omitted a mandatory non-best artifact",
        )
        return {
            "terminal_mode": "no_selectable_checkpoint",
            "contract": contract,
            "training_contract_sha256": contract_sha,
            "curve_rows": rows,
            "latest_clock": latest_clock,
            "latest_checkpoint_sha256": _sha256_file(latest_path),
            "curve_hashes": curves,
            "documentation_hashes": documentation_hashes,
            "selected": None,
            "selection_key": None,
            "resume_events": resume_events,
        }

    _require(
        training.get("decision") != NO_SELECTABLE_DECISION,
        "no-selectable terminal decision contradicts an eligible checkpoint",
    )
    zero_contract = config["population"]["zero_supervision_signal_contract"]
    _require(
        training.get("transfer_periods_read") == ["february", "march"]
        and training.get("zero_supervision_minute_slot")
        == int(zero_contract["minute_slot"])
        and training.get("zero_supervision_signals_by_evaluation_segment")
        == {
            name: int(zero_contract[name])
            for name in ("select_valid", "february", "march")
        },
        "formal transfer-period/zero-supervision accounting drift",
    )
    best_step = int(selected["supervised_update_step"])
    _require(
        selected.get("global_step") == best_step
        and training.get("best_step") == best_step
        and training.get("best_selection_key") == list(selection_key),
        "best checkpoint does not match independent supervised-step selection",
    )
    selected_index = rows.index(selected)
    best_history = rows[: selected_index + 1]
    best_path = output / "best.pt"
    _assert_hash_field(
        training, "best_checkpoint_sha256", best_path, label="best checkpoint"
    )
    best = _load_checkpoint(best_path)
    best_clock = _assert_checkpoint(
        best,
        config_sha256=config_sha256,
        implementation_digest=implementation_digest,
        contract=contract,
        expected_supervised_step=best_step,
        expected_consumed=int(selected["consumed_signal_count"]),
        expected_history=best_history,
        label="best",
    )
    _require(
        best.get("best_state", {}).get("step") == best_step
        and best.get("best_state", {}).get("selection_key") == list(selection_key)
        and latest.get("best_state", {}).get("step") == best_step
        and latest.get("best_state", {}).get("selection_key") == list(selection_key),
        "best/latest checkpoint selector state drift",
    )
    mandatory = set(config.get("mandatory_training_artifacts", ()))
    _require(
        all((output / name).is_file() for name in mandatory),
        "successful training omitted a mandatory artifact",
    )
    return {
        "terminal_mode": "selected_checkpoint",
        "contract": contract,
        "training_contract_sha256": contract_sha,
        "curve_rows": rows,
        "latest_clock": latest_clock,
        "best_clock": best_clock,
        "latest_checkpoint_sha256": _sha256_file(latest_path),
        "best_checkpoint_sha256": _sha256_file(best_path),
        "curve_hashes": curves,
        "documentation_hashes": documentation_hashes,
        "selected": selected,
        "selection_key": selection_key,
        "resume_events": resume_events,
    }


def verify_run(config_path: Path, *, write_manifest: bool = True) -> dict[str, Any]:
    """Independently recompute V5 metrics, selector, comparators and terminal gate."""

    config_path = config_path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = Path(config["roots"].get("project_root", config_path.parents[2])).resolve()
    formal = config.get("schema_version") == FORMAL_CONFIG_SCHEMA
    config_sha256 = _sha256_file(config_path)
    implementation: dict[str, dict[str, str]] = {}
    implementation_digest: str | None = None
    reference_context: dict[str, Any] | None = None
    upstream_hashes: dict[str, str] = {}
    ridge_identity: dict[str, Any] = {}
    upstream_gate_audits: dict[str, Any] = {}
    if formal:
        _require(
            config.get("experiment_id") == FORMAL_EXPERIMENT_ID
            and config.get("contract_state") == "FROZEN_FOR_EXECUTION"
            and config_path
            == root / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json",
            "formal config path/state identity drift",
        )
        implementation, implementation_digest = _assert_implementation_code(
            config, root
        )
        reference_context = _load_formal_reference_context(config, root)
        upstream_hashes, ridge_identity, upstream_gate_audits = (
            _assert_formal_upstream_gates(
                config,
                root,
                implementation=implementation,
                implementation_digest=implementation_digest,
            )
        )
    evaluation = config.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise V5VerificationError("V5 config is missing an evaluation mapping")
    authority = config.get("authority", {})
    _require(authority == FORMAL_AUTHORITY, "formal V5 execution authority drift")
    unread_cutoff = str(evaluation.get("unread_cutoff", "2026-04-01"))
    segments = [str(value) for value in evaluation.get("segments", [])]
    _require(bool(segments), "evaluation segments are empty")
    bootstrap = bootstrap_spec_from_mapping(evaluation.get("bootstrap", {}))
    output = _resolve_path(root, config["roots"]["artifact_root"]) / str(
        evaluation.get("training_subdirectory", "training_120m")
    )
    training_path = output / str(evaluation.get("training_manifest", "manifest.json"))
    curve_path = output / str(evaluation.get("loss_curve", "loss_curve.json"))
    _require(training_path.is_file(), "training manifest is absent")
    _require(curve_path.is_file(), "loss curve is absent")
    training = json.loads(training_path.read_text(encoding="utf-8"))
    curve = json.loads(curve_path.read_text(encoding="utf-8"))
    selection_spec = config.get("training", {}).get("selection")
    _require(
        isinstance(selection_spec, Mapping), "V5 selector must be an explicit mapping"
    )
    formal_training: dict[str, Any] | None = None
    if formal:
        assert implementation_digest is not None and reference_context is not None
        formal_training = _assert_formal_training_identity(
            config,
            root,
            output,
            training,
            curve,
            config_sha256=config_sha256,
            implementation=implementation,
            implementation_digest=implementation_digest,
            upstream_hashes=upstream_hashes,
            reference_context=reference_context,
        )
        if formal_training["terminal_mode"] == "no_selectable_checkpoint":
            result = {
                "schema_version": "cross_sectional_alpha_v5_independent_verification_v1",
                "decision": "PASS_V5_INDEPENDENT_NO_SELECTABLE_CHECKPOINT_TERMINAL_VERIFICATION",
                "formal_training_decision": NO_SELECTABLE_DECISION,
                "terminal_mode": "no_selectable_checkpoint",
                "best_step": None,
                "dual_clock": formal_training["latest_clock"],
                "training_contract_sha256": formal_training["training_contract_sha256"],
                "latest_checkpoint_sha256": formal_training["latest_checkpoint_sha256"],
                "training_curve_sha256": formal_training["curve_hashes"],
                "documentation_artifact_sha256": formal_training[
                    "documentation_hashes"
                ],
                "implementation_code_sha256": implementation,
                "implementation_code_identity_sha256": implementation_digest,
                "upstream_gate_sha256": upstream_hashes,
                "upstream_gate_independent_audits": upstream_gate_audits,
                "ridge_identity": ridge_identity,
                "materialized_reference_sha256": reference_context["references_sha256"],
                "config_sha256": config_sha256,
                "training_manifest_sha256": _sha256_file(training_path),
                "loss_curve_sha256": _sha256_file(curve_path),
                "april_or_later_read": False,
                "refit_strategy_backtest_trading_remote_push_executed": False,
            }
            if write_manifest:
                _atomic_json(output / "verification_manifest.json", result)
            return result
        selected = formal_training["selected"]
        selection_key = formal_training["selection_key"]
        assert isinstance(selected, Mapping) and selection_key is not None
    else:
        selectable = [
            row
            for row in curve
            if int(row.get("global_step", 0)) > 0
            and row.get("selectable", True) is not False
        ]
        selected, selection_key = select_checkpoint(selectable, selection_spec)
        _require(
            int(training.get("best_step", -1)) == int(selected["global_step"]),
            "best checkpoint does not match independent Top20-primary selection",
        )

    references = evaluation.get("population_references")
    _require(
        isinstance(references, Mapping), "full PIT population references are required"
    )
    prediction_files = evaluation.get("prediction_files", {})
    minimum_industry_rows = int(evaluation.get("minimum_rows_per_industry_cell", 5))
    normal_states = tuple(
        str(value) for value in evaluation.get("normal_execution_states", ["NORMAL"])
    )
    blocked_states = tuple(
        str(value)
        for value in evaluation.get(
            "blocked_execution_states",
            ["ENTRY_LIMIT_LOCKED", "TARGET_LIMIT_LOCKED"],
        )
    )
    tolerance = float(evaluation.get("metric_tolerance", 1e-10))
    bundles: dict[str, EvaluationBundle] = {}
    predictions: dict[str, pd.DataFrame] = {}
    populations: dict[str, dict[str, Any]] = {}
    prediction_paths: dict[str, Path] = {}
    prediction_files_audit: list[dict[str, Any]] = []
    for number, segment in enumerate(segments):
        bounds = _find_segment_bounds(config.get("time_protocol", {}), segment)
        _require(bounds is not None, f"segment time bounds are absent: {segment}")
        start, end = bounds
        _require(end <= unread_cutoff, f"segment reaches unread period: {segment}")
        relative = prediction_files.get(segment, f"{segment}_predictions.parquet")
        path = _resolve_path(output, str(relative))
        frame = _read_pre_april_predictions(
            path, start=start, end=end, unread_cutoff=unread_cutoff
        )
        reference_spec = references[segment]
        if isinstance(reference_spec, Mapping):
            reference_path = _resolve_path(root, str(reference_spec["path"]))
            reference_filters = [
                tuple(value) for value in reference_spec.get("filters", [])
            ]
            reference_identity_mapping = reference_spec.get("identity_mapping")
            signal_reference_column = reference_spec.get("signal_reference_column")
        else:
            reference_path = _resolve_path(root, str(reference_spec))
            reference_filters = []
            reference_identity_mapping = None
            signal_reference_column = None
        populations[segment] = _assert_population_reference(
            frame,
            reference_path,
            filters=reference_filters,
            identity_mapping=reference_identity_mapping,
            signal_reference_column=signal_reference_column,
        )
        if formal:
            assert reference_context is not None
            zero_contract = config["population"]["zero_supervision_signal_contract"]
            populations[segment]["authoritative_materialized_reference"] = (
                _assert_authoritative_materialized_reference(
                    frame,
                    reference_context["references_path"],
                    calendar=reference_context["calendar"],
                    start=start,
                    end=end,
                    expected_zero_supervision_signals=int(zero_contract[segment]),
                    expected_zero_minute_slot=int(zero_contract["minute_slot"]),
                    reference_sha256=reference_context["references_sha256"],
                )
            )
        segment_bootstrap = BootstrapSpec(
            **{**bootstrap.__dict__, "seed": bootstrap.seed + 1000 * number}
        )
        bundle = evaluate_prediction_frame(
            frame,
            bootstrap=segment_bootstrap,
            minimum_rows_per_industry_cell=minimum_industry_rows,
            within_industry_score_column=str(
                evaluation.get("within_industry_score_column", "residual_prediction")
            ),
            within_industry_target_column=str(
                evaluation.get("within_industry_target_column", "residual_target")
            ),
            normal_execution_states=normal_states,
            blocked_execution_states=blocked_states,
        )
        _require(
            segment in training.get("segments", {}),
            f"training segment is absent: {segment}",
        )
        _verify_reported_segment(
            training["segments"][segment], bundle, tolerance=tolerance
        )
        predictions[segment] = frame
        prediction_paths[segment] = path
        bundles[segment] = bundle
        prediction_files_audit.append(
            {
                "segment": segment,
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
                "minimum_date": start,
                "exclusive_end": end,
            }
        )

    prediction_hashes: dict[str, str] = {}
    best_select_binding: dict[str, Any] = {}
    if formal:
        assert formal_training is not None and reference_context is not None
        select_bounds = _find_segment_bounds(config["time_protocol"], "select_valid")
        assert select_bounds is not None
        best_select_path = output / "best_select_valid_predictions.parquet"
        best_select = _read_pre_april_predictions(
            best_select_path,
            start=select_bounds[0],
            end=select_bounds[1],
            unread_cutoff=unread_cutoff,
        )
        zero_contract = config["population"]["zero_supervision_signal_contract"]
        best_select_reference = _assert_authoritative_materialized_reference(
            best_select,
            reference_context["references_path"],
            calendar=reference_context["calendar"],
            start=select_bounds[0],
            end=select_bounds[1],
            expected_zero_supervision_signals=int(zero_contract["select_valid"]),
            expected_zero_minute_slot=int(zero_contract["minute_slot"]),
            reference_sha256=reference_context["references_sha256"],
        )
        best_select_binding = _assert_best_select_binding(
            best_select,
            predictions["select_valid"],
            selected_curve_row=formal_training["selected"],
            bootstrap=bootstrap,
            minimum_industry_rows=minimum_industry_rows,
            normal_states=normal_states,
            blocked_states=blocked_states,
            tolerance=tolerance,
        ) | {"authoritative_materialized_reference": best_select_reference}
        prediction_paths["best_select_valid"] = best_select_path
        prediction_hashes = _assert_prediction_hashes(training, paths=prediction_paths)

    comparator_contracts = evaluation.get("comparators")
    _require(
        isinstance(comparator_contracts, Mapping),
        "configured comparator mappings are required",
    )
    gate_comparators = {
        str(requirement["comparator"])
        for requirement in config.get("terminal_gate", {}).get("requirements", [])
        if requirement.get("source") == "comparison"
    }
    comparison_rows: list[dict[str, Any]] = []
    comparator_audit: list[dict[str, Any]] = []
    for comparator_number, (name, comparator_spec) in enumerate(
        comparator_contracts.items()
    ):
        _require(
            isinstance(comparator_spec, Mapping), f"invalid comparator config: {name}"
        )
        files = comparator_spec.get("prediction_files")
        _require(isinstance(files, Mapping), f"comparator files are absent: {name}")
        score_column = str(comparator_spec["score_column"])
        population_policy = str(comparator_spec.get("population_policy", "exact"))
        gate_eligible = comparator_spec.get("gate_eligible", True) is True
        expected_target_policy = (
            "current_V5_candidate_target_on_identity_intersection"
            if population_policy == "exact_identity_intersection"
            else "exact_same_population_candidate_target"
        )
        target_policy = str(
            comparator_spec.get("outcome_target_policy", expected_target_policy)
        )
        _require(
            target_policy == expected_target_policy,
            f"comparator outcome-target policy drift: {name}",
        )
        _require(
            population_policy in ("exact", "exact_identity_intersection"),
            f"unsupported formal comparator population policy: {name}",
        )
        if population_policy == "exact_identity_intersection":
            _require(
                not gate_eligible and name not in gate_comparators,
                f"common-survivor comparator is diagnostic-only and cannot enter a gate: {name}",
            )
        elif name in gate_comparators:
            _require(
                gate_eligible, f"gate comparator is not marked gate-eligible: {name}"
            )
        for segment_number, segment in enumerate(segments):
            bounds = _find_segment_bounds(config.get("time_protocol", {}), segment)
            assert bounds is not None
            path = _resolve_path(root, str(files[segment]))
            comparator = _read_comparator(
                path,
                start=bounds[0],
                end=bounds[1],
                unread_cutoff=unread_cutoff,
            )
            # Historical V2 targets were centered on its future-valid survivor
            # population.  They are therefore not the V5 outcome contract and
            # must never be compared to, or substituted for, the current V5
            # targets.  On the explicitly diagnostic identity intersection we
            # carry only the frozen score; ``evaluate_comparator`` then applies
            # that score to the candidate's current price-outcome target.
            if population_policy == "exact_identity_intersection":
                comparator = comparator.loc[:, [*IDENTITY_COLUMNS, score_column]].copy()
            comparator_bootstrap = BootstrapSpec(
                **{
                    **bootstrap.__dict__,
                    "seed": bootstrap.seed
                    + 100_000 * (comparator_number + 1)
                    + 1000 * segment_number,
                }
            )
            summary, _, _, rows = evaluate_comparator(
                predictions[segment],
                bundles[segment],
                comparator,
                comparator_name=str(name),
                segment=segment,
                score_column=score_column,
                bootstrap=comparator_bootstrap,
                population_policy=population_policy,
                minimum_candidate_coverage=float(
                    comparator_spec.get("minimum_candidate_coverage", 0.0)
                ),
            )
            comparison_rows.extend(rows)
            comparator_audit.append(
                {
                    "comparator": str(name),
                    "segment": segment,
                    "path": str(path),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256_file(path),
                    "role": str(comparator_spec.get("role", "formal_gate")),
                    "gate_eligible": gate_eligible,
                    "outcome_target_policy": target_policy,
                    **summary["population"],
                }
            )
    comparisons = pd.DataFrame(comparison_rows)
    _comparison_identity(
        training.get("comparisons", []), comparisons, tolerance=tolerance
    )
    gate = evaluate_gate(bundles, comparisons, config.get("terminal_gate", {}))
    _require(training.get("decision") == gate["decision"], "terminal decision drift")
    if formal:
        _require(training.get("gate") == gate, "reported terminal gate payload drift")
    _require(
        training.get("april_or_later_read") is False,
        "training manifest reports an open/read April boundary",
    )

    selected_step = (
        int(selected["supervised_update_step"])
        if formal
        else int(selected["global_step"])
    )
    result = {
        "schema_version": "cross_sectional_alpha_v5_independent_verification_v1",
        "decision": "PASS_V5_INDEPENDENT_METRIC_GATE_AND_BOUNDARY_VERIFICATION",
        "formal_training_decision": gate["decision"],
        "best_step": selected_step,
        "selection_key": list(selection_key),
        "selector_identity": "Top20_minus_Middle_primary_RankIC_constraint_Top10_then_earlier_tiebreak",
        "bootstrap_identity": "noncircular_moving_block",
        "segments": {
            name: {
                **bundle.summary,
                "outcome_score_deciles": bundle.signal_tables[
                    "outcome_score_decile"
                ].to_dict("records"),
                "execution_state_by_score_decile": bundle.signal_tables[
                    "execution_state_by_score_decile"
                ].to_dict("records"),
            }
            for name, bundle in bundles.items()
        },
        "population_references": populations,
        "comparisons": comparisons.to_dict("records"),
        "gate": gate,
        "prediction_files": prediction_files_audit,
        "prediction_file_sha256": prediction_hashes,
        "best_select_january_binding": best_select_binding,
        "comparator_files": comparator_audit,
        "config_sha256": _sha256_file(config_path),
        "training_manifest_sha256": _sha256_file(training_path),
        "loss_curve_sha256": _sha256_file(curve_path),
        "april_or_later_read": False,
        "refit_strategy_backtest_trading_remote_push_executed": False,
    }
    if formal:
        assert formal_training is not None and reference_context is not None
        result.update(
            {
                "dual_clock": {
                    "best": formal_training["best_clock"],
                    "latest": formal_training["latest_clock"],
                },
                "training_contract_sha256": formal_training["training_contract_sha256"],
                "best_checkpoint_sha256": formal_training["best_checkpoint_sha256"],
                "latest_checkpoint_sha256": formal_training["latest_checkpoint_sha256"],
                "implementation_code_sha256": implementation,
                "implementation_code_identity_sha256": implementation_digest,
                "upstream_gate_sha256": upstream_hashes,
                "upstream_gate_independent_audits": upstream_gate_audits,
                "ridge_identity": ridge_identity,
                "materialized_reference_sha256": reference_context["references_sha256"],
                "training_curve_sha256": formal_training["curve_hashes"],
                "documentation_artifact_sha256": formal_training[
                    "documentation_hashes"
                ],
            }
        )
    if write_manifest:
        _atomic_json(output / "verification_manifest.json", result)
    return result


__all__ = [
    "V5VerificationError",
    "parquet_date_bounds_without_data_read",
    "verify_run",
]
