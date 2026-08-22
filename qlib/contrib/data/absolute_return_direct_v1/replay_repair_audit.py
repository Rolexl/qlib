"""Fail-closed semantic gates for corrected frozen V1 Development replays."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qlib.contrib.data.absolute_return_direct_v1.dataset import _Provider
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c2_official_axis_v1 import (
    build_official_minute_axis_for_dates_v1,
)
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c3_membership_v1 import (
    signal_state_masks_v1,
)
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c4_features_v1 import (
    SLOW_FEATURES,
)
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import HORIZONS_V1


class CourageStrictReplayRepairAuditError(RuntimeError):
    """Raised when any corrected replay hard gate fails."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _axis_gate(provider_root: Path) -> dict[str, Any]:
    observed = pd.read_parquet(provider_root / "official_axis.parquet")
    observed["session_date"] = pd.to_datetime(observed["session_date"]).dt.normalize()
    expected = build_official_minute_axis_for_dates_v1(
        pd.DatetimeIndex(observed["session_date"].unique()), exchanges=("SSE",)
    )
    columns = [
        "session_date",
        "minute_slot",
        "session",
        "minute_in_session",
        "minute_window_start",
        "minute_window_end",
        "feature_ready_time",
    ]
    left = observed.loc[:, columns].reset_index(drop=True)
    right = expected.loc[:, columns].reset_index(drop=True)
    equal_by_field = {
        column: np.array_equal(left[column].to_numpy(), right[column].to_numpy())
        for column in columns
    }
    if not all(equal_by_field.values()):
        mismatches = {
            column: int((left[column] != right[column]).sum())
            for column in columns
            if not equal_by_field[column]
        }
        raise CourageStrictReplayRepairAuditError(
            f"official axis field equality failed: {mismatches}"
        )
    return {"rows": len(left), "fields": columns, "exact_equal": True}


def audit_corrected_provider_v1(
    *, provider_root: Path, start: str, end: str, signal_stride: int = 1
) -> dict[str, Any]:
    """Audit axis/grid, AM/PM labels, slow/industry and raw-bar coverage."""
    root = provider_root.resolve()
    provider = _Provider(root)
    catalog = provider.catalog
    axis_result = _axis_gate(root)
    segment = (provider.calendar >= pd.Timestamp(start)) & (
        provider.calendar < pd.Timestamp(end)
    )
    axis = pd.read_parquet(root / "official_axis.parquet")
    axis["session_date"] = pd.to_datetime(axis["session_date"]).dt.normalize()
    _, selected, _ = signal_state_masks_v1(axis, stride=signal_stride)
    starts_ns = (
        pd.to_datetime(axis["minute_window_start"], utc=True).astype("int64").to_numpy()
    )
    ready_ns = (
        pd.to_datetime(axis["feature_ready_time"], utc=True).astype("int64").to_numpy()
    )
    selected &= np.searchsorted(starts_ns, ready_ns, side="left") < len(axis)
    selected &= segment
    session = axis["session"].astype(str).to_numpy()
    expected_samples = 0
    observed_samples = 0
    label_counts = {str(horizon): {"AM": 0, "PM": 0} for horizon in HORIZONS_V1}
    slow_numerators = {feature: 0 for feature in SLOW_FEATURES}
    slow_denominator = 0
    industry_known = 0
    raw_available = 0
    for position in range(len(provider.symbols)):
        member = provider.array(position, "pit_member") > 0.5
        expected = member & selected
        present = provider.array(position, "sample_present") > 0.5
        if not np.array_equal(present & segment, expected):
            raise CourageStrictReplayRepairAuditError(
                f"sample grid/reference inequality: {provider.symbols[position]}"
            )
        indices = np.flatnonzero(expected)
        expected_samples += len(indices)
        observed_samples += int(present[segment].sum())
        if not len(indices):
            continue
        slow_denominator += len(indices)
        for feature in SLOW_FEATURES:
            usable = (
                provider.array(position, f"{feature}__available")[indices] > 0.5
            ) & (provider.array(position, f"{feature}__data_missing")[indices] <= 0.5)
            slow_numerators[feature] += int(usable.sum())
        industry_known += int(
            (provider.array(position, "industry_known")[indices] > 0.5).sum()
        )
        raw_available += int(
            (provider.array(position, "bar_available")[indices] > 0.5).sum()
        )
        for horizon in HORIZONS_V1:
            valid = provider.array(position, f"label_valid_{horizon}")[indices] > 0.5
            for name, token in (("AM", "morning"), ("PM", "afternoon")):
                label_counts[str(horizon)][name] += int(
                    (valid & (session[indices] == token)).sum()
                )
    if expected_samples != observed_samples or expected_samples == 0:
        raise CourageStrictReplayRepairAuditError("sample grid cardinality gate failed")
    if any(
        values[part] <= 0 for values in label_counts.values() for part in ("AM", "PM")
    ):
        raise CourageStrictReplayRepairAuditError("AM/PM label count gate failed")
    slow_coverage = {
        feature: slow_numerators[feature] / slow_denominator
        for feature in SLOW_FEATURES
    }
    if min(slow_coverage.values()) < 0.90:
        raise CourageStrictReplayRepairAuditError(
            f"slow feature coverage gate failed: {slow_coverage}"
        )
    industry_coverage = industry_known / slow_denominator
    raw_coverage = raw_available / slow_denominator
    if industry_coverage < 0.40:
        raise CourageStrictReplayRepairAuditError(
            f"industry coverage gate failed: {industry_coverage}"
        )
    if raw_coverage < 0.90:
        raise CourageStrictReplayRepairAuditError(
            f"raw bar coverage gate failed: {raw_coverage}"
        )
    status_counts = catalog.get("coverage", {}).get("label_status_counts", {})
    if (
        not status_counts
        or sum(
            int(counts.get("CORPORATE_ACTION_CROSSING", 0))
            for counts in status_counts.values()
        )
        <= 0
    ):
        raise CourageStrictReplayRepairAuditError(
            "corporate-action crossing mask evidence is absent"
        )
    return {
        "schema_version": "courage_strict_replay_repair_audit_v1",
        "decision": "PASS_CORRECTED_PROVIDER_HARD_GATES",
        "provider_catalog_sha256": _sha256(
            root / "_courage_strict_v1_qlib_catalog.json"
        ),
        "interval": [start, end],
        "signal_stride": signal_stride,
        "axis": axis_result,
        "grid": {
            "expected_samples": expected_samples,
            "observed_samples": observed_samples,
            "exact_equal": True,
        },
        "label_counts": label_counts,
        "slow_feature_coverage": slow_coverage,
        "industry_coverage": industry_coverage,
        "raw_bar_coverage": raw_coverage,
        "label_status_counts": status_counts,
    }


def audit_rolling_origin_purge_v1(
    *, provider_root: Path, origins: dict[str, dict[str, tuple[str, str]]]
) -> dict[str, Any]:
    """Prove every origin/head is purged by target end and availability."""
    provider = _Provider(provider_root.resolve())
    output: dict[str, Any] = {}
    for origin, split in origins.items():
        start, end = split["train"]
        segment = (provider.calendar >= pd.Timestamp(start)) & (
            provider.calendar < pd.Timestamp(end)
        )
        cutoff = int(provider.calendar.searchsorted(pd.Timestamp(end), side="left"))
        by_head: dict[str, Any] = {}
        for horizon in HORIZONS_V1:
            before = 0
            after = 0
            for position in range(len(provider.symbols)):
                refs = (
                    segment
                    & (provider.array(position, "pit_member") > 0.5)
                    & (provider.array(position, "signal_stride5") > 0.5)
                    & (provider.array(position, f"label_valid_{horizon}") > 0.5)
                )
                target_end = provider.array(
                    position, f"label_target_end_index_{horizon}"
                )
                available = provider.array(position, f"label_available_index_{horizon}")
                crossing = refs & ((target_end >= cutoff) | (available >= cutoff))
                before += int(crossing.sum())
                after += int(
                    (crossing & (target_end < cutoff) & (available < cutoff)).sum()
                )
            by_head[str(horizon)] = {
                "crossing_before_dynamic_purge": before,
                "crossing_after_dynamic_purge": after,
            }
            if after != 0:
                raise CourageStrictReplayRepairAuditError(
                    f"origin purge failed: {origin}/{horizon}"
                )
        output[origin] = by_head
    return {
        "schema_version": "courage_strict_rolling_origin_purge_audit_v1",
        "decision": "PASS_PER_ORIGIN_PER_HORIZON_LABEL_END_PURGE",
        "origins": output,
    }


def write_json_v1(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
