"""Oracle target-alignment diagnostic for external broad-index returns."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from qlib.contrib.data.absolute_return_direct_v1.source_semantics_v2 import (
    merge_opening_auction_into_first_bar_v2,
)
from qlib.contrib.data.absolute_return_index_market_state_v1 import (
    INDEX_CODES,
    SOURCE_END_EXCLUSIVE,
    _read_bounded,
)
from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import HORIZONS_V2
from qlib.contrib.data.absolute_return_market_state_v1 import make_origin_dataset


EXPERIMENT_ID: Final[str] = "absolute_return_index_target_alignment_v1"
FOCUS_HORIZONS: Final[tuple[int, ...]] = (240, 480)


class AbsoluteReturnIndexTargetAlignmentError(RuntimeError):
    """Raised when target-alignment inputs or temporal semantics drift."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_npy(path: Path, value: np.ndarray) -> dict[str, Any]:
    np.save(path, value, allow_pickle=False)
    return {
        "path": path.name,
        "sha256": _sha256(path),
        "shape": list(value.shape),
        "dtype": str(value.dtype),
    }


def build_future_index_return_overlay(
    *, project_root: Path, source_root: Path, output_root: Path
) -> Path:
    """Build close-to-close future index returns on exact stock-label offsets."""
    project_root = project_root.resolve()
    source_root = source_root.resolve()
    target = output_root.resolve()
    if target.exists():
        manifest = target / "manifest.json"
        if not manifest.is_file():
            raise AbsoluteReturnIndexTargetAlignmentError("overlay exists without manifest")
        return manifest

    base = make_origin_dataset(project_root, "origin_2026_03")
    provider = base.prepare_market("train", include_targetless=True).provider
    calendar = provider.calendar
    axis = pd.read_parquet(
        project_root
        / "data/absolute_return_direct_v1/source/official_axis/official_minute_axis.parquet"
    )
    axis = axis.loc[axis["exchange"].eq("SSE")].sort_values(
        ["session_date", "minute_slot"], kind="mergesort"
    ).reset_index(drop=True)
    for column in ("minute_window_start", "minute_window_end", "feature_ready_time"):
        axis[column] = pd.to_datetime(axis[column], utc=True).dt.tz_convert(
            "Asia/Shanghai"
        ).dt.tz_localize(None)
    if len(axis) != len(calendar) or not pd.DatetimeIndex(axis["feature_ready_time"]).equals(calendar):
        raise AbsoluteReturnIndexTargetAlignmentError("official-axis/provider parity failed")
    if axis["feature_ready_time"].max() >= pd.Timestamp(SOURCE_END_EXCLUSIVE):
        raise AbsoluteReturnIndexTargetAlignmentError("axis crossed April")

    close = np.zeros((len(calendar), len(INDEX_CODES)), dtype=np.float64)
    source_records = []
    for position, code in enumerate(INDEX_CODES):
        path = source_root / "index_1min" / f"{code}.parquet"
        raw = _read_bounded(path)
        merged = merge_opening_auction_into_first_bar_v2(raw)
        if not pd.DatetimeIndex(merged["trade_time"]).equals(
            pd.DatetimeIndex(axis["minute_window_end"])
        ):
            raise AbsoluteReturnIndexTargetAlignmentError(f"window-end parity failed: {code}")
        values = merged["close"].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise AbsoluteReturnIndexTargetAlignmentError(f"invalid close: {code}")
        close[:, position] = values
        source_records.append({"code": code, "path": str(path), "sha256": _sha256(path)})

    signal_ns = calendar.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    starts_ns = pd.DatetimeIndex(axis["minute_window_start"]).to_numpy(
        dtype="datetime64[ns]"
    ).astype(np.int64)
    entry = np.searchsorted(starts_ns, signal_ns, side="left")
    if (entry < 0).any() or (entry > len(axis)).any():
        raise AbsoluteReturnIndexTargetAlignmentError("entry offset outside axis")
    returns = np.zeros(
        (len(calendar), len(INDEX_CODES), len(HORIZONS_V2)), dtype=np.float32
    )
    valid = np.zeros_like(returns, dtype=bool)
    for h_position, horizon in enumerate(HORIZONS_V2):
        destination = entry + horizon
        usable = (entry < len(axis)) & (destination < len(axis))
        returns[usable, :, h_position] = (
            close[destination[usable]] / close[entry[usable]] - 1.0
        ).astype(np.float32)
        valid[usable, :, h_position] = True

    staging = target.parent / f".{target.name}.staging-{uuid.uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=False)
    files = [
        _write_npy(staging / "calendar_ns.npy", signal_ns),
        _write_npy(
            staging / "entry_offset.npy",
            np.where(entry < len(axis), entry, -1).astype(np.int32),
        ),
        _write_npy(staging / "future_index_return.npy", returns),
        _write_npy(staging / "future_index_return_valid.npy", valid),
    ]
    manifest = {
        "schema_version": "absolute_return_index_future_return_overlay_v1",
        "experiment_id": EXPERIMENT_ID,
        "decision": "PASS_FUTURE_INDEX_RETURN_ALIGNMENT_OVERLAY",
        "diagnostic_only_future_information": True,
        "deployable_input": False,
        "source_files": source_records,
        "index_codes": list(INDEX_CODES),
        "horizons": list(HORIZONS_V2),
        "entry_rule": "first_official_window_start_greater_or_equal_signal_time",
        "return_rule": "close_at_entry_plus_H_official_slots_over_entry_close_minus_one",
        "calendar_rows": len(calendar),
        "read_end_exclusive": SOURCE_END_EXCLUSIVE,
        "april_read": False,
        "may_read": False,
        "june_read": False,
        "files": files,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(staging, target)
    return target / "manifest.json"


def _metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    error = prediction - target
    pearson = (
        float(np.corrcoef(target, prediction)[0, 1])
        if np.std(target) > 0 and np.std(prediction) > 0
        else float("nan")
    )
    return {
        "rows": int(len(target)),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        "pearson": pearson,
        "target_std": float(np.std(target)),
        "prediction_std": float(np.std(prediction)),
        "residual_std_ratio": float(np.std(error) / max(np.std(target), 1e-12)),
    }


def segment_maturity_mask(
    project_root: Path, raw
) -> np.ndarray:
    """Return exact per-head maturity before this dataset segment's cutoff."""
    axis = pd.read_parquet(
        project_root
        / "data/absolute_return_direct_v1/source/official_axis/official_minute_axis.parquet"
    )
    axis = axis.loc[axis["exchange"].eq("SSE")].sort_values(
        ["session_date", "minute_slot"], kind="mergesort"
    ).reset_index(drop=True)
    for column in ("minute_window_start", "feature_ready_time"):
        axis[column] = pd.to_datetime(axis[column], utc=True).dt.tz_convert(
            "Asia/Shanghai"
        ).dt.tz_localize(None)
    signal_ns = raw.calendar[raw.ends].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    start_ns = pd.DatetimeIndex(axis["minute_window_start"]).to_numpy(
        dtype="datetime64[ns]"
    ).astype(np.int64)
    ready_ns = pd.DatetimeIndex(axis["feature_ready_time"]).to_numpy(
        dtype="datetime64[ns]"
    ).astype(np.int64)
    entry = np.searchsorted(start_ns, signal_ns, side="left")
    cutoff_ns = pd.Timestamp(raw.end).value
    result = np.zeros((len(raw.ends), len(HORIZONS_V2)), dtype=bool)
    for position, horizon in enumerate(HORIZONS_V2):
        destination = entry + horizon
        usable = (entry < len(axis)) & (destination < len(axis))
        result[usable, position] = ready_ns[destination[usable]] < cutoff_ns
    return result


def run_alignment(project_root: Path) -> dict[str, Any]:
    project_root = project_root.resolve()
    overlay_root = project_root / "data" / EXPERIMENT_ID / "future_index_returns"
    manifest = json.loads((overlay_root / "manifest.json").read_text())
    if manifest["decision"] != "PASS_FUTURE_INDEX_RETURN_ALIGNMENT_OVERLAY":
        raise AbsoluteReturnIndexTargetAlignmentError("future overlay not accepted")
    future = np.load(overlay_root / "future_index_return.npy", mmap_mode="r")
    future_valid = np.load(
        overlay_root / "future_index_return_valid.npy", mmap_mode="r"
    )
    dataset = make_origin_dataset(project_root, "origin_2026_01")
    train = dataset.prepare_market("train")
    valid = dataset.prepare_market("valid")
    train_mature = segment_maturity_mask(project_root, train)
    valid_mature = segment_maturity_mask(project_root, valid)
    result: dict[str, Any] = {
        "schema_version": "absolute_return_index_target_alignment_evaluation_v1",
        "experiment_id": EXPERIMENT_ID,
        "diagnostic_only_future_information": True,
        "by_horizon": {},
    }
    focus_pass = True
    for position, horizon in enumerate(HORIZONS_V2):
        train_mask = np.asarray(train.overlay.target_valid[train.ends, position], dtype=bool)
        train_mask &= train_mature[:, position]
        train_mask &= np.asarray(future_valid[train.ends, :, position]).all(axis=1)
        valid_mask = np.asarray(valid.overlay.target_valid[valid.ends, position], dtype=bool)
        valid_mask &= valid_mature[:, position]
        valid_mask &= np.asarray(future_valid[valid.ends, :, position]).all(axis=1)
        x_train = np.asarray(future[train.ends[train_mask], :, position], dtype=np.float64)
        y_train = np.asarray(
            train.overlay.target[train.ends[train_mask], position], dtype=np.float64
        )
        x_valid = np.asarray(future[valid.ends[valid_mask], :, position], dtype=np.float64)
        y_valid = np.asarray(
            valid.overlay.target[valid.ends[valid_mask], position], dtype=np.float64
        )
        design_train = np.column_stack((np.ones(len(x_train)), x_train))
        design_valid = np.column_stack((np.ones(len(x_valid)), x_valid))
        coefficients = np.linalg.lstsq(design_train, y_train, rcond=None)[0]
        prediction = design_valid @ coefficients
        model = _metrics(y_valid, prediction)
        baseline_predictions = {
            "zero": np.zeros(len(y_valid)),
            "train_mean": np.full(len(y_valid), y_train.mean()),
            "train_median": np.full(len(y_valid), np.median(y_train)),
        }
        baselines = {name: _metrics(y_valid, pred) for name, pred in baseline_predictions.items()}
        best_name = min(baselines, key=lambda name: baselines[name]["rmse"])
        skill = 1.0 - float(model["rmse"]) / float(baselines[best_name]["rmse"])
        single = {}
        for index_position, code in enumerate(INDEX_CODES):
            one_train = np.column_stack((np.ones(len(x_train)), x_train[:, index_position]))
            one_valid = np.column_stack((np.ones(len(x_valid)), x_valid[:, index_position]))
            beta = np.linalg.lstsq(one_train, y_train, rcond=None)[0]
            single[code] = _metrics(y_valid, one_valid @ beta) | {
                "coefficients": beta.tolist()
            }
        item_pass = bool(model["pearson"] >= 0.70 and skill >= 0.20)
        if horizon in FOCUS_HORIZONS:
            focus_pass &= item_pass
        result["by_horizon"][str(horizon)] = {
            "five_index_ols": model,
            "coefficients": coefficients.tolist(),
            "baselines": baselines,
            "best_no_information_baseline": best_name,
            "rmse_skill_vs_best_no_information": float(skill),
            "single_index_mappings": single,
            "focus_gate_pass": item_pass if horizon in FOCUS_HORIZONS else None,
            "train_rows_excluded_by_segment_maturity": int(
                np.sum(~train_mature[:, position])
            ),
            "valid_rows_excluded_by_segment_maturity": int(
                np.sum(~valid_mature[:, position])
            ),
        }
    result.update(
        {
            "focus_horizons": list(FOCUS_HORIZONS),
            "alignment_gate": "PASS" if focus_pass else "FAIL",
            "conditional_240_480_calibration_authorized": bool(focus_pass),
            "model_training_executed": False,
            "april_read": False,
            "may_read": False,
            "june_read": False,
        }
    )
    return result


__all__ = [
    "AbsoluteReturnIndexTargetAlignmentError",
    "EXPERIMENT_ID",
    "FOCUS_HORIZONS",
    "build_future_index_return_overlay",
    "run_alignment",
    "segment_maturity_mask",
]
