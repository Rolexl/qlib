#!/usr/bin/env python3
"""Materialize eight causal feature channels over the immutable minute axis."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v1.overlay import (
    ImmutableMinuteProvider,
    canonical_json,
    sha256_file,
)
from qlib.contrib.data.cross_sectional_alpha_v3.feature_reconstruction import (
    RECONSTRUCTED_FEATURES,
    compute_stock_path_features,
    same_minute_t1_abnormal_amount,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v3/config.json"
CONFIG_VALUE = json.loads(CONFIG.read_text())
V2_CONFIG = ROOT / CONFIG_VALUE["immutable_v2_inputs"]["v2_config"]
V2_VALUE = json.loads(V2_CONFIG.read_text())
V1_CONFIG = ROOT / V2_VALUE["immutable_v1_inputs"]["v1_config"]
V1_VALUE = json.loads(V1_CONFIG.read_text())
PROVIDER_ROOT = ROOT / V1_VALUE["roots"]["provider_root"]
OUTPUT = ROOT / CONFIG_VALUE["roots"]["feature_overlay_root"]
FEATURE_PARTIAL = OUTPUT / "features.partial.npy"
FEATURE_FINAL = OUTPUT / "features.npy"
ELIGIBLE_PARTIAL = OUTPUT / "eligible.partial.npy"
INDUSTRY_PARTIAL = OUTPUT / "industry.partial.npy"

_SYMBOLS: tuple[str, ...] = ()
_LENGTH = 0
_SESSIONS = 0


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def array(position: int, field: str) -> np.memmap:
    path = PROVIDER_ROOT / "features" / _SYMBOLS[position].lower() / f"{field.lower()}.1min.bin"
    return np.memmap(path, dtype="<f4", mode="r", offset=4, shape=(_LENGTH,))


def ret60(close: np.ndarray, bar_usable: np.ndarray, ret20_usable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = np.full(len(close), np.nan, dtype=np.float64)
    usable = np.zeros(len(close), dtype=bool)
    raw[60:] = close[60:] / close[:-60] - 1.0
    usable[60:] = (
        bar_usable[60:] & bar_usable[:-60]
        & ret20_usable[60:] & ret20_usable[40:-20] & ret20_usable[20:-40]
        & np.isfinite(raw[60:])
    )
    return raw, usable


def build_stock_row(position: int) -> tuple[int, int]:
    feature = np.lib.format.open_memmap(FEATURE_PARTIAL, mode="r+")
    eligible = np.lib.format.open_memmap(ELIGIBLE_PARTIAL, mode="r+")
    industry = np.lib.format.open_memmap(INDUSTRY_PARTIAL, mode="r+")
    close = np.asarray(array(position, "close"), dtype=np.float64)
    amount = np.asarray(array(position, "amount"), dtype=np.float64)
    bar = (
        (array(position, "bar_available") > 0.5)
        & (array(position, "bar_data_missing") <= 0.5)
        & np.isfinite(close) & (close > 0) & np.isfinite(amount) & (amount > 0)
    )
    ret1 = np.asarray(array(position, "stock_ret_1"), dtype=np.float64)
    ret1_ok = (
        (array(position, "stock_ret_1__available") > 0.5)
        & (array(position, "stock_ret_1__data_missing") <= 0.5) & np.isfinite(ret1)
    )
    ret20_value = np.asarray(array(position, "stock_ret_20"), dtype=np.float64)
    ret20_ok = (
        (array(position, "stock_ret_20__available") > 0.5)
        & (array(position, "stock_ret_20__data_missing") <= 0.5) & np.isfinite(ret20_value)
    )
    amount_ratio = np.asarray(array(position, "stock_amount_ratio_20"), dtype=np.float64)
    amount_ratio_ok = (
        (array(position, "stock_amount_ratio_20__available") > 0.5)
        & (array(position, "stock_amount_ratio_20__data_missing") <= 0.5)
        & np.isfinite(amount_ratio) & (amount_ratio > 0)
    )
    stock = compute_stock_path_features(
        close=close, amount=amount, bar_usable=bar, ret1=ret1, ret1_usable=ret1_ok,
        stock_ret20=ret20_value, stock_ret20_usable=ret20_ok,
        amount_ratio20=amount_ratio, amount_ratio20_usable=amount_ratio_ok,
    )
    abnormal, abnormal_ok = same_minute_t1_abnormal_amount(
        amount=amount, bar_usable=bar, sessions=_SESSIONS,
        slots_per_session=240, history_sessions=20,
    )
    return60, return60_ok = ret60(close, bar, ret20_ok)
    sources = (
        stock["stock_return_20"],
        (return60, return60_ok),
        stock["amount_20"],
        (abnormal, abnormal_ok),
        stock["signed_trend_consistency_20"],
        stock["upside_downside_realized_vol_log_ratio_20"],
        stock["price_impact_proxy_20"],
        stock["jump_concentration_20"],
    )
    for channel, (raw, usable) in enumerate(sources):
        feature[position, :, channel] = np.where(usable & np.isfinite(raw), raw, np.nan).astype(np.float32)
    eligible[position] = (
        (array(position, "pit_member") > 0.5)
        & (array(position, "signal_legal") > 0.5)
    )
    raw_industry = np.asarray(array(position, "industry_id"), dtype=np.float32)
    industry[position] = np.where(np.isfinite(raw_industry), raw_industry, 0).astype(np.int16)
    return position, int(np.isfinite(feature[position]).sum())


def percentile_against(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    reference = np.sort(np.asarray(reference, dtype=np.float64))
    values = np.asarray(values, dtype=np.float64)
    result = np.full(len(values), np.nan, dtype=np.float64)
    valid = np.isfinite(values)
    if len(reference) and valid.any():
        left = np.searchsorted(reference, values[valid], side="left")
        right = np.searchsorted(reference, values[valid], side="right")
        result[valid] = (left + right + 1.0) / (2.0 * len(reference))
    return result


def cross_section_chunk(bounds: tuple[int, int]) -> tuple[int, int, int]:
    left, right = bounds
    feature = np.lib.format.open_memmap(FEATURE_PARTIAL, mode="r+")
    eligible = np.lib.format.open_memmap(ELIGIBLE_PARTIAL, mode="r")
    industry = np.lib.format.open_memmap(INDUSTRY_PARTIAL, mode="r")
    raw = np.asarray(feature[:, left:right, :3], dtype=np.float64).copy()
    accepted = 0
    for local, calendar in enumerate(range(left, right)):
        active = np.asarray(eligible[:, calendar], dtype=bool)
        ids = np.asarray(industry[:, calendar], dtype=np.int16)
        ret20_value, ret60_value, amount20 = raw[:, local, 0], raw[:, local, 1], raw[:, local, 2]
        valid20 = active & np.isfinite(ret20_value)
        valid60 = active & np.isfinite(ret60_value)
        valid_amount = active & np.isfinite(amount20)
        if valid20.sum() < 100 or valid60.sum() < 100 or valid_amount.sum() < 100:
            feature[:, calendar, :3] = np.nan
            continue
        pool20 = float(np.median(ret20_value[valid20]))
        pool60 = float(np.median(ret60_value[valid60]))
        center20 = np.full(len(ids), pool20, dtype=np.float64)
        amount_pct = percentile_against(amount20[valid_amount], amount20)
        for code in np.unique(ids[valid20 & (ids > 0)]):
            member20 = valid20 & (ids == code)
            if member20.sum() >= 5:
                center20[ids == code] = np.median(ret20_value[member20])
            member_amount = valid_amount & (ids == code)
            if member_amount.sum() >= 5:
                selected = ids == code
                amount_pct[selected] = percentile_against(amount20[member_amount], amount20[selected])
        feature[:, calendar, 0] = np.where(
            np.isfinite(ret20_value), ret20_value - center20, np.nan
        ).astype(np.float32)
        feature[:, calendar, 1] = np.where(
            np.isfinite(ret60_value), ret60_value - pool60, np.nan
        ).astype(np.float32)
        feature[:, calendar, 2] = amount_pct.astype(np.float32)
        accepted += 1
    return left, right, accepted


def verify_existing(config_sha: str) -> bool:
    manifest_path = OUTPUT / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("config_sha256") != config_sha or manifest.get("decision") != "PASS_V3_FEATURE_SEQUENCE_MATERIALIZATION":
        raise RuntimeError("existing V3 feature overlay identity drift")
    for item in manifest["files"]:
        path = OUTPUT / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"existing V3 feature overlay byte drift: {path}")
    return True


def main() -> None:
    config_sha = sha256_file(CONFIG)
    if verify_existing(config_sha):
        print(json.dumps({"decision": "REUSE_PASS_V3_FEATURE_SEQUENCE_MATERIALIZATION"}, indent=2))
        return
    for name in ("v2_config", "v2_training_manifest", "feature_probe_manifest", "feature_probe_verification"):
        path = ROOT / CONFIG_VALUE["immutable_v2_inputs"][name]
        if sha256_file(path) != CONFIG_VALUE["immutable_v2_inputs"][f"{name}_sha256"]:
            raise RuntimeError(f"V3 upstream hash drift: {name}")
    provider = ImmutableMinuteProvider(
        PROVIDER_ROOT, expected_catalog_sha256=V1_VALUE["identity"]["provider_catalog_sha256"]
    )
    calendar = provider.calendar
    counts = calendar.normalize().value_counts(sort=False)
    if not (counts.to_numpy() == 240).all() or len(calendar) != len(counts) * 240:
        raise RuntimeError("official axis is not rectangular 240-slot sessions")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    global _SYMBOLS, _LENGTH, _SESSIONS
    _SYMBOLS = provider.qlib_symbols
    _LENGTH = len(calendar)
    _SESSIONS = len(counts)
    symbols = len(_SYMBOLS)
    np.lib.format.open_memmap(
        FEATURE_PARTIAL, mode="w+", dtype=np.float32,
        shape=(symbols, _LENGTH, len(RECONSTRUCTED_FEATURES)),
    )[:] = np.nan
    np.lib.format.open_memmap(
        ELIGIBLE_PARTIAL, mode="w+", dtype=bool, shape=(symbols, _LENGTH)
    )[:] = False
    np.lib.format.open_memmap(
        INDUSTRY_PARTIAL, mode="w+", dtype=np.int16, shape=(symbols, _LENGTH)
    )[:] = 0
    context = mp.get_context("fork")
    with context.Pool(processes=32) as pool:
        for completed, (position, finite) in enumerate(
            pool.imap_unordered(build_stock_row, range(symbols), chunksize=1), start=1
        ):
            if completed % 100 == 0:
                print(json.dumps({"stock_rows_done": completed, "symbols": symbols, "last_position": position, "finite": finite}), flush=True)
    chunks = [(left, min(left + 2400, _LENGTH)) for left in range(0, _LENGTH, 2400)]
    with context.Pool(processes=min(32, len(chunks))) as pool:
        for completed, result in enumerate(pool.imap_unordered(cross_section_chunk, chunks), start=1):
            print(json.dumps({"cross_chunks_done": completed, "chunks": len(chunks), "result": result}), flush=True)
    feature = np.lib.format.open_memmap(FEATURE_PARTIAL, mode="r+")
    coverage = np.isfinite(feature).mean(axis=(0, 1))
    if not np.isfinite(feature[np.isfinite(feature)]).all():
        raise RuntimeError("V3 feature overlay contains infinite values")
    del feature
    os.replace(FEATURE_PARTIAL, FEATURE_FINAL)
    ELIGIBLE_PARTIAL.unlink()
    INDUSTRY_PARTIAL.unlink()
    files = [{
        "path": FEATURE_FINAL.name,
        "bytes": FEATURE_FINAL.stat().st_size,
        "sha256": sha256_file(FEATURE_FINAL),
        "shape": [symbols, _LENGTH, len(RECONSTRUCTED_FEATURES)],
        "dtype": "float32",
    }]
    manifest = {
        "schema_version": "cross_sectional_alpha_v3_feature_sequence_manifest_v1",
        "decision": "PASS_V3_FEATURE_SEQUENCE_MATERIALIZATION",
        "config_sha256": config_sha,
        "provider_catalog_sha256": V1_VALUE["identity"]["provider_catalog_sha256"],
        "feature_order": list(RECONSTRUCTED_FEATURES),
        "coverage_full_provider": dict(zip(RECONSTRUCTED_FEATURES, coverage.tolist(), strict=True)),
        "cross_section_population": "current_minute_pit_member_and_signal_legal_only_no_label_validity",
        "prior_endpoint_probe_cross_sectional_parity_required": False,
        "prior_endpoint_probe_cross_sectional_parity_exclusion_reason": "probe_rows_are_label_mature_prediction_population_while_training_features_must_not_use_future_label_validity",
        "stock_only_formula_identity_sha256": sha256_file(
            ROOT / "qlib/contrib/data/cross_sectional_alpha_v3/feature_reconstruction.py"
        ),
        "calendar_rows": _LENGTH,
        "sessions": _SESSIONS,
        "symbols": symbols,
        "files": files,
        "april_or_later_read": False,
        "future_label_field_read_for_feature_construction": False,
    }
    atomic_json(OUTPUT / "manifest.json", manifest)
    print(json.dumps({"decision": manifest["decision"], "coverage": manifest["coverage_full_provider"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
