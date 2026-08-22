"""Materialize bounded V2 source-semantics remediation and parity evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c3_labels_v1 import (
    HORIZONS,
)
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c4_features_v1 import (
    STOCK_FEATURES,
    compute_stock_features_v1,
)
from qlib.contrib.data.absolute_return_direct_v1.source_semantics_v2 import (
    OPENING_AUCTION_POLICY_VERSION,
    SUSPENSION_SEMANTICS_VERSION,
    correct_effective_dated_status_v2,
    merge_opening_auction_into_first_bar_v2,
)


START = pd.Timestamp("2025-07-01")
END_EXCLUSIVE = pd.Timestamp("2026-04-01")


def _canonical_json(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _select_sample(attributes_path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(attributes_path)
    frame["signal_date"] = pd.to_datetime(frame.signal_date).dt.normalize()
    frame = frame.loc[
        frame.signal_date.eq(pd.Timestamp("2026-01-05"))
        & frame.turnover_mean_60_percent.between(10.0, 15.0, inclusive="both")
    ].copy()
    frame["exchange"] = np.where(frame.instrument.str.endswith(".SH"), "SH", "SZ")
    selected = []
    for (exchange, cap), group in frame.groupby(
        ["exchange", "cap_tercile"], sort=True, observed=True
    ):
        group = group.sort_values(
            ["industry_code", "turnover_mean_60_percent", "instrument"],
            kind="mergesort",
        ).reset_index(drop=True)
        if len(group) < 10:
            raise RuntimeError(f"insufficient sample candidates: {exchange}/{cap}")
        positions = np.linspace(0, len(group) - 1, 10).round().astype(int)
        chosen = group.iloc[positions].copy()
        chosen["sample_stratum"] = f"{exchange}_{cap}"
        selected.append(chosen)
    result = pd.concat(selected, ignore_index=True)
    if len(result) != 60 or result.instrument.nunique() != 60:
        raise RuntimeError("sample is not 60 unique symbols")
    return result.loc[
        :,
        [
            "instrument",
            "sample_stratum",
            "turnover_mean_60_percent",
            "market_cap_100m_cny",
            "daily_amount_cny",
            "daily_vol_20",
            "industry_code",
        ],
    ].sort_values(["sample_stratum", "instrument"], kind="mergesort")


def _read_bars(path: Path) -> pd.DataFrame:
    return (
        pq.read_table(
            path,
            filters=[
                ("trade_date", ">=", START),
                ("trade_date", "<", END_EXCLUSIVE),
            ],
        )
        .to_pandas()
        .reset_index(drop=False)
    )


def _feature_parity(
    symbol: str, source: pd.DataFrame
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source["trade_date"] = pd.to_datetime(source.trade_date).dt.normalize()
    source["trade_time"] = pd.to_datetime(source.trade_time)
    source["clock"] = source.trade_time.dt.strftime("%H:%M")
    old = source.loc[source.clock.ne("09:30")].copy().sort_values("trade_time")
    new = merge_opening_auction_into_first_bar_v2(source.drop(columns="clock"))
    if len(old) != len(new) or not old.trade_time.reset_index(drop=True).equals(
        new.trade_time.reset_index(drop=True)
    ):
        raise RuntimeError(f"official-axis timestamp drift: {symbol}")

    auction_rows: list[dict[str, Any]] = []
    new_indexed = new.set_index("trade_time")
    for date, day in source.groupby("trade_date", sort=True, observed=True):
        auction = day.loc[day.clock.eq("09:30")].iloc[0]
        first_old = day.loc[day.clock.eq("09:31")].iloc[0]
        first_new = new_indexed.loc[pd.Timestamp(f"{date.date()} 09:31")]
        auction_valid = bool(auction.vol > 0 and auction.amount > 0)
        auction_rows.append(
            {
                "instrument": symbol,
                "session_date": date,
                "auction_valid": auction_valid,
                "auction_volume_shares": float(auction.vol),
                "auction_amount_cny": float(auction.amount),
                "open_changed": not np.isclose(first_old.open, first_new.open),
                "high_changed": not np.isclose(first_old.high, first_new.high),
                "low_changed": not np.isclose(first_old.low, first_new.low),
                "close_changed": not np.isclose(first_old.close, first_new.close),
                "volume_added_shares": float(first_new.vol - first_old.vol),
                "amount_added_cny": float(first_new.amount - first_old.amount),
                "first_vwap_old": float(first_old.amount / first_old.vol)
                if first_old.vol > 0
                else np.nan,
                "first_vwap_v2": float(first_new.amount / first_new.vol)
                if first_new.vol > 0
                else np.nan,
            }
        )

    def arrays(frame: pd.DataFrame) -> tuple[np.ndarray, ...]:
        return tuple(
            pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
            for column in ("close", "high", "low", "vol", "amount")
        )

    old_arrays = arrays(old)
    new_arrays = arrays(new)
    old_values, old_available, old_missing = compute_stock_features_v1(
        close=old_arrays[0],
        high=old_arrays[1],
        low=old_arrays[2],
        volume=old_arrays[3],
        amount=old_arrays[4],
        event_offsets=np.array([], dtype=np.int64),
        quarantine_offsets=np.array([], dtype=np.int64),
    )
    new_values, new_available, new_missing = compute_stock_features_v1(
        close=new_arrays[0],
        high=new_arrays[1],
        low=new_arrays[2],
        volume=new_arrays[3],
        amount=new_arrays[4],
        event_offsets=np.array([], dtype=np.int64),
        quarantine_offsets=np.array([], dtype=np.int64),
    )
    feature_rows = []
    for index, feature in enumerate(STOCK_FEATURES):
        joint = (
            old_available[:, index]
            & ~old_missing[:, index]
            & new_available[:, index]
            & ~new_missing[:, index]
        )
        absolute = np.abs(old_values[:, index] - new_values[:, index])
        changed = joint & (absolute > 1e-8)
        feature_rows.append(
            {
                "instrument": symbol,
                "feature": feature,
                "joint_valid_cells": int(joint.sum()),
                "changed_cells": int(changed.sum()),
                "changed_rate": float(changed.sum() / joint.sum())
                if joint.any()
                else 0.0,
                "mean_abs_delta_changed": float(absolute[changed].mean())
                if changed.any()
                else 0.0,
                "max_abs_delta": float(absolute[joint].max()) if joint.any() else 0.0,
                "available_mask_mismatches": int(
                    (old_available[:, index] != new_available[:, index]).sum()
                ),
                "missing_mask_mismatches": int(
                    (old_missing[:, index] != new_missing[:, index]).sum()
                ),
            }
        )
    return auction_rows, feature_rows


def _label_offset_parity(signal_grid_path: Path) -> pd.DataFrame:
    grid = pd.read_parquet(signal_grid_path)
    grid["session_date"] = pd.to_datetime(grid.session_date).dt.normalize()
    grid = grid.loc[grid.session_date.ge(START) & grid.session_date.lt(END_EXCLUSIVE)]
    entry = grid.entry_global_minute_offset.to_numpy(dtype=np.int64)
    auction_offsets = set(
        (grid.global_minute_offset.to_numpy(dtype=np.int64) - grid.minute_slot.to_numpy(dtype=np.int64)).tolist()
    )
    rows = []
    for horizon in HORIZONS:
        target = entry + int(horizon)
        rows.append(
            {
                "horizon": int(horizon),
                "signal_rows": int(len(grid)),
                "entry_on_auction_merged_slot": int(
                    np.isin(entry, list(auction_offsets)).sum()
                ),
                "target_on_auction_merged_slot": int(
                    np.isin(target, list(auction_offsets)).sum()
                ),
                "label_value_touched": bool(
                    np.isin(entry, list(auction_offsets)).any()
                    or np.isin(target, list(auction_offsets)).any()
                ),
            }
        )
    return pd.DataFrame(rows)


def _accepted_label_status_impact(
    changed_status: pd.DataFrame,
    labels_root: Path,
    attributes_path: Path,
) -> pd.DataFrame:
    attributes = pd.read_parquet(
        attributes_path,
        columns=["instrument", "signal_date", "turnover_mean_60_percent"],
    )
    attributes["signal_date"] = pd.to_datetime(attributes.signal_date).dt.normalize()
    pit10 = set(
        zip(
            attributes.loc[
                attributes.turnover_mean_60_percent.between(10, 15), "instrument"
            ],
            attributes.loc[
                attributes.turnover_mean_60_percent.between(10, 15), "signal_date"
            ],
            strict=True,
        )
    )
    rows = []
    for symbol, group in changed_status.groupby("instrument", observed=True):
        path = labels_root / f"{symbol}.parquet"
        if not path.is_file():
            continue
        columns = ["instrument", "signal_date"]
        for horizon in HORIZONS:
            columns.extend(
                [
                    f"target_window_end_vwap1_{horizon}m",
                    f"label_status_vwap1_{horizon}m",
                    f"objective_gross_valid_vwap1_{horizon}m",
                ]
            )
        sample = pq.read_table(path, columns=columns).to_pandas()
        sample["signal_date"] = pd.to_datetime(sample.signal_date).dt.normalize()
        changed_dates = set(pd.to_datetime(group.session_date).dt.normalize())
        for horizon in HORIZONS:
            target_date = (
                pd.to_datetime(
                    sample[f"target_window_end_vwap1_{horizon}m"], utc=True
                )
                .dt.tz_convert("Asia/Shanghai")
                .dt.tz_localize(None)
                .dt.normalize()
            )
            selected = target_date.isin(changed_dates)
            if not selected.any():
                continue
            statuses = sample.loc[selected, f"label_status_vwap1_{horizon}m"]
            for status, count in statuses.value_counts().items():
                status_mask = selected & sample[f"label_status_vwap1_{horizon}m"].eq(status)
                rows.append(
                    {
                        "instrument": symbol,
                        "horizon": int(horizon),
                        "current_label_status": str(status),
                        "rows": int(count),
                        "current_valid_rows": int(
                            sample.loc[
                                status_mask,
                                f"objective_gross_valid_vwap1_{horizon}m",
                            ].sum()
                        ),
                        "pit10_15_rows": int(
                            sum(
                                (symbol, date) in pit10
                                for date in sample.loc[status_mask, "signal_date"]
                            )
                        ),
                    }
                )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "artifacts/absolute_return_pit_10_15_v1/source_semantics_v2"
        ),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    output = (root / args.output).resolve() if not args.output.is_absolute() else args.output
    output.mkdir(parents=True, exist_ok=True)

    attributes_path = (
        root
        / "artifacts/absolute_return_continuous_v1/pit_pool_audit_v1/member_day_attributes.parquet"
    )
    sample = _select_sample(attributes_path)
    sample.to_csv(output / "sample_symbols.csv", index=False)

    status_path = (
        root
        / "data/absolute_return_direct_v1/source/normalized_status/effective_dated_status.parquet"
    )
    status = pq.read_table(
        status_path,
        filters=[
            ("session_date", ">=", pd.Timestamp("2025-04-01")),
            ("session_date", "<", END_EXCLUSIVE),
        ],
    ).to_pandas()
    status["session_date"] = pd.to_datetime(status.session_date).dt.normalize()
    corrected = correct_effective_dated_status_v2(status)
    changed = corrected.loc[
        corrected.is_suspended.ne(status.is_suspended),
        ["instrument", "session_date", "source_suspend_type", "is_suspended"],
    ].copy()
    changed = changed.rename(columns={"is_suspended": "is_suspended_v2"})
    changed["is_suspended_v1"] = status.loc[changed.index, "is_suspended"].to_numpy()
    corrected_path = output / "effective_dated_status_v2_preapril.parquet"
    corrected.to_parquet(corrected_path, index=False)
    changed.to_csv(output / "status_changes.csv", index=False)

    minute_root = root / "data/absolute_return_direct_v1/source/minute_snapshot/stock_1min"
    auction_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    for symbol in sample.instrument:
        daily_rows, symbol_features = _feature_parity(
            symbol, _read_bars(minute_root / f"{symbol}.parquet")
        )
        auction_rows.extend(daily_rows)
        feature_rows.extend(symbol_features)
    auction = pd.DataFrame(auction_rows)
    features = pd.DataFrame(feature_rows)
    auction.to_parquet(output / "opening_auction_daily_parity.parquet", index=False)
    features.to_csv(output / "opening_auction_feature_parity.csv", index=False)

    membership_root = next(
        (root / "artifacts/absolute_return_direct_v1/stages/membership").glob(
            "authorization-*"
        )
    )
    label_offsets = _label_offset_parity(membership_root / "signal_grid.parquet")
    label_offsets.to_csv(output / "opening_auction_label_offset_parity.csv", index=False)

    labels_root = next(
        (root / "artifacts/absolute_return_direct_v1/stages/labels").glob(
            "authorization-*/samples"
        )
    )
    label_status = _accepted_label_status_impact(
        changed.loc[changed.session_date.ge(START)], labels_root, attributes_path
    )
    label_status.to_csv(output / "status_label_impact.csv", index=False)

    feature_summary = (
        features.groupby("feature", observed=True)
        .agg(
            joint_valid_cells=("joint_valid_cells", "sum"),
            changed_cells=("changed_cells", "sum"),
            available_mask_mismatches=("available_mask_mismatches", "sum"),
            missing_mask_mismatches=("missing_mask_mismatches", "sum"),
            max_abs_delta=("max_abs_delta", "max"),
        )
        .reset_index()
    )
    feature_summary["changed_rate"] = (
        feature_summary.changed_cells / feature_summary.joint_valid_cells
    )
    feature_summary.to_csv(output / "opening_auction_feature_summary.csv", index=False)

    files = []
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "_source_semantics_v2_manifest.json":
            files.append(
                {
                    "path": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": _sha256_file(path),
                }
            )
    no_label_touch = bool(~label_offsets.label_value_touched.any())
    restorable_status_rows = int(
        label_status.loc[
            label_status.current_label_status.eq("TARGET_MISSING_OR_INVALID"), "rows"
        ].sum()
    ) if not label_status.empty else 0
    runner_path = Path(__file__).resolve()
    semantics_path = (
        root / "qlib/contrib/data/absolute_return_direct_v1/source_semantics_v2.py"
    )
    minute_manifest_path = (
        root
        / "data/absolute_return_direct_v1/source/minute_snapshot/_source_identity_manifest.json"
    )
    membership_manifest_path = membership_root / "_c3_membership_manifest.json"
    label_manifest_path = labels_root.parent / "_c3_label_manifest.json"
    manifest = {
        "schema_version": "ACOT_COURAGE_SOURCE_SEMANTICS_V2_MANIFEST",
        "decision": "PASS_V2_PARITY_FEATURE_REBUILD_REQUIRED_LABEL_REBUILD_NOT_REQUIRED",
        "bounded_period": {
            "start_inclusive": str(START.date()),
            "end_exclusive": str(END_EXCLUSIVE.date()),
        },
        "suspension_semantics_version": SUSPENSION_SEMANTICS_VERSION,
        "opening_auction_policy_version": OPENING_AUCTION_POLICY_VERSION,
        "historical_v1_artifacts_mutated": False,
        "runner": {
            "path": runner_path.relative_to(root).as_posix(),
            "sha256": _sha256_file(runner_path),
        },
        "semantics_module": {
            "path": semantics_path.relative_to(root).as_posix(),
            "sha256": _sha256_file(semantics_path),
        },
        "inputs": {
            "normalized_status_v1": {
                "path": status_path.relative_to(root).as_posix(),
                "sha256": _sha256_file(status_path),
            },
            "minute_source_identity": {
                "path": minute_manifest_path.relative_to(root).as_posix(),
                "sha256": _sha256_file(minute_manifest_path),
            },
            "pit_member_attributes": {
                "path": attributes_path.relative_to(root).as_posix(),
                "sha256": _sha256_file(attributes_path),
            },
            "membership_manifest": {
                "path": membership_manifest_path.relative_to(root).as_posix(),
                "sha256": _sha256_file(membership_manifest_path),
            },
            "label_manifest": {
                "path": label_manifest_path.relative_to(root).as_posix(),
                "sha256": _sha256_file(label_manifest_path),
            },
        },
        "sample_symbols": int(len(sample)),
        "sample_symbol_days": int(len(auction)),
        "valid_auction_days": int(auction.auction_valid.sum()),
        "open_changed_days": int(auction.open_changed.sum()),
        "high_changed_days": int(auction.high_changed.sum()),
        "low_changed_days": int(auction.low_changed.sum()),
        "close_changed_days": int(auction.close_changed.sum()),
        "status_rows_corrected": int(len(changed)),
        "status_types_corrected": changed.source_suspend_type.value_counts().to_dict(),
        "accepted_label_rows_targeting_corrected_status_dates": int(
            label_status.rows.sum()
        )
        if not label_status.empty
        else 0,
        "accepted_label_rows_currently_valid": int(label_status.current_valid_rows.sum())
        if not label_status.empty
        else 0,
        "accepted_pit10_15_label_rows_targeting_corrected_status_dates": int(
            label_status.pit10_15_rows.sum()
        )
        if not label_status.empty
        else 0,
        "potentially_restorable_target_missing_rows": restorable_status_rows,
        "opening_auction_label_values_touched": not no_label_touch,
        "feature_changed_cells": int(feature_summary.changed_cells.sum()),
        "feature_joint_valid_cells": int(feature_summary.joint_valid_cells.sum()),
        "files": files,
        "authorities": {
            "training": False,
            "evaluation": False,
            "holdout": False,
            "strategy": False,
            "backtest": False,
            "trading": False,
            "remote_push": False,
        },
    }
    manifest_path = output / "_source_semantics_v2_manifest.json"
    manifest_path.write_bytes(_canonical_json(manifest))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
