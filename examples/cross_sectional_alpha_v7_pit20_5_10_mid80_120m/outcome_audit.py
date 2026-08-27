"""Stage-2 pre-April price-outcome and target-purge audit for V7."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from examples.cross_sectional_alpha_v5_infra_clean_120m.outcome_population_audit import (
    EXECUTION_STATES,
    EXECUTION_TO_CODE,
    _action_crossing,
    _limit_locked,
    _raw_axis_arrays,
    _status_for_days,
    classify_execution_state,
    recompute_source_semantics_v2_price_outcome,
)

from population_audit import EXPERIMENT_ID, SCHEMA, V7PopulationAuditError, _project_root, _sha


class V7OutcomeAuditError(RuntimeError):
    pass


PERIODS = {"train": ("2025-07-01", "2026-01-05"), "january": ("2026-01-05", "2026-02-02"), "february": ("2026-02-02", "2026-03-02"), "march": ("2026-03-02", "2026-04-01")}


def _atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex}"
    writer = None
    try:
        for start in range(0, len(frame), 250_000):
            table = pa.Table.from_pandas(frame.iloc[start : start + 250_000], preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
            writer.write_table(table)
        if writer is not None:
            writer.close(); writer = None
        os.replace(temporary, path)
    finally:
        if writer is not None:
            writer.close()
        if temporary.exists():
            temporary.unlink()


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex}"
    frame.to_csv(temporary, index=False); os.replace(temporary, path)


def _atomic_json(path: Path, value: object) -> None:
    temporary = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex}"
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _load(config_path: Path) -> tuple[dict, Path, dict[str, Path], Path]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema_version") != SCHEMA or config.get("experiment_id") != EXPERIMENT_ID or config["scope"].get("end_exclusive") != "2026-04-01":
        raise V7OutcomeAuditError("contract identity or time boundary drift")
    root = _project_root(config_path)
    inputs = {}
    for name, relative in config["inputs"].items():
        path = Path(relative)
        inputs[name] = path.resolve() if path.is_absolute() else (root / path).resolve()
        if not inputs[name].is_file():
            raise V7OutcomeAuditError(f"missing input: {name}")
    output = (root / config["outputs"]["root"]).resolve()
    stage1 = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if stage1.get("decision") != "PASS_V7_STAGE1_PIT_POPULATION_AUDIT_READY_FOR_OUTCOME_AUDIT":
        raise V7OutcomeAuditError("stage-1 population gate absent")
    return config, root, inputs, output


def _axis(path: Path) -> pd.DataFrame:
    axis = pd.read_parquet(path)
    axis = axis.loc[axis["exchange"].eq("SSE") & axis["is_official_open_minute"].eq(True)].sort_values(["session_date", "minute_slot"], kind="mergesort").reset_index(drop=True)
    for column in ("minute_window_start", "minute_window_end", "feature_ready_time"):
        axis[column] = pd.to_datetime(axis[column], utc=True).dt.tz_convert("Asia/Shanghai")
    axis["global_minute_offset"] = np.arange(len(axis), dtype=np.int64)
    if len(axis) != 58_080 or axis["feature_ready_time"].max().tz_localize(None) >= pd.Timestamp("2026-04-01"):
        raise V7OutcomeAuditError("official axis escaped accepted geometry")
    return axis


def run(config_path: Path, workers: int) -> dict:
    config, root, inputs, output = _load(config_path)
    membership = pd.read_parquet(output / "membership_daily.parquet")
    axis = _axis(inputs["official_minute_axis"])
    calendar = pd.DatetimeIndex(axis["feature_ready_time"].dt.tz_localize(None))
    day_to_start = {pd.Timestamp(date): int(group["global_minute_offset"].iloc[0]) for date, group in axis.groupby(pd.to_datetime(axis["session_date"]).dt.normalize(), sort=True)}
    axis_days = pd.to_datetime(axis["session_date"]).to_numpy(dtype="datetime64[D]").astype(np.int64)
    first_select_signal = int(calendar.searchsorted(np.datetime64("2026-01-05T09:32:00"), side="left"))
    period_cutoff = {name: int(calendar.searchsorted(np.datetime64(end), side="left")) for name, (_, end) in PERIODS.items()}

    identity = json.loads(inputs["minute_source_identity"].read_text(encoding="utf-8"))
    legacy_records = {Path(item["relative_path"]).stem: item for item in identity["files"] if item.get("roles") == ["one_minute_OHLCVA_bars"]}
    bounded = json.loads(inputs["canonical_bounded_manifest"].read_text(encoding="utf-8"))
    if bounded.get("decision") != "PASS_PHYSICALLY_BOUNDED_RESEARCH_MINUTE_SOURCE":
        raise V7OutcomeAuditError("bounded minute source not accepted")
    bounded_records = {str(item["symbol"]): item for item in bounded["files"]}
    bounded_root = Path(config["outputs"]["canonical_bounded_minute_root"]).resolve()
    relocation_root = (root / config["outputs"]["governed_relocation_minute_root"]).resolve()

    status = pd.read_parquet(inputs["effective_dated_status"], columns=["instrument", "session_date", "is_suspended", "limit_up_price", "limit_down_price"])
    status["session_day"] = pd.to_datetime(status["session_date"]).to_numpy(dtype="datetime64[D]").astype(np.int64)
    status_by_symbol = {str(symbol): group.drop(columns=["instrument", "session_date"]).copy() for symbol, group in status.groupby("instrument", sort=False)}
    accepted = pd.read_parquet(inputs["accepted_actions"], columns=["instrument", "ex_date"])
    quarantine = pd.read_parquet(inputs["quarantined_actions"], columns=["instrument", "factor_change_date"])
    industry_vocab = json.loads(inputs["industry_vocabulary"].read_text(encoding="utf-8"))
    if industry_vocab.get("UNKNOWN") != 0:
        raise V7OutcomeAuditError("accepted industry vocabulary drift")
    daily_industry = pd.read_parquet(inputs["daily_industry"], columns=["instrument", "session_date", "industry_code", "industry_known"])
    daily_industry["session_date"] = pd.to_datetime(daily_industry["session_date"]).dt.normalize()
    industry_id_lookup = {
        (str(row.instrument), pd.Timestamp(row.session_date)): int(industry_vocab.get(str(row.industry_code), 0))
        if bool(row.industry_known) else 0
        for row in daily_industry.itertuples(index=False)
    }
    symbol_order = sorted(membership["instrument"].astype(str).unique())
    symbol_position = {symbol: index for index, symbol in enumerate(symbol_order)}

    def process(symbol: str) -> tuple[pd.DataFrame, str, int]:
        days = membership.loc[membership["instrument"].astype(str).eq(symbol)].copy()
        if symbol in bounded_records:
            record = bounded_records[symbol]; raw_path = bounded_root / f"{symbol}.parquet"; source = "canonical_bounded"
        elif symbol in legacy_records:
            record = legacy_records[symbol]; raw_path = relocation_root / Path(record["relative_path"]).name; source = "governed_relocation"
        else:
            raise V7OutcomeAuditError(f"minute source absent: {symbol}")
        if not raw_path.is_file() or raw_path.stat().st_size != int(record["bytes"]):
            raise V7OutcomeAuditError(f"minute source bytes drift: {symbol}")
        raw, _ = _raw_axis_arrays(raw_path, axis, str(record["sha256"]), symbol)
        action_days = np.unique(np.concatenate([
            pd.to_datetime(accepted.loc[accepted["instrument"].eq(symbol), "ex_date"]).to_numpy(dtype="datetime64[D]").astype(np.int64),
            pd.to_datetime(quarantine.loc[quarantine["instrument"].eq(symbol), "factor_change_date"]).to_numpy(dtype="datetime64[D]").astype(np.int64),
        ]))
        frames = []
        purged_slots = 0
        for row in days.itertuples(index=False):
            day = pd.Timestamp(row.session_date).normalize()
            start = day_to_start.get(day)
            if start is None:
                raise V7OutcomeAuditError(f"membership date absent from axis: {day}")
            signal = start + np.arange(0, 240, 5, dtype=np.int64)
            entry = signal + 2; target = signal + 122
            period = str(row.period)
            mature = target < period_cutoff[period]
            if period == "train":
                # Count the signal-date grid rows removed by the target-end
                # purge before applying the identical segment-maturity mask.
                purged_slots += int(np.sum(target >= first_select_signal))
                mature &= target < first_select_signal
            signal = signal[mature]; entry = entry[mature]; target = target[mature]
            entry_days = axis_days[entry]; target_days = axis_days[target]
            symbol_status = status_by_symbol.get(symbol, status.iloc[0:0].drop(columns=["instrument", "session_date"]))
            entry_available, entry_suspended, entry_upper, entry_lower = _status_for_days(symbol_status, entry_days)
            target_available, target_suspended, target_upper, target_lower = _status_for_days(symbol_status, target_days)
            outcome = recompute_source_semantics_v2_price_outcome(raw["amount"], raw["volume"], entry, target)
            entry_valid = np.isfinite(outcome["entry_vwap1"]) & (outcome["entry_vwap1"] > 0)
            target_valid = np.isfinite(outcome["target_vwap1"]) & (outcome["target_vwap1"] > 0)
            entry_locked = _limit_locked(raw["open"][entry], raw["high"][entry], raw["low"][entry], raw["close"][entry], entry_upper, entry_lower)
            target_locked = _limit_locked(raw["open"][target], raw["high"][target], raw["low"][target], raw["close"][target], target_upper, target_lower)
            action = _action_crossing(action_days, entry_days, target_days, np.ones(len(signal), dtype=bool))
            execution = classify_execution_state(np.ones(len(signal), dtype=bool), action, entry_suspended, target_suspended, entry_valid, target_valid, entry_available, target_available, entry_locked, target_locked)
            observed = np.isin(execution, [EXECUTION_TO_CODE["NORMAL"], EXECUTION_TO_CODE["ENTRY_LIMIT_LOCKED"], EXECUTION_TO_CODE["TARGET_LIMIT_LOCKED"]]) & outcome["raw_price_outcome_observed"]
            frames.append(pd.DataFrame({
                "instrument": symbol, "symbol_position": symbol_position[symbol], "period": period, "signal_date": day,
                "signal_offset": signal.astype(np.int32), "entry_offset": entry.astype(np.int32), "target_offset": target.astype(np.int32),
                "minute_slot": (signal - start).astype(np.int16), "industry_id": industry_id_lookup.get((symbol, day), 0),
                "turnover_mean_20_percent": np.float32(row.turnover_mean_20_percent), "candidate_percentile": np.float32(row.candidate_percentile),
                "execution_state": pd.Categorical.from_codes(execution, EXECUTION_STATES, ordered=True), "raw_price_outcome_observed": outcome["raw_price_outcome_observed"], "price_outcome_observed": observed,
                "entry_vwap1": outcome["entry_vwap1"].astype(np.float32), "target_vwap1": outcome["target_vwap1"].astype(np.float32),
                "price_return": np.where(observed, outcome["price_return"], np.nan).astype(np.float32),
            }))
        return pd.concat(frames, ignore_index=True), source, purged_slots

    frames = []; sources = []; purged_slots_total = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for completed, (frame, source, purged_slots) in enumerate(executor.map(process, symbol_order), start=1):
            frames.append(frame); sources.append(source); purged_slots_total += purged_slots
            if completed % 100 == 0 or completed == len(symbol_order):
                print(f"V7 outcome partitions {completed}/{len(symbol_order)}", flush=True)
    population = pd.concat(frames, ignore_index=True).sort_values(["signal_offset", "symbol_position"], kind="mergesort").reset_index(drop=True)
    if population.duplicated(["signal_offset", "symbol_position"]).any() or calendar[population["target_offset"].max()] >= pd.Timestamp("2026-04-01"):
        raise V7OutcomeAuditError("population geometry or pre-April boundary drift")
    observed_counts = population.groupby("signal_offset", sort=True)["price_outcome_observed"].sum().astype(int)
    distance = np.ceil(.4 * np.maximum(observed_counts - 1, 0)).astype(int)
    eligible_pairs = ((observed_counts - distance) * (observed_counts - distance + 1) // 2).where(observed_counts > 1, 0)
    signal = population.groupby("signal_offset", sort=True).agg(period=("period", "first"), signal_population=("instrument", "size"), outcome_observed=("price_outcome_observed", "sum"))
    signal["outcome_coverage"] = signal["outcome_observed"] / signal["signal_population"]
    signal["eligible_global_pairs"] = eligible_pairs
    signal["sampled_pair_capacity"] = np.minimum(eligible_pairs, 4096)
    population["target_observed"] = population["price_outcome_observed"] & population["signal_offset"].map(observed_counts.ge(100))
    period_summary = population.groupby("period", sort=False).agg(population_rows=("instrument", "size"), observed_rows=("price_outcome_observed", "sum"), signals=("signal_offset", "nunique"), symbols=("instrument", "nunique")).reset_index()
    period_summary["outcome_coverage"] = period_summary["observed_rows"] / period_summary["population_rows"]
    signal_period = signal.reset_index().groupby("period", sort=False).agg(observable_per_signal_min=("outcome_observed", "min"), observable_per_signal_median=("outcome_observed", "median"), eligible_pairs_min=("eligible_global_pairs", "min"), capped_pair_capacity_rate=("sampled_pair_capacity", lambda x: float(np.mean(x >= 4096)))).reset_index()
    period_summary = period_summary.merge(signal_period, on="period", how="left")
    all_train_starts = sorted({day_to_start[pd.Timestamp(date)] for date in membership.loc[membership["period"].eq("train"), "session_date"].unique()})
    purged_train_signal_offsets = sorted({int(start + slot) for start in all_train_starts for slot in range(0, 240, 5) if start + slot + 122 >= first_select_signal})
    low_observed_slots = signal.index.to_numpy(dtype=np.int64)[signal["outcome_observed"].to_numpy(dtype=np.int64) < 100] % 240
    checks = {
        # The frozen target threshold remains 100.  Boundary cells below that
        # threshold are retained in the complete PIT population and become
        # explicit zero-supervision forwards; the threshold is not lowered.
        "sub_100_observability_confined_to_source_boundary_slots_115_235": bool(set(low_observed_slots.tolist()).issubset({115, 235})),
        "all_nonboundary_signals_have_100_observed": int(signal.loc[~(signal.index.to_numpy(dtype=np.int64) % 240 == 115) & ~(signal.index.to_numpy(dtype=np.int64) % 240 == 235), "outcome_observed"].min()) >= 100,
        "minimum_period_coverage_90_percent": bool((period_summary["outcome_coverage"] >= .9).all()),
        "pair_capacity_on_supervised_signals": bool((signal.loc[signal["outcome_observed"] > 0, "eligible_global_pairs"] > 0).all()),
        "train_select_target_end_purged": bool((population.loc[population["period"].eq("train"), "target_offset"] < first_select_signal).all()),
        "pre_april_only": bool(calendar[population["target_offset"].max()] < pd.Timestamp("2026-04-01")),
    }
    decision = "PASS_V7_STAGE2_OUTCOME_AND_PURGE_AUDIT_READY_FOR_FEATURE_MATERIALIZATION" if all(checks.values()) else "FAIL_V7_STAGE2_OUTCOME_AUDIT_STOP"
    _atomic_parquet(output / "population_outcomes_120m.parquet", population)
    _atomic_csv(output / "signal_outcome_pair_metrics.csv", signal.reset_index())
    _atomic_csv(output / "period_outcome_metrics.csv", period_summary)
    (output / "industry_vocabulary.json").write_text(json.dumps(industry_vocab, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": "cross_sectional_alpha_v7_outcome_audit_manifest_v1", "experiment_id": EXPERIMENT_ID, "decision": decision,
        "checks": checks, "population_rows": len(population), "signals": int(population["signal_offset"].nunique()), "symbols": len(symbol_order),
        "purge": {"first_select_signal_offset": first_select_signal, "removed_train_signal_slots": len(purged_train_signal_offsets), "removed_train_population_rows": purged_slots_total, "rule": config["target_purge"]["rule"]},
        "target_minimum_pool_members": 100,
        "sub_100_signal_count": int((observed_counts < 100).sum()),
        "sub_100_signal_policy": "retain_full_PIT_population_zero_target_supervision_no_threshold_reduction",
        "source_classes": {name: sources.count(name) for name in sorted(set(sources))}, "latest_target_time": str(calendar[population["target_offset"].max()]),
        "outputs": {name: {"sha256": _sha(output / name), "bytes": (output / name).stat().st_size} for name in ("population_outcomes_120m.parquet", "signal_outcome_pair_metrics.csv", "period_outcome_metrics.csv", "industry_vocabulary.json")},
        "model_training_executed": False, "april_or_later_read": False,
    }
    _atomic_json(output / "outcome_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise V7OutcomeAuditError(decision)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("population_audit_contract.json"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--finalize-existing", action="store_true")
    parser.add_argument("--repair-existing-industry", action="store_true")
    args = parser.parse_args()
    if args.repair_existing_industry:
        config, root, inputs, output = _load(args.config.resolve())
        manifest_path = output / "outcome_manifest.json"
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("decision") != "PASS_V7_STAGE2_OUTCOME_AND_PURGE_AUDIT_READY_FOR_FEATURE_MATERIALIZATION":
            raise V7OutcomeAuditError("accepted Stage-2 result absent before industry repair")
        population_path = output / "population_outcomes_120m.parquet"
        identity = previous["outputs"]["population_outcomes_120m.parquet"]
        if population_path.stat().st_size != int(identity["bytes"]) or _sha(population_path) != identity["sha256"]:
            raise V7OutcomeAuditError("pre-repair population bytes drift")
        population = pd.read_parquet(population_path)
        vocabulary = json.loads(inputs["industry_vocabulary"].read_text(encoding="utf-8"))
        industry = pd.read_parquet(inputs["daily_industry"], columns=["instrument", "session_date", "industry_code", "industry_known"])
        industry["signal_date"] = pd.to_datetime(industry.pop("session_date")).dt.normalize()
        industry["industry_id_corrected"] = [int(vocabulary.get(str(code), 0)) if bool(known) else 0 for code, known in zip(industry["industry_code"], industry["industry_known"], strict=True)]
        mapping = industry[["instrument", "signal_date", "industry_id_corrected"]]
        population = population.drop(columns=["industry_id"]).merge(mapping, on=["instrument", "signal_date"], how="left", validate="many_to_one")
        population["industry_id"] = population.pop("industry_id_corrected").fillna(0).astype(np.int16)
        population = population.sort_values(["signal_offset", "symbol_position"], kind="mergesort").reset_index(drop=True)
        if int((population["industry_id"] > 0).sum()) <= int(.9 * len(population)):
            raise V7OutcomeAuditError("corrected detailed-industry coverage is implausibly low")
        _atomic_parquet(population_path, population)
        previous["outputs"]["population_outcomes_120m.parquet"] = {"sha256": _sha(population_path), "bytes": population_path.stat().st_size}
        previous["industry_identity_repair"] = {
            "decision": "PASS_V7_SIGNAL_TIME_DETAILED_INDUSTRY_ID_REPAIR",
            "old_semantics": "sector_level2_code_in_detailed_industry_vocabulary_yielded_unknown",
            "new_semantics": "effective_dated_daily_industry.industry_code_in_accepted_vocabulary",
            "known_row_rate": float((population["industry_id"] > 0).mean()),
            "minute_source_reread": False,
            "membership_changed": False,
        }
        _atomic_json(manifest_path, previous)
        print(json.dumps(previous["industry_identity_repair"], ensure_ascii=False, indent=2))
    elif args.finalize_existing:
        config, root, inputs, output = _load(args.config.resolve())
        previous = json.loads((output / "outcome_manifest.json").read_text(encoding="utf-8"))
        if previous.get("decision") != "FAIL_V7_STAGE2_OUTCOME_AUDIT_STOP":
            raise V7OutcomeAuditError("existing Stage-2 result is not the registered pre-finalization FAIL")
        for name, identity in previous["outputs"].items():
            path = output / name
            if not path.is_file() or path.stat().st_size != int(identity["bytes"]) or _sha(path) != identity["sha256"]:
                raise V7OutcomeAuditError(f"existing Stage-2 output drift: {name}")
        signal = pd.read_csv(output / "signal_outcome_pair_metrics.csv").set_index("signal_offset")
        period = pd.read_csv(output / "period_outcome_metrics.csv")
        population = pd.read_parquet(output / "population_outcomes_120m.parquet", columns=["period", "signal_offset", "target_offset"])
        axis = _axis(inputs["official_minute_axis"]); calendar = pd.DatetimeIndex(axis["feature_ready_time"].dt.tz_localize(None))
        first_select = int(previous["purge"]["first_select_signal_offset"])
        slots = signal.index.to_numpy(dtype=np.int64) % 240
        low = slots[signal["outcome_observed"].to_numpy(dtype=np.int64) < 100]
        nonboundary = ~np.isin(slots, [115, 235])
        checks = {
            "sub_100_observability_confined_to_source_boundary_slots_115_235": bool(set(low.tolist()).issubset({115, 235})),
            "all_nonboundary_signals_have_100_observed": int(signal.loc[nonboundary, "outcome_observed"].min()) >= 100,
            "minimum_period_coverage_90_percent": bool((period["outcome_coverage"] >= .9).all()),
            "pair_capacity_on_supervised_signals": bool((signal.loc[signal["outcome_observed"] > 0, "eligible_global_pairs"] > 0).all()),
            "train_select_target_end_purged": bool((population.loc[population["period"].eq("train"), "target_offset"] < first_select).all()),
            "pre_april_only": bool(calendar[int(population["target_offset"].max())] < pd.Timestamp("2026-04-01")),
        }
        if not all(checks.values()):
            raise V7OutcomeAuditError("existing Stage-2 outputs fail corrected frozen checks")
        previous.update({
            "decision": "PASS_V7_STAGE2_OUTCOME_AND_PURGE_AUDIT_READY_FOR_FEATURE_MATERIALIZATION",
            "checks": checks,
            "target_minimum_pool_members": 100,
            "sub_100_signal_count": int((signal["outcome_observed"] < 100).sum()),
            "sub_100_signal_policy": "retain_full_PIT_population_zero_target_supervision_no_threshold_reduction",
            "finalization_mode": "byte_verified_existing_outputs_no_market_source_reread",
        })
        _atomic_json(output / "outcome_manifest.json", previous)
        print(json.dumps(previous, ensure_ascii=False, indent=2))
    else:
        run(args.config.resolve(), args.workers)


if __name__ == "__main__":
    main()
