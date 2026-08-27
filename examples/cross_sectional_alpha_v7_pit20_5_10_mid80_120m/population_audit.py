"""Frozen stage-1 PIT population audit for cross-sectional Alpha V7.

This module uses only signal-time T-1 daily facts.  It deliberately does not
read minute outcomes or train a model.  Future outcome coverage and target
purge are separate, downstream gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


EXPERIMENT_ID = "cross_sectional_alpha_v7_pit20_5_10_mid80_120m"
SCHEMA = "cross_sectional_alpha_v7_population_audit_contract_v1"


class V7PopulationAuditError(RuntimeError):
    pass


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex}"
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex}"
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex}"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), temporary, compression="zstd")
    os.replace(temporary, path)


def _project_root(config_path: Path) -> Path:
    root = config_path.resolve().parents[2]
    if (root / "pyproject.toml").is_file() is False:
        raise V7PopulationAuditError("project root discovery failed")
    return root


def _load(config_path: Path) -> tuple[dict, Path, dict[str, Path]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema_version") != SCHEMA or config.get("experiment_id") != EXPERIMENT_ID:
        raise V7PopulationAuditError("contract identity drift")
    if config["scope"].get("end_exclusive") != "2026-04-01" or config["scope"].get("april_or_later_read") is not False:
        raise V7PopulationAuditError("pre-April boundary drift")
    forbidden = ("feature_materialization", "model_training", "checkpoint_selection", "april_or_later_read", "strategy", "backtest", "trading", "remote_push")
    if config["authority"].get("population_audit") is not True or any(config["authority"].get(key) is not False for key in forbidden):
        raise V7PopulationAuditError("audit authority drift")
    root = _project_root(config_path)
    inputs = {name: (root / relative).resolve() for name, relative in config["inputs"].items()}
    if any(not path.is_file() for path in inputs.values()):
        raise V7PopulationAuditError("required governed input missing")
    return config, root, inputs


def _period(dates: pd.Series, periods: dict[str, list[str]]) -> pd.Series:
    result = pd.Series("", index=dates.index, dtype="object")
    for name, (start, end) in periods.items():
        result.loc[(dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(end))] = name
    if result.eq("").any():
        raise V7PopulationAuditError("membership date outside registered periods")
    return result


def build_membership(config: dict, inputs: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    start = pd.Timestamp(config["scope"]["start_inclusive"])
    end = pd.Timestamp(config["scope"]["end_exclusive"])
    fields = [
        "instrument", "session_date", "turnover_rate_f_percent", "turnover_rate_f_unit_valid",
        "strict_t_minus_1_source_use_authorized", "same_session_intraday_use_authorized", "total_mv_10k_cny", "total_mv_unit_valid",
    ]
    daily = pd.read_parquet(inputs["normalized_daily"], columns=fields)
    daily["session_date"] = pd.to_datetime(daily["session_date"]).dt.normalize()
    exchange_days = np.array(sorted(daily["session_date"].unique()), dtype="datetime64[ns]")
    scope = pd.read_parquet(inputs["mainboard_scope"], columns=["instrument", "scope_start", "scope_end_exclusive", "SSE_STAR_included", "SZSE_ChiNext_included", "BSE_included"])
    if scope[["SSE_STAR_included", "SZSE_ChiNext_included", "BSE_included"]].any(axis=None):
        raise V7PopulationAuditError("non-mainboard security entered scope")
    daily = daily.merge(scope[["instrument", "scope_start", "scope_end_exclusive"]], on="instrument", how="inner", validate="many_to_one")
    active = (daily["session_date"] >= pd.to_datetime(daily["scope_start"])) & (pd.to_datetime(daily["scope_end_exclusive"]).isna() | (daily["session_date"] < pd.to_datetime(daily["scope_end_exclusive"])))
    daily = daily.loc[active].copy()
    daily["valid_turnover"] = (
        daily["turnover_rate_f_unit_valid"].eq(True)
        & daily["strict_t_minus_1_source_use_authorized"].eq(True)
        & daily["same_session_intraday_use_authorized"].eq(False)
        & np.isfinite(pd.to_numeric(daily["turnover_rate_f_percent"], errors="coerce"))
    )
    daily = daily.sort_values(["instrument", "session_date"], kind="mergesort")
    by_key = daily.set_index(["instrument", "session_date"], verify_integrity=True)
    records: list[pd.DataFrame] = []
    audit_days = exchange_days[(exchange_days >= np.datetime64(start)) & (exchange_days < np.datetime64(end))]
    for completed, day64 in enumerate(audit_days, start=1):
        location = int(np.searchsorted(exchange_days, day64))
        if location < 20:
            raise V7PopulationAuditError("insufficient exchange-day history")
        history_days = pd.DatetimeIndex(exchange_days[location - 20 : location])
        window = daily.loc[daily["session_date"].isin(history_days), ["instrument", "session_date", "turnover_rate_f_percent", "valid_turnover"]]
        stats = window.groupby("instrument", sort=True).agg(observations=("session_date", "size"), valid_observations=("valid_turnover", "sum"), turnover_mean_20_percent=("turnover_rate_f_percent", "mean"))
        stats = stats.loc[(stats["observations"] == 20) & (stats["valid_observations"] == 20)].copy()
        current = daily.loc[daily["session_date"].eq(pd.Timestamp(day64)), ["instrument", "total_mv_10k_cny", "total_mv_unit_valid"]].drop_duplicates("instrument").set_index("instrument")
        stats = stats.join(current, how="inner")
        candidates = stats.loc[stats["turnover_mean_20_percent"].between(5.0, 10.0, inclusive="both")].copy()
        n = len(candidates)
        if n < 2:
            raise V7PopulationAuditError(f"candidate population too small on {pd.Timestamp(day64).date()}")
        rank = candidates["turnover_mean_20_percent"].rank(method="average")
        candidates["candidate_percentile"] = (rank - 1.0) / (n - 1.0)
        candidates["candidate_count"] = n
        selected = candidates.loc[candidates["candidate_percentile"].between(0.1, 0.9, inclusive="both")].copy()
        selected["session_date"] = pd.Timestamp(day64)
        records.append(selected.reset_index())
        if completed % 40 == 0 or completed == len(audit_days):
            print(f"V7 PIT membership {completed}/{len(audit_days)}", flush=True)
    membership = pd.concat(records, ignore_index=True)
    membership["period"] = _period(membership["session_date"], config["scope"]["periods"])
    industry = pd.read_parquet(inputs["daily_industry"], columns=["instrument", "session_date", "sector_level2_code", "industry_known"])
    industry["session_date"] = pd.to_datetime(industry["session_date"]).dt.normalize()
    membership = membership.merge(industry, on=["instrument", "session_date"], how="left", validate="one_to_one")

    v5 = pd.read_parquet(inputs["v5_population"], columns=["instrument", "signal_date"])
    v5["session_date"] = pd.to_datetime(v5.pop("signal_date")).dt.normalize()
    v5_daily = v5.drop_duplicates(["instrument", "session_date"])
    v5_sets = {date: set(group["instrument"].astype(str)) for date, group in v5_daily.groupby("session_date")}
    previous: set[str] | None = None
    rows = []
    for date, group in membership.groupby("session_date", sort=True):
        final = set(group["instrument"].astype(str))
        old = v5_sets.get(pd.Timestamp(date), set())
        counts = len(group)
        industry_counts = group["sector_level2_code"].fillna("UNKNOWN").value_counts()
        weights = industry_counts / industry_counts.sum()
        cap = pd.to_numeric(group["total_mv_10k_cny"], errors="coerce").where(group["total_mv_unit_valid"].eq(True))
        rows.append({
            "session_date": date, "period": group["period"].iloc[0], "candidate_count": int(group["candidate_count"].iloc[0]),
            "final_count": counts, "final_candidate_ratio": counts / int(group["candidate_count"].iloc[0]),
            "turnover_p10": group["turnover_mean_20_percent"].quantile(.1), "turnover_p50": group["turnover_mean_20_percent"].quantile(.5), "turnover_p90": group["turnover_mean_20_percent"].quantile(.9),
            "v5_overlap": len(final & old), "v5_jaccard": len(final & old) / len(final | old) if final | old else np.nan,
            "day_to_day_retention": len(final & previous) / len(previous) if previous else np.nan,
            "industry_hhi": float(np.square(weights).sum()), "unknown_industry_rate": float(group["sector_level2_code"].isna().mean()),
            "market_cap_log_p10": float(np.log(cap).quantile(.1)), "market_cap_log_p50": float(np.log(cap).quantile(.5)), "market_cap_log_p90": float(np.log(cap).quantile(.9)),
        })
        previous = final
    return membership, pd.DataFrame(rows)


def run(config_path: Path) -> dict:
    config, root, inputs = _load(config_path)
    output = (root / config["outputs"]["root"]).resolve()
    membership, daily = build_membership(config, inputs)
    gates = config["gates"]
    checks = {
        "candidate_minimum": int(daily["candidate_count"].min()) >= int(gates["minimum_candidate_count"]),
        "final_minimum": int(daily["final_count"].min()) >= int(gates["minimum_final_count"]),
        "mid80_ratio": bool(daily["final_candidate_ratio"].between(float(gates["minimum_mid80_ratio"]), float(gates["maximum_mid80_ratio"]), inclusive="both").all()),
        "industry_hhi": float(daily["industry_hhi"].max()) <= float(gates["maximum_industry_hhi"]),
        "retention": float(daily["day_to_day_retention"].dropna().min()) >= float(gates["minimum_daily_retention"]),
        "exact_20_of_20": bool((membership["observations"] == 20).all() and (membership["valid_observations"] == 20).all()),
        "band_and_mid80": bool(membership["turnover_mean_20_percent"].between(5, 10, inclusive="both").all() and membership["candidate_percentile"].between(.1, .9, inclusive="both").all()),
    }
    decision = "PASS_V7_STAGE1_PIT_POPULATION_AUDIT_READY_FOR_OUTCOME_AUDIT" if all(checks.values()) else "FAIL_V7_STAGE1_PIT_POPULATION_AUDIT_STOP"
    output.mkdir(parents=True, exist_ok=True)
    _atomic_parquet(output / "membership_daily.parquet", membership)
    _atomic_csv(output / "daily_population_metrics.csv", daily)
    period = daily.groupby("period", sort=False).agg(days=("session_date", "size"), candidate_mean=("candidate_count", "mean"), final_mean=("final_count", "mean"), final_min=("final_count", "min"), final_max=("final_count", "max"), mid80_ratio_mean=("final_candidate_ratio", "mean"), v5_jaccard_mean=("v5_jaccard", "mean"), retention_mean=("day_to_day_retention", "mean"), industry_hhi_max=("industry_hhi", "max"), unknown_industry_rate_mean=("unknown_industry_rate", "mean")).reset_index()
    _atomic_csv(output / "period_population_metrics.csv", period)
    def display_path(path: Path) -> str:
        try:
            return str(path.relative_to(root))
        except ValueError:
            return str(path)

    manifest = {
        "schema_version": "cross_sectional_alpha_v7_population_audit_manifest_v1", "experiment_id": EXPERIMENT_ID,
        "decision": decision, "checks": checks, "rows": len(membership), "days": len(daily), "unique_symbols": int(membership["instrument"].nunique()),
        "contract_sha256": _sha(config_path), "inputs": {name: {"path": display_path(path), "sha256": _sha(path)} for name, path in inputs.items()},
        "outputs": {name: {"sha256": _sha(output / name), "bytes": (output / name).stat().st_size} for name in ("membership_daily.parquet", "daily_population_metrics.csv", "period_population_metrics.csv")},
        "model_training_executed": False, "april_or_later_read": False,
    }
    _atomic_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise V7PopulationAuditError(decision)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("population_audit_contract.json"))
    args = parser.parse_args()
    run(args.config.resolve())


if __name__ == "__main__":
    main()
