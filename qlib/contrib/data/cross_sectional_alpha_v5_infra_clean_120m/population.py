"""Adapter from the no-training outcome audit to the V5 sample population."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

import numpy as np
import pandas as pd

from .provider import SourceSemanticsV2MinuteProvider


class PopulationContractError(RuntimeError):
    """Raised when signal-time population and future-outcome state are mixed."""


OBSERVED_PRICE_STATES = frozenset(
    ("NORMAL", "VALID", "ENTRY_LIMIT_LOCKED", "TARGET_LIMIT_LOCKED")
)
EXCLUDED_PRICE_STATES = frozenset(
    (
        "CORPORATE_ACTION_CROSSING",
        "ENTRY_MISSING_OR_INVALID",
        "TARGET_MISSING_OR_INVALID",
        "ENTRY_SUSPENDED",
        "TARGET_SUSPENDED",
        "SEGMENT_CUTOFF",
    )
)
PERIODS = {
    "train": ("2025-07-01", "2026-01-05"),
    "january": ("2026-01-05", "2026-02-02"),
    "february": ("2026-02-02", "2026-03-02"),
    "march": ("2026-03-02", "2026-04-01"),
}


def _first_present(frame: pd.DataFrame, *names: str) -> pd.Series | None:
    for name in names:
        if name in frame.columns:
            return frame[name]
    return None


def _require(frame: pd.DataFrame, *names: str) -> pd.Series:
    value = _first_present(frame, *names)
    if value is None:
        raise PopulationContractError(f"audit population missing one of {names}")
    return value


def _period_for_offsets(
    offsets: np.ndarray,
    provider: SourceSemanticsV2MinuteProvider,
    periods: Mapping[str, tuple[str, str]],
) -> np.ndarray:
    result = np.full(len(offsets), "", dtype=object)
    times = provider.calendar[np.asarray(offsets, dtype=np.int64)]
    for name, (start, end) in periods.items():
        selected = (times >= pd.Timestamp(start)) & (times < pd.Timestamp(end))
        result[selected] = str(name)
    if np.any(result == ""):
        raise PopulationContractError(
            "signal outside the pre-registered pre-April periods"
        )
    return result.astype(str)


def reference_sha256(symbol_positions: np.ndarray, signal_offsets: np.ndarray) -> str:
    return hashlib.sha256(
        np.asarray(symbol_positions, dtype=np.int32).tobytes(order="C")
        + np.asarray(signal_offsets, dtype=np.int32).tobytes(order="C")
    ).hexdigest()


def normalize_audit_population(
    frame: pd.DataFrame,
    *,
    provider: SourceSemanticsV2MinuteProvider,
    periods: Mapping[str, tuple[str, str]] = PERIODS,
    require_canonical_vwap_offsets: bool = True,
) -> pd.DataFrame:
    """Return one canonical row per signal-time PIT member.

    Future execution/outcome state is retained as metadata and an explicit
    loss mask.  It is never used to decide whether a mature signal population
    member is present.  Segment maturity is applied to the whole signal cell.
    """

    if frame.empty:
        raise PopulationContractError("audit population is empty")
    native = _require(frame, "instrument", "symbol").astype(str)
    unknown = sorted(set(native) - set(provider.symbol_to_position))
    if unknown:
        raise PopulationContractError(
            f"audit symbols absent from provider: {unknown[:3]}"
        )
    mapped_positions = native.map(provider.symbol_to_position).to_numpy(dtype=np.int32)
    supplied_position = _first_present(frame, "symbol_position")
    if supplied_position is not None:
        supplied = pd.to_numeric(supplied_position, errors="coerce").to_numpy(
            dtype=np.float64
        )
        if not np.isfinite(supplied).all() or not np.array_equal(
            supplied.astype(np.int32), mapped_positions
        ):
            raise PopulationContractError("audit symbol_position/provider order drift")

    signal_source = _first_present(frame, "signal_offset", "calendar_index")
    entry_source = _first_present(frame, "entry_offset", "entry_global_minute_offset")
    target_source = _first_present(
        frame, "target_offset", "target_global_minute_offset_vwap1_120m"
    )
    if entry_source is None or target_source is None:
        raise PopulationContractError("audit population lacks entry/target offsets")
    entry = pd.to_numeric(entry_source, errors="coerce").to_numpy(dtype=np.float64)
    target = pd.to_numeric(target_source, errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(entry).all() or not np.isfinite(target).all():
        raise PopulationContractError(
            "entry/target offsets must be materialized integers"
        )
    entry = entry.astype(np.int32)
    target = target.astype(np.int32)
    if signal_source is None:
        signal = entry - 2
    else:
        signal = pd.to_numeric(signal_source, errors="coerce").to_numpy(
            dtype=np.float64
        )
        if not np.isfinite(signal).all():
            raise PopulationContractError("signal offsets contain non-finite values")
        signal = signal.astype(np.int32)
    if require_canonical_vwap_offsets and (
        np.any(entry != signal + 2) or np.any(target != signal + 122)
    ):
        raise PopulationContractError(
            "120m VWAP1 offsets must be signal+2 entry and signal+122 target"
        )
    if (
        np.any(signal < 0)
        or np.any(signal >= len(provider.calendar))
        or np.any(entry < 0)
        or np.any(entry >= len(provider.calendar))
        or np.any(target < 0)
        or np.any(target >= len(provider.calendar))
    ):
        raise PopulationContractError("audit offsets escaped provider calendar")

    period = _period_for_offsets(signal, provider, periods)
    supplied_period = _first_present(frame, "period")
    if supplied_period is not None:
        supplied = supplied_period.astype(str).str.lower().to_numpy()
        if not np.array_equal(supplied, period):
            raise PopulationContractError("audit period assignment drift")
    cutoff = np.empty(len(frame), dtype=np.int32)
    for name, (_, end) in periods.items():
        cutoff[period == name] = int(
            provider.calendar.searchsorted(np.datetime64(end), side="left")
        )
    row_mature = target < cutoff
    supplied_mature = _first_present(frame, "period_mature")
    if supplied_mature is not None and not np.array_equal(
        supplied_mature.fillna(False).astype(bool).to_numpy(), row_mature
    ):
        raise PopulationContractError(
            "audit period_mature disagrees with segment cutoff"
        )

    # Target offset is signal-defined, so maturity must be all-or-none within
    # a signal.  Applying it at row level would recreate future stock filtering.
    maturity = (
        pd.DataFrame({"signal": signal, "mature": row_mature})
        .groupby("signal", sort=False)["mature"]
        .agg(["min", "max"])
    )
    if (maturity["min"] != maturity["max"]).any():
        raise PopulationContractError("segment maturity differs inside one signal cell")

    state_source = _first_present(frame, "execution_state", "status_detail", "status")
    if state_source is None:
        raise PopulationContractError("audit population lacks execution state")
    execution_state = state_source.astype(str).str.upper().to_numpy()
    price_return = pd.to_numeric(
        _require(frame, "price_return"), errors="coerce"
    ).to_numpy(dtype=np.float64)
    explicit_observed = _first_present(frame, "price_outcome_observed")
    if explicit_observed is None:
        price_observed = np.isfinite(price_return)
    else:
        price_observed = explicit_observed.fillna(False).astype(bool).to_numpy()
        if np.any(price_observed != np.isfinite(price_return)):
            raise PopulationContractError("price outcome mask/value mismatch")
    eligible_state = np.isin(execution_state, tuple(OBSERVED_PRICE_STATES))
    observed_for_target = row_mature & price_observed & eligible_state
    if np.any(
        observed_for_target & np.isin(execution_state, tuple(EXCLUDED_PRICE_STATES))
    ):
        raise PopulationContractError("excluded execution state entered price target")

    industry_source = _first_present(frame, "industry_id")
    if industry_source is None:
        industry = np.empty(len(frame), dtype=np.int16)
        for position in np.unique(mapped_positions):
            selected = mapped_positions == position
            industry[selected] = np.asarray(
                provider.array(int(position), "industry_id")[signal[selected]],
                dtype=np.int16,
            )
    else:
        industry = (
            pd.to_numeric(industry_source, errors="coerce")
            .fillna(0)
            .to_numpy(dtype=np.int16)
        )
    turnover_source = _first_present(
        frame, "turnover_mean_60_percent", "turnover", "turnover_t1"
    )
    turnover = (
        pd.to_numeric(turnover_source, errors="coerce").to_numpy(dtype=np.float32)
        if turnover_source is not None
        else np.full(len(frame), np.nan, dtype=np.float32)
    )
    minute_source = _first_present(frame, "minute_slot")
    minute_slot = (
        pd.to_numeric(minute_source, errors="coerce").to_numpy(dtype=np.int16)
        if minute_source is not None
        else np.full(len(frame), -1, dtype=np.int16)
    )

    result = pd.DataFrame(
        {
            "instrument": pd.Categorical(native),
            "symbol_position": mapped_positions,
            "signal_offset": signal,
            "entry_offset": entry,
            "target_offset": target,
            "period": pd.Categorical(period, categories=tuple(periods), ordered=True),
            "signal_population_member": np.ones(len(frame), dtype=bool),
            "period_mature": row_mature,
            "price_return": price_return.astype(np.float32),
            "price_outcome_observed": price_observed,
            "target_observed": observed_for_target,
            "execution_state": pd.Categorical(execution_state),
            "industry_id": industry,
            "turnover_mean_60_percent": turnover,
            "minute_slot": minute_slot,
        }
    )
    # Preserve independent audit flags without requiring a fixed producer
    # version.  These remain diagnostics, never reference filters.
    for column in frame.columns:
        if (
            column.endswith("_flag")
            or column
            in {
                "entry_locked",
                "target_locked",
                "entry_suspended",
                "target_suspended",
                "action_crossing",
            }
        ) and column not in result:
            result[column] = frame[column].to_numpy()
    for column in (
        "raw_price_outcome_observed",
        "entry_vwap1",
        "target_vwap1",
        "raw_price_return",
        "original_label_valid",
        "original_label_return",
        "original_label_status",
    ):
        if column in frame and column not in result:
            result[column] = frame[column].to_numpy()

    if result.duplicated(["symbol_position", "signal_offset"]).any():
        raise PopulationContractError("duplicate symbol/signal population rows")
    result = result.sort_values(
        ["signal_offset", "symbol_position"], kind="mergesort"
    ).reset_index(drop=True)
    # Drop whole immature cells after all invariants have been checked.
    result = result.loc[result["period_mature"]].reset_index(drop=True)
    if result.empty:
        raise PopulationContractError("no segment-mature V5 signals remain")
    counts = result.groupby("signal_offset", sort=False).size()
    if (counts <= 0).any():
        raise PopulationContractError("empty signal cell after maturity purge")
    return result


__all__ = [
    "EXCLUDED_PRICE_STATES",
    "OBSERVED_PRICE_STATES",
    "PERIODS",
    "PopulationContractError",
    "normalize_audit_population",
    "reference_sha256",
]
