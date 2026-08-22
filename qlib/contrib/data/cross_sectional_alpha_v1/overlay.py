"""Build compact, deterministic cross-sectional facts over an immutable provider.

The overlay stores only values that genuinely require a full PIT cross-section:
pool state, pool-relative Label centers, and the T-1 single-day turnover table.
It never copies the underlying per-instrument minute features.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


class CrossSectionalOverlayError(RuntimeError):
    """Raised when an input identity or cross-sectional invariant drifts."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _to_native_symbol(qlib_symbol: str) -> str:
    if len(qlib_symbol) != 8 or qlib_symbol[:2] not in {"SH", "SZ"}:
        raise CrossSectionalOverlayError(f"invalid Qlib symbol: {qlib_symbol}")
    return f"{qlib_symbol[2:]}.{qlib_symbol[:2]}"


class ImmutableMinuteProvider:
    """Minimal reader for the accepted float32 Qlib bin layout."""

    def __init__(self, root: Path, *, expected_catalog_sha256: str) -> None:
        self.root = root.resolve()
        catalog_path = self.root / "_courage_strict_v1_qlib_catalog.json"
        if not catalog_path.is_file() or sha256_file(catalog_path) != expected_catalog_sha256:
            raise CrossSectionalOverlayError("provider catalog identity drift")
        self.catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        if (
            self.catalog.get("decision") != "PASS_V1_QLIB_MATERIALIZATION_AND_PARITY"
            or self.catalog.get("provider_scope") != ["2025-04-01", "2026-04-01"]
            or self.catalog.get("may_read") is not False
            or self.catalog.get("june_read") is not False
        ):
            raise CrossSectionalOverlayError("provider scope or terminal decision drift")
        self.calendar = pd.DatetimeIndex(
            pd.to_datetime((self.root / "calendars/1min.txt").read_text(encoding="utf-8").splitlines())
        )
        coverage = self.catalog["coverage"]
        if len(self.calendar) != int(coverage["calendar_rows"]):
            raise CrossSectionalOverlayError("calendar row drift")
        lines = (self.root / "instruments/all.txt").read_text(encoding="utf-8").splitlines()
        self.qlib_symbols = tuple(line.split("\t", 1)[0] for line in lines if line)
        self.symbols = tuple(_to_native_symbol(symbol) for symbol in self.qlib_symbols)
        if len(self.symbols) != int(coverage["instruments"]):
            raise CrossSectionalOverlayError("instrument count drift")

    def path(self, position: int, field: str) -> Path:
        return self.root / "features" / self.qlib_symbols[position].lower() / f"{field.lower()}.1min.bin"

    def array(self, position: int, field: str) -> np.memmap:
        path = self.path(position, field)
        expected = (len(self.calendar) + 1) * 4
        if not path.is_file() or path.stat().st_size != expected:
            raise CrossSectionalOverlayError(f"Qlib field drift: {path}")
        return np.memmap(path, dtype="<f4", mode="r", offset=4, shape=(len(self.calendar),))


def masked_cross_sectional_summary(
    values: np.ndarray,
    eligible: np.ndarray,
    *,
    minimum_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return median, positive breadth and count for each timestamp."""
    source = np.asarray(values, dtype=np.float32)
    mask = np.asarray(eligible, dtype=bool)
    if source.ndim != 2 or mask.shape != source.shape or minimum_count < 1:
        raise CrossSectionalOverlayError("cross-sectional matrix geometry drift")
    work = np.where(mask & np.isfinite(source), source, np.nan)
    count = np.isfinite(work).sum(axis=0).astype(np.int32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        median = np.nanmedian(work, axis=0, overwrite_input=True).astype(np.float32)
    positive = np.divide(
        ((source > 0) & mask & np.isfinite(source)).sum(axis=0),
        count,
        out=np.full(source.shape[1], np.nan, dtype=np.float64),
        where=count > 0,
    ).astype(np.float32)
    valid = count >= minimum_count
    median[~valid] = np.nan
    positive[~valid] = np.nan
    return median, positive, count


def masked_cross_sectional_mean_breadth(
    values: np.ndarray,
    eligible: np.ndarray,
    *,
    minimum_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mean, positive breadth and count for each timestamp."""
    source = np.asarray(values, dtype=np.float32)
    mask = np.asarray(eligible, dtype=bool) & np.isfinite(source)
    if source.ndim != 2 or mask.shape != source.shape or minimum_count < 1:
        raise CrossSectionalOverlayError("cross-sectional matrix geometry drift")
    count = mask.sum(axis=0).astype(np.int32)
    mean = np.divide(
        np.where(mask, source, 0.0).sum(axis=0, dtype=np.float64),
        count,
        out=np.full(source.shape[1], np.nan, dtype=np.float64),
        where=count > 0,
    ).astype(np.float32)
    positive = np.divide(
        ((source > 0) & mask).sum(axis=0),
        count,
        out=np.full(source.shape[1], np.nan, dtype=np.float64),
        where=count > 0,
    ).astype(np.float32)
    valid = count >= minimum_count
    mean[~valid] = np.nan
    positive[~valid] = np.nan
    return mean, positive, count


def _atomic_npy(path: Path, value: np.ndarray) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    os.replace(temporary, path)
    return {
        "path": path.name,
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_bytes(canonical_json(value))
    os.replace(temporary, path)


def _verify_existing(output_root: Path, config_sha256: str) -> dict[str, Any] | None:
    manifest_path = output_root / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("config_sha256") != config_sha256:
        raise CrossSectionalOverlayError("existing overlay belongs to another contract")
    for item in manifest.get("files", []):
        path = output_root / item["path"]
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise CrossSectionalOverlayError(f"existing overlay byte drift: {path}")
    if manifest.get("decision") != "PASS_CROSS_SECTIONAL_OVERLAY_V1":
        raise CrossSectionalOverlayError("existing overlay is not accepted")
    return manifest


def _load_config(config_path: Path) -> tuple[dict[str, Any], Path]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        config.get("schema_version") != "cross_sectional_alpha_v1_config_v1"
        or config.get("experiment_id") != "cross_sectional_alpha_v1"
        or config["time_protocol"].get("april_or_later_read") is not False
    ):
        raise CrossSectionalOverlayError("cross-sectional contract drift")
    root = Path(config["roots"]["project_root"]).resolve()
    if config_path.resolve() != root / "examples/cross_sectional_alpha_v1/config.json":
        raise CrossSectionalOverlayError("config path drift")
    return config, root


def _pool_matrix(
    provider: ImmutableMinuteProvider,
    *,
    value_field: str,
    valid_fields: Iterable[str],
) -> tuple[np.ndarray, np.ndarray]:
    rows, columns = len(provider.symbols), len(provider.calendar)
    values = np.full((rows, columns), np.nan, dtype=np.float32)
    eligible = np.zeros((rows, columns), dtype=bool)
    for position in range(rows):
        value = provider.array(position, value_field)
        active = (
            (provider.array(position, "pit_member") > 0.5)
            & (provider.array(position, "signal_legal") > 0.5)
            & np.isfinite(value)
        )
        for field in valid_fields:
            raw = provider.array(position, field)
            active &= raw > 0.5
        values[position] = value
        eligible[position] = active
    return values, eligible


def _t1_turnover(
    provider: ImmutableMinuteProvider,
    daily_path: Path,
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
    frame = frame.loc[valid, ["instrument", "session_date", "turnover_rate_f_percent"]].copy()
    frame["session_date"] = pd.to_datetime(frame["session_date"]).dt.normalize()
    if frame.duplicated(["instrument", "session_date"]).any():
        raise CrossSectionalOverlayError("daily turnover identity is duplicated")
    sessions = pd.DatetimeIndex(provider.calendar.normalize().unique())
    pivot = frame.pivot(index="instrument", columns="session_date", values="turnover_rate_f_percent")
    current = pivot.reindex(index=provider.symbols, columns=sessions).to_numpy(dtype=np.float32)
    lagged = np.full_like(current, np.nan)
    lagged[:, 1:] = current[:, :-1]
    available = np.isfinite(lagged) & (lagged >= 0)
    session_lookup = pd.Series(np.arange(len(sessions), dtype=np.int16), index=sessions)
    ordinals = session_lookup.reindex(provider.calendar.normalize()).to_numpy(dtype=np.int16)
    if (ordinals < 0).any() or len(ordinals) != len(provider.calendar):
        raise CrossSectionalOverlayError("calendar/session ordinal drift")
    return lagged, available, ordinals


def build_overlay(config_path: Path) -> Path:
    config, root = _load_config(config_path.resolve())
    config_sha = sha256_file(config_path.resolve())
    output_root = (root / config["roots"]["overlay_root"]).resolve()
    existing = _verify_existing(output_root, config_sha)
    if existing is not None:
        return output_root / "manifest.json"
    if output_root.exists() and any(output_root.iterdir()):
        raise CrossSectionalOverlayError("non-empty unaccepted overlay root")
    provider = ImmutableMinuteProvider(
        root / config["roots"]["provider_root"],
        expected_catalog_sha256=config["identity"]["provider_catalog_sha256"],
    )
    daily_path = root / config["roots"]["normalized_daily"]
    if sha256_file(daily_path) != config["identity"]["normalized_daily_sha256"]:
        raise CrossSectionalOverlayError("normalized daily identity drift")
    minimum_count = int(config["target"]["minimum_pool_members"])
    files: list[dict[str, Any]] = []

    values, eligible = _pool_matrix(
        provider,
        value_field="stock_ret_1",
        valid_fields=("stock_ret_1__available",),
    )
    for position in range(len(provider.symbols)):
        eligible[position] &= provider.array(position, "stock_ret_1__data_missing") <= 0.5
    pool_ret, pool_breadth, pool_count = masked_cross_sectional_mean_breadth(
        values, eligible, minimum_count=minimum_count
    )
    files.extend(
        (
            _atomic_npy(output_root / "pool_ret_1_mean.npy", pool_ret),
            _atomic_npy(output_root / "pool_positive_breadth_1.npy", pool_breadth),
            _atomic_npy(output_root / "pool_state_count.npy", pool_count),
        )
    )
    del values, eligible

    label_coverage: dict[str, Any] = {}
    for horizon in config["target"]["conditional_formal_horizons"]:
        values, eligible = _pool_matrix(
            provider,
            value_field=f"label_return_{horizon}",
            valid_fields=(f"label_valid_{horizon}",),
        )
        median, _, count = masked_cross_sectional_summary(values, eligible, minimum_count=minimum_count)
        files.extend(
            (
                _atomic_npy(output_root / f"label_pool_median_{horizon}.npy", median),
                _atomic_npy(output_root / f"label_pool_count_{horizon}.npy", count),
            )
        )
        label_coverage[str(horizon)] = {
            "valid_calendar_rows": int(np.isfinite(median).sum()),
            "minimum_count": int(count[count > 0].min()) if (count > 0).any() else 0,
            "median_count": float(np.median(count[count > 0])) if (count > 0).any() else 0.0,
            "maximum_count": int(count.max(initial=0)),
        }
        del values, eligible

    turnover, turnover_available, session_ordinal = _t1_turnover(provider, daily_path)
    files.extend(
        (
            _atomic_npy(output_root / "turnover_t1_by_session.npy", turnover),
            _atomic_npy(output_root / "turnover_t1_available_by_session.npy", turnover_available),
            _atomic_npy(output_root / "calendar_session_ordinal.npy", session_ordinal),
        )
    )
    file_set = hashlib.sha256(canonical_json(sorted(files, key=lambda item: item["path"]))).hexdigest()
    manifest = {
        "schema_version": "cross_sectional_alpha_v1_overlay_manifest_v1",
        "experiment_id": "cross_sectional_alpha_v1",
        "decision": "PASS_CROSS_SECTIONAL_OVERLAY_V1",
        "config_path": str(config_path.resolve().relative_to(root)),
        "config_sha256": config_sha,
        "provider_root": config["roots"]["provider_root"],
        "provider_catalog_sha256": config["identity"]["provider_catalog_sha256"],
        "provider_scope": ["2025-04-01", "2026-04-01"],
        "calendar_rows": len(provider.calendar),
        "instruments": len(provider.symbols),
        "minimum_pool_members": minimum_count,
        "pool_state_valid_rows": int(np.isfinite(pool_ret).sum()),
        "label_coverage": label_coverage,
        "turnover_t1": {
            "sessions": int(turnover.shape[1]),
            "available_fraction": float(turnover_available.mean()),
            "strict_T_minus_1": True,
        },
        "files": sorted(files, key=lambda item: item["path"]),
        "file_set_sha256": file_set,
        "base_provider_copied_or_modified": False,
        "april_or_later_read": False,
        "strategy_backtest_trading_remote_push_executed": False,
    }
    _atomic_json(output_root / "manifest.json", manifest)
    return output_root / "manifest.json"


__all__ = [
    "CrossSectionalOverlayError",
    "ImmutableMinuteProvider",
    "build_overlay",
    "canonical_json",
    "masked_cross_sectional_summary",
    "masked_cross_sectional_mean_breadth",
    "sha256_file",
]
