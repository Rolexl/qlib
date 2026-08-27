"""Map-style full-population V5 sequence dataset and fresh Train scalers."""

from __future__ import annotations

import collections
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .materialization import (
    CONFIG_SCHEMA,
    DECISION,
    EXPERIMENT_ID,
    V5_REQUIRED_PROVIDER_FIELDS,
)
from .population import reference_sha256
from .provider import (
    SourceSemanticsV2MinuteProvider,
    canonical_json,
    sha256_file,
)

DYNAMIC_FEATURES = (
    "stock_ret_1",
    "stock_ret_5",
    "stock_vwap_bias_20",
    "stock_high_low_range_20",
    "stock_realized_vol_20",
    "stock_volume_ratio_20",
    "stock_amount_ratio_20",
    "pool_ret_1_mean",
    "pool_positive_breadth_1",
    "sector_ret_5_median",
    "sector_positive_breadth_1",
    "sector_amount_ratio_20_median",
)
POOL_DYNAMIC_FEATURES = frozenset(("pool_ret_1_mean", "pool_positive_breadth_1"))
SLOW_FEATURES = (
    "daily_ret_5",
    "daily_ma20_bias",
    "daily_vol_20",
    "turnover_t1",
    "market_cap_log",
)
LOOKBACK = 480
HORIZON = 120
EXECUTION_STATE_TO_CODE = {
    "NORMAL": 0,
    "VALID": 0,
    "ENTRY_LIMIT_LOCKED": 1,
    "TARGET_LIMIT_LOCKED": 2,
    "ENTRY_MISSING_OR_INVALID": 3,
    "TARGET_MISSING_OR_INVALID": 4,
    "ENTRY_SUSPENDED": 5,
    "TARGET_SUSPENDED": 6,
    "CORPORATE_ACTION_CROSSING": 7,
    "SEGMENT_CUTOFF": 8,
}


class V5DatasetError(RuntimeError):
    """Raised when V5 data, reference, target or scaler identity drifts."""


def _resolve_materialization_config(
    config_path: Path,
) -> tuple[dict[str, Any], Path, Path]:
    supplied = Path(config_path).resolve()
    value = json.loads(supplied.read_text(encoding="utf-8"))
    if value.get("schema_version") == CONFIG_SCHEMA:
        materialization_path = supplied
        materialization = value
    else:
        if (
            value.get("experiment_id") != EXPERIMENT_ID
            or value.get("time_protocol", {}).get("april_or_later_read") is not False
        ):
            raise V5DatasetError("V5 formal config identity drift")
        identity = value.get("immutable_data_inputs", {}).get("materialization_config")
        if not isinstance(identity, dict) or {"path", "sha256"} - set(identity):
            raise V5DatasetError("formal config does not pin V5 materialization config")
        root = Path(value["roots"]["project_root"]).resolve()
        materialization_path = (root / identity["path"]).resolve()
        if (
            not materialization_path.is_file()
            or sha256_file(materialization_path) != identity["sha256"]
        ):
            raise V5DatasetError("materialization config byte drift")
        materialization = json.loads(materialization_path.read_text(encoding="utf-8"))
    if (
        materialization.get("schema_version") != CONFIG_SCHEMA
        or materialization.get("experiment_id") != EXPERIMENT_ID
        or materialization.get("scope", {}).get("april_or_later_read") is not False
        or tuple(materialization.get("features", {}).get("dynamic_order", ()))
        != DYNAMIC_FEATURES
        or tuple(materialization.get("features", {}).get("slow_numeric_order", ()))
        != SLOW_FEATURES
        or int(materialization.get("features", {}).get("lookback", -1)) != LOOKBACK
    ):
        raise V5DatasetError("V5 materialization feature contract drift")
    root = Path(materialization["roots"]["project_root"]).resolve()
    return materialization, root, materialization_path


class V5MaterializedOverlay:
    def __init__(self, root: Path, *, materialization_config_sha256: str) -> None:
        self.root = Path(root).resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise V5DatasetError("V5 materialization manifest absent")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            self.manifest.get("decision") != DECISION
            or self.manifest.get("config_sha256") != materialization_config_sha256
            or self.manifest.get("april_or_later_read") is not False
            or self.manifest.get("scalers_reused") is not False
            or self.manifest.get("source_semantics_v2_used_bins_verification", {}).get(
                "actual_file_hashes_verified"
            )
            is not True
            or tuple(
                self.manifest.get("source_semantics_v2_used_bins_verification", {}).get(
                    "fields", ()
                )
            )
            != V5_REQUIRED_PROVIDER_FIELDS
            or self.manifest.get("code_sha256", {}).get("dataset_loader")
            != sha256_file(Path(__file__).resolve())
        ):
            raise V5DatasetError("V5 materialization manifest drift")
        files = {item["path"]: item for item in self.manifest.get("files", [])}
        required = {
            "references_120m.parquet",
            "pool_ret_1_mean.npy",
            "pool_positive_breadth_1.npy",
            "pool_state_count.npy",
            "turnover_t1_by_session.npy",
            "turnover_t1_available_by_session.npy",
            "calendar_session_ordinal.npy",
        }
        if required - set(files):
            raise V5DatasetError("V5 materialization file set incomplete")
        for name, item in files.items():
            path = self.root / name
            if not path.is_file() or sha256_file(path) != item["sha256"]:
                raise V5DatasetError(f"V5 materialized byte drift: {path}")
        self.references_path = self.root / "references_120m.parquet"
        self.pool_ret_1_mean = np.load(self.root / "pool_ret_1_mean.npy", mmap_mode="r")
        self.pool_positive_breadth_1 = np.load(
            self.root / "pool_positive_breadth_1.npy", mmap_mode="r"
        )
        self.pool_state_count = np.load(
            self.root / "pool_state_count.npy", mmap_mode="r"
        )
        self.turnover_t1 = np.load(
            self.root / "turnover_t1_by_session.npy", mmap_mode="r"
        )
        self.turnover_t1_available = np.load(
            self.root / "turnover_t1_available_by_session.npy", mmap_mode="r"
        )
        self.session_ordinal = np.load(
            self.root / "calendar_session_ordinal.npy", mmap_mode="r"
        )


def _merged_intervals(ends: np.ndarray) -> list[tuple[int, int]]:
    unique = np.unique(np.asarray(ends, dtype=np.int64))
    if not len(unique):
        return []
    starts = unique - LOOKBACK + 1
    result: list[tuple[int, int]] = []
    left, right = int(starts[0]), int(unique[0] + 1)
    for start, stop in zip(starts[1:], unique[1:] + 1, strict=True):
        if int(start) <= right:
            right = max(right, int(stop))
        else:
            result.append((left, right))
            left, right = int(start), int(stop)
    result.append((left, right))
    return result


def _stats(values: np.ndarray, *, clip: bool) -> dict[str, Any]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        raise V5DatasetError("scaler population is empty")
    quantiles = np.quantile(finite, [0.001, 0.25, 0.5, 0.75, 0.999], method="linear")
    iqr = float(quantiles[3] - quantiles[1])
    if not np.isfinite(iqr) or iqr <= 1e-10:
        raise V5DatasetError("scaler IQR is degenerate")
    return {
        "count": len(finite),
        "lower": float(quantiles[0]) if clip else None,
        "median": float(quantiles[2]),
        "iqr": iqr,
        "upper": float(quantiles[4]) if clip else None,
        "clip": bool(clip),
    }


class V5RawDataset(Dataset[dict[str, torch.Tensor]]):
    """Full mature signal population with an explicit observed-target mask."""

    REFERENCE_COLUMNS = (
        "instrument",
        "symbol_position",
        "signal_offset",
        "entry_offset",
        "target_offset",
        "period",
        "signal_population_member",
        "price_return",
        "raw_price_outcome_observed",
        "price_outcome_observed",
        "target_observed",
        "execution_state",
        "industry_id",
        "minute_slot",
        "turnover_mean_60_percent",
        "pool_observed_count",
        "pool_price_center",
        "industry_observed_count",
        "industry_component_active",
        "industry_price_center",
        "target_pool_relative",
        "target_industry_component",
        "target_stock_residual",
        "target_percentile",
    )

    def __init__(
        self,
        *,
        config_path: Path,
        start: str,
        end: str,
        cache_capacity: int = 8,
    ) -> None:
        config, root, materialization_path = _resolve_materialization_config(
            config_path
        )
        allowed = {tuple(value) for value in config["scope"]["periods"].values()}
        if (start, end) not in allowed or start >= end or end > "2026-04-01":
            raise V5DatasetError("dataset segment is not a registered pre-April period")
        if cache_capacity < 1:
            raise V5DatasetError("cache capacity must be positive")
        self.config = config
        self.root = root
        self.materialization_config_path = materialization_path
        self.provider = SourceSemanticsV2MinuteProvider(
            root / config["roots"]["provider_root"],
            expected_catalog_sha256=config["inputs"]["source_semantics_v2_catalog"][
                "sha256"
            ],
        )
        self.overlay = V5MaterializedOverlay(
            root / config["roots"]["materialized_root"],
            materialization_config_sha256=sha256_file(materialization_path),
        )
        if (
            len(self.overlay.pool_ret_1_mean) != len(self.provider.calendar)
            or len(self.overlay.session_ordinal) != len(self.provider.calendar)
            or self.overlay.turnover_t1.shape[0] != len(self.provider.symbols)
        ):
            raise V5DatasetError("provider/overlay geometry drift")
        self.start, self.end = str(start), str(end)
        self.cache_capacity = int(cache_capacity)
        self._cache: collections.OrderedDict[int, dict[str, np.memmap]] = (
            collections.OrderedDict()
        )
        left = int(
            self.provider.calendar.searchsorted(np.datetime64(start), side="left")
        )
        right = int(
            self.provider.calendar.searchsorted(np.datetime64(end), side="left")
        )
        frame = pd.read_parquet(
            self.overlay.references_path,
            columns=list(self.REFERENCE_COLUMNS),
            filters=[("signal_offset", ">=", left), ("signal_offset", "<", right)],
        )
        if frame.empty:
            raise V5DatasetError("segment has no materialized full-population rows")
        frame = frame.sort_values(
            ["signal_offset", "symbol_position"], kind="mergesort"
        ).reset_index(drop=True)
        expected_period = next(
            name
            for name, bounds in config["scope"]["periods"].items()
            if tuple(bounds) == (start, end)
        )
        if frame["period"].astype(str).ne(expected_period).any():
            raise V5DatasetError("materialized reference period drift")
        if frame.duplicated(["signal_offset", "symbol_position"]).any():
            raise V5DatasetError("duplicate materialized population references")
        if not frame["signal_population_member"].fillna(False).astype(bool).all():
            raise V5DatasetError("materialized reference is not full PIT population")
        if (frame["target_offset"].to_numpy(dtype=np.int64) >= right).any():
            raise V5DatasetError("segment contains an immature signal cell")
        if (frame["signal_offset"].to_numpy(dtype=np.int64) < LOOKBACK - 1).any():
            raise V5DatasetError("materialized sequence lacks full lookback")
        finite_targets = frame["target_pool_relative"].notna().to_numpy()
        if not np.array_equal(
            finite_targets, frame["target_observed"].to_numpy(dtype=bool)
        ):
            raise V5DatasetError("target mask/relative target mismatch")
        component_error = np.abs(
            frame.loc[finite_targets, "target_industry_component"].to_numpy(
                dtype=np.float64
            )
            + frame.loc[finite_targets, "target_stock_residual"].to_numpy(
                dtype=np.float64
            )
            - frame.loc[finite_targets, "target_pool_relative"].to_numpy(
                dtype=np.float64
            )
        )
        if len(component_error) and float(component_error.max(initial=0.0)) > 2e-7:
            raise V5DatasetError("materialized component sum drift")

        self.references = frame
        self.symbol_positions = frame["symbol_position"].to_numpy(dtype=np.int32)
        self.ends = frame["signal_offset"].to_numpy(dtype=np.int32)
        self.target_observed = frame["target_observed"].to_numpy(dtype=bool)
        self.reference_sha256 = reference_sha256(self.symbol_positions, self.ends)
        observed_outcomes = np.where(
            self.target_observed,
            frame["price_return"].to_numpy(dtype=np.float32),
            np.float32(0.0),
        ).astype(np.float32, copy=False)
        self.outcome_sha256 = hashlib.sha256(
            observed_outcomes.tobytes(order="C")
            + self.target_observed.tobytes(order="C")
        ).hexdigest()

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_cache"] = collections.OrderedDict()
        return state

    def __len__(self) -> int:
        return len(self.references)

    def _arrays(self, position: int) -> dict[str, np.memmap]:
        value = self._cache.pop(int(position), None)
        if value is None:
            fields = ["minute_slot", "session_id", "industry_id", "industry_known"]
            for feature in DYNAMIC_FEATURES:
                if feature not in POOL_DYNAMIC_FEATURES:
                    fields.extend(
                        (feature, f"{feature}__available", f"{feature}__data_missing")
                    )
            for feature in SLOW_FEATURES:
                if feature != "turnover_t1":
                    fields.extend(
                        (feature, f"{feature}__available", f"{feature}__data_missing")
                    )
            value = {
                field: self.provider.array(int(position), field) for field in fields
            }
        self._cache[int(position)] = value
        while len(self._cache) > self.cache_capacity:
            self._cache.popitem(last=False)
        return value

    def _dynamic(
        self, arrays: dict[str, np.memmap], start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values: list[np.ndarray] = []
        available: list[np.ndarray] = []
        missing: list[np.ndarray] = []
        for feature in DYNAMIC_FEATURES:
            if feature in POOL_DYNAMIC_FEATURES:
                raw = np.asarray(
                    getattr(self.overlay, feature)[start:stop], dtype=np.float32
                )
                usable = np.isfinite(raw)
                values.append(np.where(usable, raw, 0.0))
                available.append(usable)
                missing.append(~usable)
            else:
                raw = np.asarray(arrays[feature][start:stop], dtype=np.float32)
                avail = np.asarray(arrays[f"{feature}__available"][start:stop] > 0.5)
                miss = np.asarray(arrays[f"{feature}__data_missing"][start:stop] > 0.5)
                usable = avail & ~miss & np.isfinite(raw)
                values.append(np.where(usable, raw, 0.0))
                available.append(avail)
                missing.append(miss | ~np.isfinite(raw))
        return (
            np.column_stack(values).astype(np.float32, copy=False),
            np.column_stack(available).astype(bool, copy=False),
            np.column_stack(missing).astype(bool, copy=False),
        )

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        row = self.references.iloc[int(item)]
        position = int(row["symbol_position"])
        end = int(row["signal_offset"])
        start = end - LOOKBACK + 1
        arrays = self._arrays(position)
        values, available, missing = self._dynamic(arrays, start, end + 1)
        session_ordinal = int(self.overlay.session_ordinal[end])
        slow_values: list[float] = []
        slow_available: list[bool] = []
        for feature in SLOW_FEATURES:
            if feature == "turnover_t1":
                raw = float(self.overlay.turnover_t1[position, session_ordinal])
                usable = bool(
                    self.overlay.turnover_t1_available[position, session_ordinal]
                ) and np.isfinite(raw)
            else:
                raw = float(arrays[feature][end])
                usable = bool(
                    arrays[f"{feature}__available"][end] > 0.5
                    and arrays[f"{feature}__data_missing"][end] <= 0.5
                    and np.isfinite(raw)
                )
            slow_values.append(raw if usable else 0.0)
            slow_available.append(usable)

        observed = bool(row["target_observed"])
        target = float(row["target_pool_relative"]) if observed else 0.0
        industry_target = float(row["target_industry_component"]) if observed else 0.0
        residual_target = float(row["target_stock_residual"]) if observed else 0.0
        percentile = float(row["target_percentile"]) if observed else 0.0
        provider_industry = int(arrays["industry_id"][end])
        if provider_industry != int(row["industry_id"]):
            raise V5DatasetError(
                "PIT industry drift between audit and source-v2 provider"
            )
        execution_state = str(row["execution_state"]).upper()
        if execution_state not in EXECUTION_STATE_TO_CODE:
            raise V5DatasetError(f"unknown execution state: {execution_state}")
        return {
            "values": torch.from_numpy(values.copy()),
            "available": torch.from_numpy(available.copy()),
            "missing": torch.from_numpy(missing.copy()),
            "padding": torch.zeros(LOOKBACK, dtype=torch.bool),
            "minute_index": torch.from_numpy(
                arrays["minute_slot"][start : end + 1].astype(np.int64).copy()
            ),
            "session_index": torch.from_numpy(
                arrays["session_id"][start : end + 1].astype(np.int64).copy()
            ),
            "slow_values": torch.tensor(slow_values, dtype=torch.float32),
            "slow_available": torch.tensor(slow_available, dtype=torch.bool),
            "industry_id": torch.tensor(provider_industry, dtype=torch.long),
            "target": torch.tensor(target, dtype=torch.float32),
            "industry_component_target": torch.tensor(
                industry_target, dtype=torch.float32
            ),
            "stock_residual_target": torch.tensor(residual_target, dtype=torch.float32),
            "target_percentile": torch.tensor(percentile, dtype=torch.float32),
            "target_observed": torch.tensor(observed, dtype=torch.bool),
            "pointwise_target_mask": torch.tensor(observed, dtype=torch.bool),
            "pairwise_target_mask": torch.tensor(observed, dtype=torch.bool),
            # Preserve raw price observability separately in the materialized
            # reference, but never expose a finite supervised value when the
            # relative target is unavailable (for example, an insufficient
            # same-signal pool).  Training and evaluation must use the same
            # explicit ``target_observed`` contract.
            "raw_target": torch.tensor(
                float(row["price_return"]) if observed else np.nan,
                dtype=torch.float32,
            ),
            "pool_center": torch.tensor(
                float(row["pool_price_center"]), dtype=torch.float32
            ),
            "industry_center": torch.tensor(
                float(row["industry_price_center"]), dtype=torch.float32
            ),
            "industry_component_active": torch.tensor(
                bool(row["industry_component_active"]), dtype=torch.bool
            ),
            "pool_observed_count": torch.tensor(
                int(row["pool_observed_count"]), dtype=torch.int32
            ),
            "industry_observed_count": torch.tensor(
                int(row["industry_observed_count"]), dtype=torch.int32
            ),
            "signal_population_member": torch.tensor(True, dtype=torch.bool),
            "execution_state_code": torch.tensor(
                EXECUTION_STATE_TO_CODE[execution_state], dtype=torch.int8
            ),
            "symbol_position": torch.tensor(position, dtype=torch.int32),
            "calendar_index": torch.tensor(end, dtype=torch.int32),
            "entry_offset": torch.tensor(int(row["entry_offset"]), dtype=torch.int32),
            "target_offset": torch.tensor(int(row["target_offset"]), dtype=torch.int32),
            "turnover_t1_raw": torch.tensor(
                slow_values[3] if slow_available[3] else np.nan, dtype=torch.float32
            ),
            "market_cap_log_raw": torch.tensor(
                slow_values[4] if slow_available[4] else np.nan, dtype=torch.float32
            ),
        }


def _feature_chunks(dataset: V5RawDataset, feature: str) -> Iterable[np.ndarray]:
    for position in np.unique(dataset.symbol_positions):
        selected = dataset.symbol_positions == position
        intervals = _merged_intervals(dataset.ends[selected])
        arrays = dataset._arrays(int(position))
        for start, stop in intervals:
            if feature in POOL_DYNAMIC_FEATURES:
                raw = np.asarray(
                    getattr(dataset.overlay, feature)[start:stop], dtype=np.float64
                )
                usable = np.isfinite(raw)
            else:
                raw = np.asarray(arrays[feature][start:stop], dtype=np.float64)
                usable = (
                    (arrays[f"{feature}__available"][start:stop] > 0.5)
                    & (arrays[f"{feature}__data_missing"][start:stop] <= 0.5)
                    & np.isfinite(raw)
                )
            if usable.any():
                yield raw[usable]


def fit_v5_train_scalers(dataset: V5RawDataset) -> dict[str, Any]:
    """Fit all transforms from full Train references and observed Train targets.

    Feature statistics deliberately use every full-population Train reference,
    including rows with an unobserved future outcome.  Target statistics use
    only the explicit observed-target mask.  No V1--V4 scaler is accepted.
    """

    expected_train = tuple(dataset.config["scope"]["periods"]["train"])
    if (dataset.start, dataset.end) != expected_train:
        raise V5DatasetError(
            "V5 scalers may be fitted only on the frozen Train segment"
        )
    dynamic: dict[str, Any] = {}
    for feature in DYNAMIC_FEATURES:
        chunks = list(_feature_chunks(dataset, feature))
        if not chunks:
            raise V5DatasetError(f"empty Train feature scaler population: {feature}")
        dynamic[feature] = _stats(np.concatenate(chunks), clip=True)

    slow_chunks: dict[str, list[np.ndarray]] = {
        feature: [] for feature in SLOW_FEATURES
    }
    for position in np.unique(dataset.symbol_positions):
        selected = dataset.symbol_positions == position
        ends = dataset.ends[selected]
        arrays = dataset._arrays(int(position))
        ordinals = dataset.overlay.session_ordinal[ends]
        for feature in SLOW_FEATURES:
            if feature == "turnover_t1":
                raw = np.asarray(
                    dataset.overlay.turnover_t1[int(position), ordinals],
                    dtype=np.float64,
                )
                usable = np.asarray(
                    dataset.overlay.turnover_t1_available[int(position), ordinals],
                    dtype=bool,
                ) & np.isfinite(raw)
            else:
                raw = np.asarray(arrays[feature][ends], dtype=np.float64)
                usable = (
                    (arrays[f"{feature}__available"][ends] > 0.5)
                    & (arrays[f"{feature}__data_missing"][ends] <= 0.5)
                    & np.isfinite(raw)
                )
            if usable.any():
                slow_chunks[feature].append(raw[usable])
    target_rows = dataset.references.loc[dataset.target_observed]
    if target_rows.empty:
        raise V5DatasetError("Train observed-target scaler population is empty")
    final_stats = _stats(
        target_rows["target_pool_relative"].to_numpy(dtype=np.float64), clip=False
    )
    industry_center = float(
        np.median(target_rows["target_industry_component"].to_numpy(dtype=np.float64))
    )
    residual_empirical_median = float(
        np.median(target_rows["target_stock_residual"].to_numpy(dtype=np.float64))
    )
    result = {
        "schema_version": "cross_sectional_alpha_v5_train_scalers_v1",
        "experiment_id": EXPERIMENT_ID,
        "fit_role": "fresh_v5_train_only_full_reference_features_observed_price_targets",
        "train_segment": [dataset.start, dataset.end],
        "train_population_rows": len(dataset),
        "train_observed_target_rows": int(dataset.target_observed.sum()),
        "train_reference_sha256": dataset.reference_sha256,
        "train_outcome_sha256": dataset.outcome_sha256,
        "materialization_config_sha256": sha256_file(
            dataset.materialization_config_path
        ),
        "materialization_manifest_sha256": sha256_file(
            dataset.overlay.root / "manifest.json"
        ),
        "dataset_loader_sha256": sha256_file(Path(__file__).resolve()),
        "source_semantics_v2_catalog_sha256": dataset.provider.catalog_sha256,
        "dynamic_order": list(DYNAMIC_FEATURES),
        "slow_order": list(SLOW_FEATURES),
        "dynamic": dynamic,
        "slow": {
            feature: _stats(np.concatenate(chunks), clip=True)
            for feature, chunks in slow_chunks.items()
        },
        "targets": {
            "pool_relative_center": float(final_stats["median"]),
            "industry_component_center": industry_center,
            "stock_residual_component_center": float(final_stats["median"])
            - industry_center,
            "stock_residual_empirical_median_diagnostic": residual_empirical_median,
            "common_iqr": float(final_stats["iqr"]),
            "target_clipping": False,
            "component_sum_center_exact": True,
        },
        "prior_scaler_reused": False,
        "april_or_later_read": False,
    }
    result["scaler_sha256"] = hashlib.sha256(canonical_json(result)).hexdigest()
    return result


def _scale(
    values: torch.Tensor, available: torch.Tensor, stats: list[dict[str, Any]]
) -> None:
    for index, item in enumerate(stats):
        usable = available[..., index]
        if item["clip"]:
            values[..., index].clamp_(float(item["lower"]), float(item["upper"]))
        values[..., index].sub_(float(item["median"])).div_(float(item["iqr"]))
        values[..., index].masked_fill_(~usable, 0.0)


class V5ScaledDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, raw: V5RawDataset, scalers: dict[str, Any]) -> None:
        if (
            scalers.get("schema_version") != "cross_sectional_alpha_v5_train_scalers_v1"
            or scalers.get("experiment_id") != EXPERIMENT_ID
            or scalers.get("prior_scaler_reused") is not False
            or tuple(scalers.get("dynamic_order", ())) != DYNAMIC_FEATURES
            or tuple(scalers.get("slow_order", ())) != SLOW_FEATURES
            or scalers.get("source_semantics_v2_catalog_sha256")
            != raw.provider.catalog_sha256
            or scalers.get("materialization_config_sha256")
            != sha256_file(raw.materialization_config_path)
            or scalers.get("materialization_manifest_sha256")
            != sha256_file(raw.overlay.root / "manifest.json")
            or scalers.get("dataset_loader_sha256")
            != sha256_file(Path(__file__).resolve())
        ):
            raise V5DatasetError("V5 Train scaler identity drift")
        expected_train = tuple(raw.config["scope"]["periods"]["train"])
        if (raw.start, raw.end) == expected_train and (
            scalers.get("train_reference_sha256") != raw.reference_sha256
            or scalers.get("train_outcome_sha256") != raw.outcome_sha256
        ):
            raise V5DatasetError("V5 Train scaler/reference identity drift")
        self.raw = raw
        self.scalers = scalers

    def __len__(self) -> int:
        return len(self.raw)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        value = self.raw[int(item)]
        dynamic = value["values"].clone()
        _scale(
            dynamic,
            value["available"] & ~value["missing"],
            [self.scalers["dynamic"][feature] for feature in DYNAMIC_FEATURES],
        )
        slow = value["slow_values"].clone()
        _scale(
            slow.unsqueeze(0),
            value["slow_available"].unsqueeze(0),
            [self.scalers["slow"][feature] for feature in SLOW_FEATURES],
        )
        target = self.scalers["targets"]
        common = float(target["common_iqr"])
        if bool(value["target_observed"]):
            final = (value["target"] - float(target["pool_relative_center"])) / common
            industry = (
                value["industry_component_target"]
                - float(target["industry_component_center"])
            ) / common
            residual = (
                value["stock_residual_target"]
                - float(target["stock_residual_component_center"])
            ) / common
            if not torch.isclose(final, industry + residual, rtol=0, atol=2e-6):
                raise V5DatasetError("standardized hierarchical component sum drift")
        else:
            final = industry = residual = torch.tensor(0.0, dtype=torch.float32)
        return value | {
            "values": dynamic,
            "slow_values": slow,
            "target": final,
            "industry_component_target": industry,
            "stock_residual_target": residual,
        }


__all__ = [
    "DYNAMIC_FEATURES",
    "EXECUTION_STATE_TO_CODE",
    "HORIZON",
    "LOOKBACK",
    "POOL_DYNAMIC_FEATURES",
    "SLOW_FEATURES",
    "V5DatasetError",
    "V5MaterializedOverlay",
    "V5RawDataset",
    "V5ScaledDataset",
    "fit_v5_train_scalers",
]
