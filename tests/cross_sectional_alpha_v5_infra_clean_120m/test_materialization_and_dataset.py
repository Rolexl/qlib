from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.dataset import (
    V5DatasetError,
    fit_v5_train_scalers,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.materialization import (
    DECISION,
    MANIFEST_SCHEMA,
    V5_REQUIRED_PROVIDER_FIELDS,
    V5MaterializationError,
    _code_identities,
    _verify_existing,
    compute_target_components,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.population import (
    PopulationContractError,
    normalize_audit_population,
    reference_sha256,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.provider import (
    EXPECTED_DECISION,
    SourceSemanticsV2MinuteProvider,
    V5ProviderError,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[2]
PROVIDER_ROOT = (
    ROOT / "data/absolute_return_direct_v1/qlib_provider_source_semantics_v2"
)
CATALOG = PROVIDER_ROOT / "_courage_strict_v1_qlib_catalog.json"
CATALOG_SHA256 = "b1670f45e4edb9d5d777db61823d5c0d84387ebc1171377eb0cda3154ea56847"


def test_frozen_materialization_config_pins_audit_and_source_v2() -> None:
    path = (
        ROOT
        / "examples/cross_sectional_alpha_v5_infra_clean_120m/materialization_config.json"
    )
    value = json.loads(path.read_text(encoding="utf-8"))
    assert value["schema_version"] == (
        "cross_sectional_alpha_v5_materialization_config_v1"
    )
    assert value["inputs"]["outcome_population_audit_manifest"]["sha256"] == (
        "1b5f119b025489f58bf0de74e214d4970b1f10dc353c96cdf517dca2552ba4d3"
    )
    assert value["inputs"]["outcome_population_parquet"]["sha256"] == (
        "9e06411af3d3743e041387a8a68cb0bda9bb56540ad957f007a9cb7da9440300"
    )
    assert value["inputs"]["source_semantics_v2_catalog"]["sha256"] == (
        CATALOG_SHA256
    )
    assert tuple(value["features"]["required_provider_fields"]) == (
        V5_REQUIRED_PROVIDER_FIELDS
    )
    assert value["scope"]["end_exclusive"] == "2026-04-01"
    assert value["scope"]["april_or_later_read"] is False


def test_formal_reference_schema_retains_raw_mask_and_minute_slot() -> None:
    from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.dataset import (
        V5RawDataset,
    )

    assert "raw_price_outcome_observed" in V5RawDataset.REFERENCE_COLUMNS
    assert "price_outcome_observed" in V5RawDataset.REFERENCE_COLUMNS
    assert "target_observed" in V5RawDataset.REFERENCE_COLUMNS
    assert "minute_slot" in V5RawDataset.REFERENCE_COLUMNS


class _SyntheticProvider:
    def __init__(self) -> None:
        self.calendar = pd.date_range("2025-07-01 09:31", periods=1000, freq="min")
        self.symbols = ("600001.SH", "000001.SZ")
        self.symbol_to_position = {
            symbol: index for index, symbol in enumerate(self.symbols)
        }

    def array(self, position: int, field: str) -> np.ndarray:
        assert field == "industry_id"
        return np.full(len(self.calendar), position + 1, dtype=np.float32)


def _population(
    state_a: str = "NORMAL", state_b: str = "TARGET_LIMIT_LOCKED"
) -> pd.DataFrame:
    signal = 500
    return pd.DataFrame(
        {
            "instrument": ["600001.SH", "000001.SZ"],
            "symbol_position": [0, 1],
            "signal_offset": [signal, signal],
            "entry_offset": [signal + 2, signal + 2],
            "target_offset": [signal + 122, signal + 122],
            "period": ["train", "train"],
            "price_return": [0.01, 0.03],
            "price_outcome_observed": [True, True],
            "execution_state": [state_a, state_b],
            "industry_id": [1, 1],
            "turnover_mean_60_percent": [7.0, 12.0],
            "minute_slot": [20, 20],
        }
    )


def test_future_execution_state_never_changes_full_population_references() -> None:
    provider = _SyntheticProvider()
    first = normalize_audit_population(
        _population(),
        provider=provider,
        periods={"train": ("2025-07-01", "2025-07-02")},
    )
    changed = normalize_audit_population(
        _population("ENTRY_SUSPENDED", "TARGET_MISSING_OR_INVALID"),
        provider=provider,
        periods={"train": ("2025-07-01", "2025-07-02")},
    )
    assert len(first) == len(changed) == 2
    assert reference_sha256(
        first.symbol_position, first.signal_offset
    ) == reference_sha256(changed.symbol_position, changed.signal_offset)
    assert first.target_observed.tolist() == [True, True]
    assert changed.target_observed.tolist() == [False, False]


def test_signal_entry_target_offsets_are_not_conflated() -> None:
    provider = _SyntheticProvider()
    bad = _population()
    bad["signal_offset"] = bad["entry_offset"]
    with pytest.raises(PopulationContractError, match=r"signal\+2"):
        normalize_audit_population(
            bad,
            provider=provider,
            periods={"train": ("2025-07-01", "2025-07-02")},
        )


def test_segment_cutoff_purges_whole_signal_not_future_status_rows() -> None:
    provider = _SyntheticProvider()
    frame = _population()
    frame["signal_offset"] = 760
    frame["entry_offset"] = 762
    frame["target_offset"] = 882
    # 2025-07-02 begins at offset 870 in the synthetic continuous calendar.
    # Both stocks are therefore removed as one immature signal cell even
    # though their future execution states differ.
    with pytest.raises(PopulationContractError, match="no segment-mature"):
        normalize_audit_population(
            frame,
            provider=provider,
            periods={"train": ("2025-07-01", "2025-07-02")},
        )


def test_target_components_keep_population_and_sum_exactly() -> None:
    population = pd.DataFrame(
        {
            "signal_offset": [10, 10, 10, 10],
            "symbol_position": [0, 1, 2, 3],
            "price_return": [0.01, 0.03, -0.01, np.nan],
            "target_observed": [True, True, True, False],
            "industry_id": [1, 1, 2, 2],
        }
    )
    result = compute_target_components(
        population, minimum_pool_members=2, minimum_industry_members=2
    )
    assert len(result) == len(population)
    observed = result.target_observed.to_numpy(dtype=bool)
    assert observed.tolist() == [True, True, True, False]
    np.testing.assert_allclose(
        result.loc[observed, "target_industry_component"]
        + result.loc[observed, "target_stock_residual"],
        result.loc[observed, "target_pool_relative"],
        atol=3e-8,
        rtol=0,
    )
    assert np.isnan(result.loc[3, "target_pool_relative"])
    assert result.loc[0, "industry_component_active"]
    assert not result.loc[2, "industry_component_active"]
    assert result.loc[0:2, "target_percentile"].between(0, 1).all()


def test_source_semantics_v2_provider_catalog_path_and_hash_are_exact() -> None:
    if not CATALOG.is_file():
        pytest.skip("governed provider catalog is intentionally not committed")
    assert sha256_file(CATALOG) == CATALOG_SHA256
    provider = SourceSemanticsV2MinuteProvider(
        PROVIDER_ROOT, expected_catalog_sha256=CATALOG_SHA256
    )
    assert provider.catalog["decision"] == EXPECTED_DECISION
    assert provider.catalog["feature_sequence_rebuilt"] is True
    assert provider.catalog["provider_scope"] == ["2025-04-01", "2026-04-01"]
    assert provider.catalog["may_read"] is False
    assert provider.catalog["june_read"] is False


def test_preflight_hashes_every_used_bin_against_catalog(tmp_path: Path) -> None:
    root = tmp_path / "provider"
    (root / "calendars").mkdir(parents=True)
    (root / "instruments").mkdir()
    feature_root = root / "features/sh600001"
    feature_root.mkdir(parents=True)
    (root / "calendars/1min.txt").write_text(
        "2025-04-01 09:31:00\n2025-04-01 09:32:00\n", encoding="utf-8"
    )
    (root / "instruments/all.txt").write_text("SH600001\n", encoding="utf-8")
    bin_path = feature_root / "stock_ret_1.1min.bin"
    np.array([0.0, 0.01, 0.02], dtype="<f4").tofile(bin_path)
    catalog = {
        "decision": EXPECTED_DECISION,
        "provider_scope": ["2025-04-01", "2026-04-01"],
        "may_read": False,
        "june_read": False,
        "feature_sequence_rebuilt": True,
        "coverage": {"calendar_rows": 2, "instruments": 1, "bin_files": 1},
        "files": [
            {
                "kind": "feature_bin",
                "path": "features/sh600001/stock_ret_1.1min.bin",
                "bytes": bin_path.stat().st_size,
                "sha256": sha256_file(bin_path),
            }
        ],
    }
    catalog_path = root / "_courage_strict_v1_qlib_catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    provider = SourceSemanticsV2MinuteProvider(
        root, expected_catalog_sha256=sha256_file(catalog_path)
    )
    evidence = provider.verify_required_fields(["stock_ret_1"], workers=1)
    assert evidence["files"] == 1
    assert evidence["actual_file_hashes_verified"] is True
    with bin_path.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"\x7f")
    with pytest.raises(V5ProviderError, match="hash drift"):
        provider.verify_required_fields(["stock_ret_1"], workers=1)


def test_existing_materialization_rejects_unmanifested_files(tmp_path: Path) -> None:
    output = tmp_path / "materialized"
    output.mkdir()
    payload = output / "payload.npy"
    payload.write_bytes(b"governed")
    files = [
        {
            "path": payload.name,
            "bytes": payload.stat().st_size,
            "sha256": sha256_file(payload),
        }
    ]
    from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.provider import (
        canonical_json,
    )

    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "experiment_id": "cross_sectional_alpha_v5_infra_clean_120m",
        "decision": DECISION,
        "config_sha256": "config",
        "april_or_later_read": False,
        "scalers_reused": False,
        "code_sha256": _code_identities(),
        "source_semantics_v2_used_bins_verification": {
            "actual_file_hashes_verified": True,
            "fields": list(V5_REQUIRED_PROVIDER_FIELDS),
        },
        "files": files,
        "file_set_sha256": __import__("hashlib")
        .sha256(canonical_json(files))
        .hexdigest(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert _verify_existing(output, "config") == output / "manifest.json"
    (output / "unexpected.txt").write_text("drift", encoding="utf-8")
    with pytest.raises(V5MaterializationError, match="file membership drift"):
        _verify_existing(output, "config")


def test_scaler_fit_rejects_non_train_segment_before_reading_features() -> None:
    class Fake:
        def __init__(self) -> None:
            self.config = {
                "scope": {"periods": {"train": ["2025-07-01", "2026-01-05"]}}
            }
            self.start = "2026-01-05"
            self.end = "2026-02-02"

    with pytest.raises(V5DatasetError, match="only on the frozen Train"):
        fit_v5_train_scalers(Fake())  # type: ignore[arg-type]
