from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples/absolute_return_continuous_v1/materialize_pit_10_15.py"
CONFIG = ROOT / "examples/absolute_return_continuous_v1/pit_10_15_contract_v1.json"
OUTPUT = ROOT / "artifacts/absolute_return_continuous_v1/pit_10_15_v1"
SPEC = importlib.util.spec_from_file_location("materialize_pit_10_15", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_contract_freezes_only_10_15_without_extra_filters() -> None:
    contract = json.loads(CONFIG.read_text(encoding="utf-8"))
    MODULE.validate_contract(contract)
    assert contract["candidate_pool"]["turnover_mean_60_percent"] == [10.0, 15.0]
    assert contract["comparison_policy"]["only_candidate"] == "10_15"
    assert contract["authority"]["model_training_authorized"] is False


def test_materialized_population_is_exact_and_pit_safe() -> None:
    membership = pd.read_parquet(OUTPUT / "membership.parquet")
    assert len(membership) == 47_159
    assert membership.instrument.nunique() == 1_069
    assert membership.turnover_mean_60_percent.between(
        10.0, 15.0, inclusive="both"
    ).all()
    assert membership.strict_T_minus_1.all()
    assert membership.signal_date.max() < pd.Timestamp("2026-04-01")
