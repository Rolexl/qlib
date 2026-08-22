from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from examples.absolute_return_step_curve_v1.run_comparative_forensics import (
    _align,
    _json,
)

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/absolute_return_step_curve_v1/comparative_forensics"


def test_json_rejects_nonstandard_nan_by_converting_to_null(tmp_path: Path) -> None:
    path = tmp_path / "safe.json"
    _json(path, {"value": np.float64("nan"), "nested": [float("inf")]})
    raw = path.read_text(encoding="utf-8")
    assert "NaN" not in raw
    assert "Infinity" not in raw
    assert json.loads(raw) == {"nested": [None], "value": None}


def test_align_requires_exact_unique_keys() -> None:
    base = pd.DataFrame({"calendar_index": [1, 2], "instrument": ["A", "B"]})
    source = pd.DataFrame(
        {
            "calendar_index": [2, 1],
            "instrument": ["B", "A"],
            "score": [20.0, 10.0],
        }
    )
    assert _align(source, base)["score"].tolist() == [10.0, 20.0]

    duplicate = pd.concat([source, source.iloc[[0]]], ignore_index=True)
    with pytest.raises(RuntimeError, match="key duplication"):
        _align(duplicate, base)

    missing = source.iloc[[0]]
    with pytest.raises(RuntimeError, match="key mismatch"):
        _align(missing, base)


def test_published_comparative_result_is_bounded_and_complete() -> None:
    summary = json.loads((OUTPUT / "summary.json").read_text(encoding="utf-8"))
    assert summary["decision"] == "PASS_BOUNDED_COMPARATIVE_SCORE_EXPOSURE_FORENSICS"
    assert summary["models"] == ["v1_step2000", "v1_epoch1", "v2_epoch1"]
    assert summary["periods"] == ["march", "april"]
    assert summary["horizons"] == [120, 240, 480]
    assert summary["training_executed"] is False
    assert summary["checkpoint_selection_executed"] is False
    assert summary["may_read"] is False
    assert summary["june_read"] is False
    assert {item["diagnosis"] for item in summary["diagnoses"]} == {
        "MULTIFACTOR_INSTABILITY"
    }
    assert len(summary["diagnoses"]) == 3

    expected = {
        "summary.json",
        "score_exposures.csv",
        "factor_payoffs.csv",
        "model_period_metrics.csv",
        "score_similarity.csv",
        "population_intersection.csv",
        "COMPARATIVE_FORENSIC_REPORT.md",
    }
    assert {path.name for path in OUTPUT.iterdir()} == expected
