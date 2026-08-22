from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = (
    ROOT
    / "examples/absolute_return_continuous_v1/evaluate_state_baseline_attribution_v2.py"
)
SPEC = importlib.util.spec_from_file_location("state_baseline_attribution_v2", PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_oracle_contract_is_diagnostic_only() -> None:
    contract = MODULE.validate_contract()
    assert contract["scope"]["oracle_is_diagnostic_only"] is True
    assert contract["authority"]["use_oracle_for_training_or_deployment"] is False
    assert contract["authority"]["train_model"] is False


def test_oracle_replaces_only_timestamp_common_component() -> None:
    target = np.array([2.0, 4.0, 10.0, 14.0])
    raw = np.array([1.0, 5.0, 9.0, 9.0])
    calendar = np.array([1, 1, 2, 2])
    alpha, oracle, common = MODULE._oracle_predictions(target, raw, calendar)
    assert alpha[:2].mean() == pytest.approx(0.0)
    assert alpha[2:].mean() == pytest.approx(0.0)
    assert oracle[:2].mean() == pytest.approx(target[:2].mean())
    assert oracle[2:].mean() == pytest.approx(target[2:].mean())
    assert len(common) == 2


def test_oracle_only_classification_does_not_authorize_causal_model() -> None:
    summary = {
        split: {"pass_oracle_attribution_gate": True}
        for split in MODULE.EVALUATION_SPLITS
    }
    causal = {"decision": "DO_NOT_SUPPORT_STATE_BASELINE_HYPOTHESIS"}
    assert (
        MODULE._classification(summary, causal)
        == "COMMON_BASELINE_ERROR_PRESENT_CAUSAL_STATE_ESTIMATOR_FAIL"
    )
