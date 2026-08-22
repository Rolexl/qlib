from __future__ import annotations

import json
from pathlib import Path

import pytest

from qlib.contrib.model.absolute_return_step_curve_v1 import (
    CourageStrictV1StepCurveError,
    load_step_curve_config,
    resolve_validation_steps,
    validate_frozen_v1_identity,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/absolute_return_step_curve_v1/config.json"


def test_formal_config_and_frozen_v1_identity_are_closed() -> None:
    config = load_step_curve_config(CONFIG)
    observed = validate_frozen_v1_identity(config)
    assert observed == config.expected_sha256
    assert config.diagnostic_epochs == 2
    assert config.scheduler_reference_epochs == 6


def test_validation_steps_bind_exact_epoch_boundaries() -> None:
    config = load_step_curve_config(CONFIG)
    assert (
        resolve_validation_steps(
            config.fixed_validation_steps, steps_per_epoch=4416, diagnostic_epochs=2
        )
        == config.fixed_validation_steps
    )
    with pytest.raises(CourageStrictV1StepCurveError, match="geometry drift"):
        resolve_validation_steps(
            config.fixed_validation_steps, steps_per_epoch=4415, diagnostic_epochs=2
        )


def test_config_rejects_april_or_promotion_authority(tmp_path: Path) -> None:
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["roots"]["project_root"] = str(tmp_path.parent)
    raw["authority"]["april_read_authorized"] = True
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CourageStrictV1StepCurveError, match="forbidden authority"):
        load_step_curve_config(path)


def test_config_rejects_shortened_scheduler(tmp_path: Path) -> None:
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["roots"]["project_root"] = str(tmp_path.parent)
    raw["training"]["scheduler_reference_epochs"] = 2
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CourageStrictV1StepCurveError, match="parameter drift"):
        load_step_curve_config(path)
