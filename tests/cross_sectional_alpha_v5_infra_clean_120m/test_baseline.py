from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.evaluation import (
    V5EvaluationError,
    select_checkpoint,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.dataset import (
    DYNAMIC_FEATURES,
    POOL_DYNAMIC_FEATURES,
    SLOW_FEATURES,
)
from qlib.contrib.model.cross_sectional_alpha_v5_baseline import (
    baseline_prediction_frame,
    design_width,
    fit_streaming_ridge,
    predict_ridge_and_diagnostics,
    select_ridge_alpha,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"


class FakeDataset:
    def __init__(self) -> None:
        length = 120
        self.provider = SimpleNamespace(
            calendar=pd.date_range("2025-07-01", periods=length, freq="min")
        )
        self.symbol_positions = np.repeat(np.arange(2, dtype=np.int32), 60)
        self.ends = np.tile(np.arange(10, 70, dtype=np.int32), 2)
        self.target_observed = np.ones(120, dtype=bool)
        self.target_observed[[5, 65]] = False
        target = (self.ends - 40).astype(np.float64) / 1000
        target[~self.target_observed] = np.nan
        self.references = pd.DataFrame(
            {
                "signal_offset": self.ends,
                "symbol_position": self.symbol_positions,
                "industry_id": self.symbol_positions + 1,
                "target_pool_relative": target,
                "target_stock_residual": target,
                "price_return": target,
                "target_observed": self.target_observed,
                "price_outcome_observed": self.target_observed,
                "raw_price_outcome_observed": self.target_observed,
                "execution_state": np.where(
                    self.target_observed, "NORMAL", "TARGET_SUSPENDED"
                ),
            }
        )
        self.overlay = SimpleNamespace(
            pool_ret_1_mean=np.linspace(-1, 1, length),
            pool_positive_breadth_1=np.linspace(0, 1, length),
            session_ordinal=np.zeros(length, dtype=np.int16),
            turnover_t1=np.asarray([[7.0], [12.0]]),
            turnover_t1_available=np.ones((2, 1), dtype=bool),
        )
        self._by_position = {
            position: self._make_arrays(position, length) for position in range(2)
        }

    @staticmethod
    def _make_arrays(position: int, length: int) -> dict[str, np.ndarray]:
        arrays: dict[str, np.ndarray] = {
            "industry_id": np.full(length, position + 1, dtype=np.float32)
        }
        base = np.linspace(-0.5, 0.5, length) + position * 0.1
        for feature in DYNAMIC_FEATURES:
            if feature in POOL_DYNAMIC_FEATURES:
                continue
            arrays[feature] = base.astype(np.float32)
            arrays[f"{feature}__available"] = np.ones(length, dtype=np.float32)
            arrays[f"{feature}__data_missing"] = np.zeros(length, dtype=np.float32)
        for feature in SLOW_FEATURES:
            if feature == "turnover_t1":
                continue
            arrays[feature] = (base + 0.2).astype(np.float32)
            arrays[f"{feature}__available"] = np.ones(length, dtype=np.float32)
            arrays[f"{feature}__data_missing"] = np.zeros(length, dtype=np.float32)
        return arrays

    def _arrays(self, position: int) -> dict[str, np.ndarray]:
        return self._by_position[position]

    def __len__(self) -> int:
        return len(self.references)


def scalers() -> dict[str, object]:
    stat = {"clip": False, "lower": None, "upper": None, "median": 0.0, "iqr": 1.0}
    return {
        "dynamic": {name: dict(stat) for name in DYNAMIC_FEATURES},
        "slow": {name: dict(stat) for name in SLOW_FEATURES},
        "targets": {"pool_relative_center": 0.0, "common_iqr": 1.0},
    }


def test_ridge_fits_observed_train_only_and_scores_every_population_row() -> None:
    dataset = FakeDataset()
    fit = fit_streaming_ridge(
        dataset,  # type: ignore[arg-type]
        scalers(),
        industry_vocab_size=3,
        alphas=(0.001, 0.1),
        chunk_rows=32,
    )
    assert fit.observed_train_rows == int(dataset.target_observed.sum())
    assert fit.design_width == design_width(3)
    score, momentum = predict_ridge_and_diagnostics(
        dataset,  # type: ignore[arg-type]
        scalers(),
        fit,
        industry_vocab_size=3,
        chunk_rows=32,
    )
    assert score.shape == (len(dataset), 2)
    assert momentum.shape == (len(dataset),)
    assert np.isfinite(score).all()
    frame = baseline_prediction_frame(
        dataset,
        score[:, 0],
        score_name="streaming_Ridge",  # type: ignore[arg-type]
    )
    assert len(frame) == len(dataset)
    assert frame["prediction"].notna().all()
    assert frame.loc[~dataset.target_observed, "raw_target"].isna().all()
    assert frame["signal_population_member"].all()


def test_ridge_alpha_selection_uses_supervised_clock_and_frozen_tiebreak() -> None:
    selector = json.loads(CONFIG.read_text(encoding="utf-8"))["training"][
        "selection"
    ]
    rows = [
        {
            "global_step": index,
            "supervised_update_step": index,
            "valid_daily_rank_ic": rank,
            "valid_top20_minus_middle": top20,
            "valid_top10_minus_middle": top10,
        }
        for index, rank, top20, top10 in (
            (1, 0.0, 9.0, 9.0),
            (2, 0.1, 0.2, 0.1),
            (3, 0.1, 0.2, 0.3),
            (4, 0.1, 0.2, 0.3),
        )
    ]
    selected, _ = select_checkpoint(rows, selector)
    assert selected["supervised_update_step"] == 3
    with pytest.raises(V5EvaluationError, match="no checkpoint"):
        select_checkpoint([rows[0]], selector)


def test_ridge_alpha_fallback_is_baseline_only_and_prefers_smaller_alpha() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    selector = config["training"]["selection"]
    fallback = config["baselines"]["ridge"]["no_positive_rank_ic_fallback"]
    rows = [
        {
            "supervised_update_step": index,
            "alpha": alpha,
            "valid_daily_rank_ic": rank_ic,
            "valid_top20_minus_middle": top20,
            "valid_top10_minus_middle": top10,
        }
        for index, alpha, rank_ic, top20, top10 in (
            (1, 0.1, -0.01, 0.2, 0.3),
            (2, 0.001, 0.0, 0.2, 0.3),
            (3, 0.0001, -0.02, 0.2, 0.2),
            (4, 1.0, -0.03, 0.1, 0.9),
        )
    ]
    selected, key, used_fallback = select_ridge_alpha(rows, selector, fallback)
    assert used_fallback is True
    assert selected["alpha"] == pytest.approx(0.001)
    assert key == pytest.approx((0.2, 0.3, -0.001))


def test_ridge_alpha_selection_does_not_fallback_when_strict_row_exists() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    selector = config["training"]["selection"]
    fallback = config["baselines"]["ridge"]["no_positive_rank_ic_fallback"]
    rows = [
        {
            "supervised_update_step": 1,
            "alpha": 0.1,
            "valid_daily_rank_ic": -0.01,
            "valid_top20_minus_middle": 10.0,
            "valid_top10_minus_middle": 10.0,
        },
        {
            "supervised_update_step": 2,
            "alpha": 0.01,
            "valid_daily_rank_ic": 0.001,
            "valid_top20_minus_middle": 0.1,
            "valid_top10_minus_middle": 0.2,
        },
    ]
    selected, key, used_fallback = select_ridge_alpha(rows, selector, fallback)
    assert used_fallback is False
    assert selected["alpha"] == pytest.approx(0.01)
    assert key == pytest.approx((0.1, 0.2, -2.0))
