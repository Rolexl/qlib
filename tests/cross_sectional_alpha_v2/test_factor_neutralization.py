import numpy as np
import pandas as pd

from examples.cross_sectional_alpha_v2.run_factor_neutralization_forensics import neutralize


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for calendar in (101, 102):
        size = rng.normal(size=80)
        turnover = rng.lognormal(size=80)
        score = 0.3 + 2 * size + 0.7 * pd.Series(turnover).rank(pct=True).to_numpy()
        score += rng.normal(scale=0.05, size=80)
        rows.extend({
            "calendar_index": calendar,
            "date": "2026-01-01",
            "prediction": score[index],
            "market_cap_log": size[index],
            "turnover_t1": turnover[index],
        } for index in range(80))
    return pd.DataFrame(rows)


def test_joint_neutralization_is_deterministic_and_orthogonal():
    data = frame()
    first, audit = neutralize(data, "size_turnover_interaction_neutral", minimum_rows=20)
    second, _ = neutralize(data, "size_turnover_interaction_neutral", minimum_rows=20)
    assert np.array_equal(first, second)
    assert audit["maximum_absolute_residual_moment"].max() < 1e-12
    for _, indices in data.groupby("calendar_index").indices.items():
        assert abs(first[np.asarray(indices)].mean()) < 1e-12


def test_size_neutralization_removes_linear_size_exposure():
    data = frame()
    score, audit = neutralize(data, "size_neutral", minimum_rows=20)
    assert np.isfinite(score).all()
    assert audit["maximum_absolute_residual_moment"].max() < 1e-12
