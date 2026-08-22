import numpy as np

from qlib.contrib.data.cross_sectional_alpha_v3.feature_reconstruction import (
    compute_stock_path_features,
    same_minute_t1_abnormal_amount,
)


def test_path_features_are_causal_and_finite_after_warmup():
    length = 100
    close = np.exp(np.arange(length) * 0.001)
    amount = np.linspace(1000, 2000, length)
    usable = np.ones(length, dtype=bool)
    ret1 = np.r_[np.nan, close[1:] / close[:-1] - 1]
    ret1_usable = np.r_[False, np.ones(length - 1, dtype=bool)]
    ret20 = np.r_[np.full(20, np.nan), close[20:] / close[:-20] - 1]
    ret20_usable = np.isfinite(ret20)
    ratio = np.full(length, 1.2)
    result = compute_stock_path_features(
        close=close,
        amount=amount,
        bar_usable=usable,
        ret1=ret1,
        ret1_usable=ret1_usable,
        stock_ret20=ret20,
        stock_ret20_usable=ret20_usable,
        amount_ratio20=ratio,
        amount_ratio20_usable=usable,
    )
    assert result["signed_trend_consistency_20"][0][50] > 0.999
    assert result["jump_concentration_20"][1][50]
    changed = close.copy()
    changed[80:] *= 10
    repeated = compute_stock_path_features(
        close=changed,
        amount=amount,
        bar_usable=usable,
        ret1=ret1,
        ret1_usable=ret1_usable,
        stock_ret20=ret20,
        stock_ret20_usable=ret20_usable,
        amount_ratio20=ratio,
        amount_ratio20_usable=usable,
    )
    for name in ("signed_trend_consistency_20", "amount_20"):
        assert result[name][0][60] == repeated[name][0][60]


def test_same_minute_baseline_excludes_current_session():
    sessions, slots = 23, 3
    amount = np.tile(np.array([10.0, 20.0, 30.0]), sessions)
    usable = np.ones_like(amount, dtype=bool)
    base, valid = same_minute_t1_abnormal_amount(
        amount=amount,
        bar_usable=usable,
        sessions=sessions,
        slots_per_session=slots,
        history_sessions=20,
    )
    # Constant history has zero IQR and is deliberately unavailable.
    assert not valid[20 * slots : 21 * slots].any()
    amount2 = amount.copy()
    for session in range(20):
        amount2[session * slots : (session + 1) * slots] *= session + 1
    first, first_valid = same_minute_t1_abnormal_amount(
        amount=amount2,
        bar_usable=usable,
        sessions=sessions,
        slots_per_session=slots,
        history_sessions=20,
    )
    changed = amount2.copy()
    # A later session cannot alter an already-computed signal session.
    changed[21 * slots : 22 * slots] *= 1000
    second, second_valid = same_minute_t1_abnormal_amount(
        amount=changed,
        bar_usable=usable,
        sessions=sessions,
        slots_per_session=slots,
        history_sessions=20,
    )
    assert first_valid[20 * slots : 21 * slots].all()
    assert second_valid[20 * slots : 21 * slots].all()
    assert np.array_equal(
        first[20 * slots : 21 * slots], second[20 * slots : 21 * slots]
    )
