"""Pure, causal OHLCVA feature kernels for the final bounded probe.

The functions in this module do not access labels.  Every value at minute ``t``
uses bars at or before ``t``; the same-minute seasonal baseline additionally
uses only completed sessions strictly before the signal session.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd


class FeatureReconstructionError(RuntimeError):
    """Raised when a feature input or causal invariant is invalid."""


RECONSTRUCTED_FEATURES: Final[tuple[str, ...]] = (
    "stock_minus_industry_return_20",
    "stock_minus_pool_return_60",
    "amount_20_industry_percentile",
    "same_minute_t1_abnormal_amount",
    "signed_trend_consistency_20",
    "upside_downside_realized_vol_log_ratio_20",
    "price_impact_proxy_20",
    "jump_concentration_20",
)


def _rolling_sum(values: np.ndarray, window: int) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    prefix = np.concatenate(([0.0], np.cumsum(source)))
    result = np.full(len(source), np.nan, dtype=np.float64)
    result[window - 1 :] = prefix[window:] - prefix[:-window]
    return result


def _rolling_max(values: np.ndarray, window: int) -> np.ndarray:
    return (
        pd.Series(np.asarray(values, dtype=np.float64))
        .rolling(window=window, min_periods=window)
        .max()
        .to_numpy(dtype=np.float64)
    )


def compute_stock_path_features(
    *,
    close: np.ndarray,
    amount: np.ndarray,
    bar_usable: np.ndarray,
    ret1: np.ndarray,
    ret1_usable: np.ndarray,
    stock_ret20: np.ndarray,
    stock_ret20_usable: np.ndarray,
    amount_ratio20: np.ndarray,
    amount_ratio20_usable: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute causal stock-only path, jump, amount and impact features.

    ``signed_trend_consistency_20`` is sign(slope) times R-squared of log
    close on the last 20 official-minute positions.  ``jump_concentration``
    uses realized volatility rather than total return as its denominator.
    """
    arrays = tuple(
        np.asarray(value)
        for value in (
            close,
            amount,
            bar_usable,
            ret1,
            ret1_usable,
            stock_ret20,
            stock_ret20_usable,
            amount_ratio20,
            amount_ratio20_usable,
        )
    )
    if not arrays or len({len(value) for value in arrays}) != 1:
        raise FeatureReconstructionError("stock feature arrays must have equal length")
    close, amount = arrays[0].astype(np.float64), arrays[1].astype(np.float64)
    bar_usable = arrays[2].astype(bool)
    ret1, ret1_usable = arrays[3].astype(np.float64), arrays[4].astype(bool)
    stock_ret20, stock_ret20_usable = arrays[5].astype(np.float64), arrays[6].astype(bool)
    amount_ratio20, amount_ratio20_usable = arrays[7].astype(np.float64), arrays[8].astype(bool)
    length, window = len(close), 20

    bar_usable &= np.isfinite(close) & (close > 0) & np.isfinite(amount) & (amount > 0)
    ret1_usable &= np.isfinite(ret1)
    stock_ret20_usable &= np.isfinite(stock_ret20)
    amount_ratio20_usable &= np.isfinite(amount_ratio20) & (amount_ratio20 > 0)
    bar_count = _rolling_sum(bar_usable.astype(np.float64), window)
    ret_count = _rolling_sum(ret1_usable.astype(np.float64), window)
    full_bars = bar_count == window
    full_returns = ret_count == window

    amount20 = _rolling_sum(np.where(bar_usable, amount, 0.0), window)
    amount20_usable = full_bars & np.isfinite(amount20) & (amount20 > 0)

    log_close = np.where(bar_usable, np.log(close), 0.0)
    y_sum = _rolling_sum(log_close, window)
    y2_sum = _rolling_sum(np.square(log_close), window)
    x = np.arange(window, dtype=np.float64)
    x_sum = float(x.sum())
    x2_centered = float(np.square(x - x.mean()).sum())
    xy_source = np.zeros(length, dtype=np.float64)
    # Convolution is causal: output i uses log-close[i-19:i+1].
    if length >= window:
        xy_source[window - 1 :] = np.convolve(log_close, x[::-1], mode="valid")
    covariance = xy_source - x_sum * y_sum / window
    y2_centered = np.maximum(y2_sum - np.square(y_sum) / window, 0.0)
    slope = covariance / x2_centered
    r_squared = np.divide(
        np.square(covariance),
        x2_centered * y2_centered,
        out=np.zeros(length, dtype=np.float64),
        where=y2_centered > 1e-20,
    )
    trend = np.sign(slope) * np.clip(r_squared, 0.0, 1.0)
    trend_usable = full_bars & np.isfinite(trend) & (y2_centered > 1e-20)

    square = np.where(ret1_usable, np.square(ret1), 0.0)
    upside = _rolling_sum(np.where(ret1_usable & (ret1 > 0), square, 0.0), window)
    downside = _rolling_sum(np.where(ret1_usable & (ret1 < 0), square, 0.0), window)
    total_square = upside + downside
    scale = np.maximum(total_square, 1e-20)
    updown = 0.5 * np.log((upside + scale * 1e-6) / (downside + scale * 1e-6))
    updown_usable = full_returns & np.isfinite(updown) & (total_square > 1e-20)

    max_abs_return = _rolling_max(np.where(ret1_usable, np.abs(ret1), np.nan), window)
    jump = np.divide(
        max_abs_return,
        np.sqrt(total_square),
        out=np.full(length, np.nan, dtype=np.float64),
        where=total_square > 1e-20,
    )
    jump_usable = full_returns & np.isfinite(jump)

    impact = np.divide(
        np.abs(stock_ret20),
        np.maximum(amount_ratio20, 0.1),
        out=np.full(length, np.nan, dtype=np.float64),
        where=amount_ratio20_usable,
    )
    impact_usable = stock_ret20_usable & amount_ratio20_usable & np.isfinite(impact)

    values = {
        "stock_return_20": (stock_ret20, stock_ret20_usable),
        "stock_return_60_operand": (close, bar_usable),
        "amount_20": (amount20, amount20_usable),
        "signed_trend_consistency_20": (trend, trend_usable),
        "upside_downside_realized_vol_log_ratio_20": (updown, updown_usable),
        "price_impact_proxy_20": (impact, impact_usable),
        "jump_concentration_20": (jump, jump_usable),
    }
    return {
        name: (np.asarray(value, dtype=np.float64), np.asarray(usable, dtype=bool))
        for name, (value, usable) in values.items()
    }


def same_minute_t1_abnormal_amount(
    *,
    amount: np.ndarray,
    bar_usable: np.ndarray,
    sessions: int,
    slots_per_session: int = 240,
    history_sessions: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Robust log-amount z-score using exactly the prior completed sessions.

    The rolling median and IQR are shifted by one whole session.  Therefore no
    value from the signal session, including a later minute, can enter its own
    seasonal baseline.
    """
    amount = np.asarray(amount, dtype=np.float64)
    usable = np.asarray(bar_usable, dtype=bool) & np.isfinite(amount) & (amount > 0)
    if len(amount) != sessions * slots_per_session or len(usable) != len(amount):
        raise FeatureReconstructionError("calendar is not a complete session/slot rectangle")
    source = np.where(usable, np.log1p(amount), np.nan).reshape(sessions, slots_per_session)
    frame = pd.DataFrame(source)
    rolling = frame.rolling(window=history_sessions, min_periods=history_sessions)
    median = rolling.median().shift(1).to_numpy(dtype=np.float64)
    q25 = rolling.quantile(0.25).shift(1).to_numpy(dtype=np.float64)
    q75 = rolling.quantile(0.75).shift(1).to_numpy(dtype=np.float64)
    iqr = q75 - q25
    value = np.divide(
        source - median,
        iqr,
        out=np.full_like(source, np.nan, dtype=np.float64),
        where=np.isfinite(iqr) & (iqr > 1e-12),
    )
    valid = usable.reshape(sessions, slots_per_session) & np.isfinite(value)
    return value.reshape(-1), valid.reshape(-1)


__all__ = [
    "FeatureReconstructionError",
    "RECONSTRUCTED_FEATURES",
    "compute_stock_path_features",
    "same_minute_t1_abnormal_amount",
]
