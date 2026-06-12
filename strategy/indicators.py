"""Technical indicator calculations."""

from __future__ import annotations

import pandas as pd
import numpy as np
import ta


def compute_ma(series: pd.Series, period: int, ma_type: str = "EMA") -> pd.Series:
    if ma_type.upper() == "EMA":
        return series.ewm(span=period, adjust=False).mean()
    return series.rolling(window=period).mean()


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    return ta.volatility.AverageTrueRange(
        high=df["high"], low=df["low"], close=df["close"], window=period
    ).average_true_range()


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    return ta.trend.ADXIndicator(
        high=df["high"], low=df["low"], close=df["close"], window=period
    ).adx()


def compute_indicators(
    df: pd.DataFrame,
    short_period: int,
    long_period: int,
    ma_type: str = "EMA",
    atr_period: int = 14,
    adx_period: int = 14,
    trend_ema_period: int = 200,
    volume_lookback: int = 20,
) -> pd.DataFrame:
    """Add all required indicators to OHLCV dataframe."""
    result = df.copy()
    result["ma_short"] = compute_ma(result["close"], short_period, ma_type)
    result["ma_long"] = compute_ma(result["close"], long_period, ma_type)
    result["ema200"] = compute_ma(result["close"], trend_ema_period, "EMA")
    result["atr"] = compute_atr(result, atr_period)
    result["adx"] = compute_adx(result, adx_period)
    result["vol_ma"] = result["volume"].rolling(volume_lookback).mean()
    return result
