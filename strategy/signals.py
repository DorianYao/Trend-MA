"""Dual moving average crossover signal generation."""

from __future__ import annotations

import pandas as pd
import numpy as np

from config import FILTER_VOLUME, FILTER_TREND, FILTER_ADX, ADX_THRESHOLD


def generate_signals(
    df: pd.DataFrame,
    mode: str = "spot",
    filters: list[str] | None = None,
) -> pd.DataFrame:
    """
    Generate entry/exit signals based on MA crossovers.

    Golden cross (short > long, prev short <= prev long) -> long entry
    Death cross (short < long, prev short >= prev long) -> long exit / short entry
    """
    result = df.copy()
    filters = filters or []

    ms = result["ma_short"]
    ml = result["ma_long"]
    prev_ms = ms.shift(1)
    prev_ml = ml.shift(1)

    golden_cross = (ms > ml) & (prev_ms <= prev_ml)
    death_cross = (ms < ml) & (prev_ms >= prev_ml)

    result["signal_long_entry"] = golden_cross
    result["signal_long_exit"] = death_cross
    if mode == "futures":
        result["signal_short_entry"] = death_cross
        result["signal_short_exit"] = golden_cross
    else:
        result["signal_short_entry"] = False
        result["signal_short_exit"] = False

    # Apply filters to entry signals only
    if FILTER_VOLUME in filters:
        vol_ok = result["volume"] > result["vol_ma"]
        result["signal_long_entry"] &= vol_ok
        if mode == "futures":
            result["signal_short_entry"] &= vol_ok

    if FILTER_TREND in filters:
        result["signal_long_entry"] &= result["close"] > result["ema200"]
        if mode == "futures":
            result["signal_short_entry"] &= result["close"] < result["ema200"]

    if FILTER_ADX in filters:
        adx_ok = result["adx"] > ADX_THRESHOLD
        result["signal_long_entry"] &= adx_ok
        if mode == "futures":
            result["signal_short_entry"] &= adx_ok

    return result
