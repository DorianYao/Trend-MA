"""MA99 slope regime + MA7/MA25 crossover futures strategy."""

from __future__ import annotations

import pandas as pd

from strategy.indicators import compute_ma


def prepare_strategy_data(df: pd.DataFrame) -> pd.DataFrame:
    """Compute MA7, MA25, MA99 and slope/crossover signals."""
    result = df.copy()
    result["ma7"] = compute_ma(result["close"], 7, "SMA")
    result["ma25"] = compute_ma(result["close"], 25, "SMA")
    result["ma99"] = compute_ma(result["close"], 99, "SMA")

    result["ma_short"] = result["ma7"]
    result["ma_long"] = result["ma25"]

    result["ma7_slope_pos"] = result["ma7"].diff() > 0
    result["ma7_slope_neg"] = result["ma7"].diff() < 0
    result["ma99_slope_pos"] = result["ma99"].diff() > 0
    result["ma99_slope_neg"] = result["ma99"].diff() < 0

    result["golden_cross"] = (
        (result["ma7"] > result["ma25"])
        & (result["ma7"].shift(1) <= result["ma25"].shift(1))
    )
    result["death_cross"] = (
        (result["ma7"] < result["ma25"])
        & (result["ma7"].shift(1) >= result["ma25"].shift(1))
    )

    # Entry signals (regime-gated)
    result["signal_long_entry"] = result["golden_cross"] & result["ma99_slope_pos"]
    result["signal_short_entry"] = result["death_cross"] & result["ma99_slope_neg"]

    # Exit / flip markers for charting
    result["signal_long_exit"] = result["ma7_slope_neg"] & (
        result["ma99_slope_pos"] | result["ma99_slope_neg"]
    )
    result["signal_short_exit"] = result["ma7_slope_pos"] & (
        result["ma99_slope_pos"] | result["ma99_slope_neg"]
    )

    return result
